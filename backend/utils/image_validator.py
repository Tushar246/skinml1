"""
backend/utils/image_validator.py

Validates whether an uploaded image is likely a dermoscopic skin lesion.
Uses heuristics (colour statistics, aspect ratio, resolution) to reject
images that are clearly not skin lesions (e.g. random photos, blank images,
extremely low-resolution, wrong aspect ratio).

Design philosophy:
  - Conservative: prefer false-positives (let borderline images through)
    over false-negatives (rejecting valid lesion images).
  - Fast: all checks run on the CPU before the model is invoked.
  - No extra model required: pure image-statistics approach.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from PIL import Image


# ── Constants ─────────────────────────────────────────────────────────────────

MIN_DIMENSION = 64          # px — smaller than this is noise
MAX_DIMENSION = 6000        # px — pathologically huge
MAX_ASPECT_RATIO = 4.0      # w/h or h/w — extreme panoramas/strips are invalid
MIN_ASPECT_RATIO = 0.25     # reciprocal

# Skin-tone hue range in HSV (degrees).  Dermoscopic images are almost always
# dominated by skin tones (pinkish-tan) or dark structures (brown/black).
# This is intentionally wide so we do NOT reject legitimate images.
SKIN_HUE_RANGES: List[Tuple[float, float]] = [
    (0, 50),    # red → orange → yellow
    (330, 360), # wraps: deep red
]

MIN_SKIN_PIXEL_FRACTION = 0.10   # at least 10 % of pixels in skin-hue range
MIN_SATURATION = 0.05            # completely greyscale images are unlikely to be dermoscopic
MAX_BLANK_FRACTION = 0.90        # images that are >90 % a single colour are invalid

# Allowed file types (enforced by the router too, but belt-and-suspenders)
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE_MB = 10
MIN_FILE_SIZE_KB = 2             # less than 2 KB → almost certainly corrupt / blank


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    is_valid: bool
    reason: str = ""
    warnings: List[str] = field(default_factory=list)

    # Diagnostic stats (always populated so callers can log them)
    width: int = 0
    height: int = 0
    skin_pixel_fraction: float = 0.0
    mean_saturation: float = 0.0


# ── Main validator ────────────────────────────────────────────────────────────

def validate_lesion_image(
    raw_bytes: bytes,
    mime_type: str | None = None,
) -> ValidationResult:
    """
    Run a battery of heuristic checks on *raw_bytes* (the uploaded file content).

    Returns a :class:`ValidationResult`.  If ``is_valid`` is False, the
    ``reason`` field contains a human-readable explanation suitable for
    display to the user.
    """

    # 1. File size ─────────────────────────────────────────────────────────────
    size_kb = len(raw_bytes) / 1024
    if size_kb < MIN_FILE_SIZE_KB:
        return ValidationResult(
            is_valid=False,
            reason=(
                "The uploaded file is too small to be a valid image "
                f"({size_kb:.1f} KB). Please upload a dermoscopic photo of at least 2 KB."
            ),
        )

    size_mb = size_kb / 1024
    if size_mb > MAX_FILE_SIZE_MB:
        return ValidationResult(
            is_valid=False,
            reason=(
                f"File size ({size_mb:.1f} MB) exceeds the {MAX_FILE_SIZE_MB} MB limit. "
                "Please compress or resize the image before uploading."
            ),
        )

    # 2. Decode ────────────────────────────────────────────────────────────────
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            reason=f"Could not read the image file ({exc}). "
                   "Please upload a valid JPEG or PNG file.",
        )

    w, h = img.size

    # 3. Dimensions ────────────────────────────────────────────────────────────
    if w < MIN_DIMENSION or h < MIN_DIMENSION:
        return ValidationResult(
            is_valid=False,
            reason=(
                f"Image resolution ({w}×{h} px) is too low. "
                f"Please upload an image of at least {MIN_DIMENSION}×{MIN_DIMENSION} px."
            ),
            width=w, height=h,
        )

    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        return ValidationResult(
            is_valid=False,
            reason=(
                f"Image resolution ({w}×{h} px) is unusually large. "
                f"Please resize to under {MAX_DIMENSION} px on each side."
            ),
            width=w, height=h,
        )

    aspect = w / h
    if aspect > MAX_ASPECT_RATIO or aspect < MIN_ASPECT_RATIO:
        return ValidationResult(
            is_valid=False,
            reason=(
                f"Image aspect ratio ({aspect:.1f}) is too extreme. "
                "Dermoscopic images should be roughly square or standard rectangular. "
                "Please crop the image so width and height are similar."
            ),
            width=w, height=h,
        )

    # 4. Colour analysis ───────────────────────────────────────────────────────
    # Downsample for speed — we don't need full resolution for statistics
    thumb = img.resize((min(w, 256), min(h, 256)), Image.BILINEAR)
    arr = np.array(thumb, dtype=np.float32) / 255.0  # (H, W, 3) RGB

    hsv = _rgb_to_hsv(arr)
    hue = hsv[..., 0] * 360          # degrees
    sat = hsv[..., 1]
    val = hsv[..., 2]

    mean_sat = float(sat.mean())
    skin_fraction = _compute_skin_fraction(hue, sat, val)

    warnings: List[str] = []

    # 4a. Completely blank / uniform images ────────────────────────────────────
    blank_fraction = _compute_blank_fraction(arr)
    if blank_fraction > MAX_BLANK_FRACTION:
        return ValidationResult(
            is_valid=False,
            reason=(
                "The image appears to be blank or nearly uniform in colour. "
                "Please upload a real dermoscopic photograph of a skin lesion."
            ),
            width=w, height=h,
            skin_pixel_fraction=skin_fraction,
            mean_saturation=mean_sat,
        )

    # 4b. Completely greyscale / near-zero saturation ──────────────────────────
    if mean_sat < MIN_SATURATION:
        # Greyscale dermoscopy does exist (old equipment), so only warn
        warnings.append(
            "The image appears to be greyscale. "
            "Colour dermoscopic images generally yield better results."
        )

    # 4c. Skin-tone heuristic ──────────────────────────────────────────────────
    # If saturation is very low the hue is meaningless; skip the hue check.
    if mean_sat >= MIN_SATURATION and skin_fraction < MIN_SKIN_PIXEL_FRACTION:
        return ValidationResult(
            is_valid=False,
            reason=(
                "This image does not appear to contain skin tissue. "
                "Please upload a close-up dermoscopic photo of a skin lesion. "
                "Avoid uploading X-rays, screenshots, charts, or unrelated photographs."
            ),
            width=w, height=h,
            skin_pixel_fraction=skin_fraction,
            mean_saturation=mean_sat,
        )

    return ValidationResult(
        is_valid=True,
        warnings=warnings,
        width=w, height=h,
        skin_pixel_fraction=skin_fraction,
        mean_saturation=mean_sat,
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB→HSV.  Input/output are float32 arrays in [0, 1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    diff = maxc - minc
    s = np.where(maxc != 0, diff / maxc, 0.0)

    rc = np.where(diff != 0, (maxc - r) / diff, 0.0)
    gc = np.where(diff != 0, (maxc - g) / diff, 0.0)
    bc = np.where(diff != 0, (maxc - b) / diff, 0.0)

    h = np.where(
        r == maxc, bc - gc,
        np.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc)
    )
    h = (h / 6.0) % 1.0

    hsv = np.stack([h, s, v], axis=-1).astype(np.float32)
    return hsv


def _compute_skin_fraction(
    hue_deg: np.ndarray,
    sat: np.ndarray,
    val: np.ndarray,
) -> float:
    """Return the fraction of pixels whose hue falls in a skin-like range."""
    mask = np.zeros(hue_deg.shape, dtype=bool)
    for lo, hi in SKIN_HUE_RANGES:
        mask |= (hue_deg >= lo) & (hue_deg <= hi)
    # Also require some brightness (exclude pure black) and some colour
    mask &= (val > 0.05) & (sat > 0.05)
    return float(mask.sum()) / max(mask.size, 1)


def _compute_blank_fraction(rgb: np.ndarray) -> float:
    """
    Return the fraction of pixels that are very close to the image's
    dominant colour (median).  A high fraction indicates a near-uniform image.
    """
    median_colour = np.median(rgb.reshape(-1, 3), axis=0)
    diff = np.abs(rgb - median_colour).max(axis=-1)  # Chebyshev distance
    close = diff < 0.05
    return float(close.sum()) / max(close.size, 1)
