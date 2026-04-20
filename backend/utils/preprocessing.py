"""
backend/utils/preprocessing.py
Image validation and preprocessing utilities for the FastAPI backend.
"""
from __future__ import annotations

import io
from typing import Tuple

from PIL import Image, ImageOps
from loguru import logger

from backend.core.config import settings

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_DIMENSION = 4096
MIN_DIMENSION = 32


def validate_and_open(raw_bytes: bytes) -> Image.Image:
    """
    Open image bytes, validate size constraints, convert to RGB.
    Raises ValueError for unsupported or corrupt images.
    """
    try:
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc

    if img.format not in ("JPEG", "PNG", "WEBP"):
        raise ValueError(f"Unsupported format: {img.format}. Use JPEG, PNG, or WEBP.")

    w, h = img.size
    if w < MIN_DIMENSION or h < MIN_DIMENSION:
        raise ValueError(f"Image too small ({w}×{h}). Minimum is {MIN_DIMENSION}px.")
    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        logger.warning(f"Large image {w}×{h} — resizing before inference")
        img = img.resize((min(w, MAX_DIMENSION), min(h, MAX_DIMENSION)), Image.LANCZOS)

    img = ImageOps.exif_transpose(img)   # Fix EXIF rotation
    img = img.convert("RGB")
    return img


def center_crop_square(img: Image.Image) -> Image.Image:
    """Centre-crop the longest axis to make a square."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def image_to_bytes(img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return buf.getvalue()
