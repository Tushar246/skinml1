"""
frontend/utils/image_utils.py
Image preprocessing helpers used in the Streamlit UI.
"""
from __future__ import annotations

import io
import base64
from typing import Tuple

import numpy as np
import streamlit as st
from PIL import Image


def pil_to_bytes(img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return buf.getvalue()


def bytes_to_pil(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def resize_for_display(img: Image.Image, max_width: int = 512) -> Image.Image:
    w, h = img.size
    if w <= max_width:
        return img
    ratio = max_width / w
    return img.resize((max_width, int(h * ratio)), Image.LANCZOS)


def overlay_heatmap_on_image(
    original: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> Image.Image:
    """
    Blend a (H, W) float32 heatmap [0-1] over the original image using
    a jet colormap overlay.
    """
    import matplotlib.cm as cm
    colored = (cm.jet(heatmap)[:, :, :3] * 255).astype(np.uint8)
    orig_arr = np.array(original.resize((heatmap.shape[1], heatmap.shape[0]))).astype(np.uint8)
    blended = (orig_arr * (1 - alpha) + colored * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def display_image_pair(col_left, col_right, original: Image.Image, overlay: np.ndarray):
    col_left.subheader("Original")
    col_left.image(original, use_column_width=True)
    col_right.subheader("Grad-CAM Overlay")
    col_right.image(overlay.astype(np.uint8), use_column_width=True)
