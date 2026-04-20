"""
ModelManager — singleton that loads MobileNetV3, manages lifecycle,
and exposes predict() + gradcam() methods.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms

from backend.core.config import settings


class ModelManager:
    """Loads model once; provides thread-safe predict + gradcam."""

    def __init__(self):
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = self._build_transform()
        self._gradcam: Optional[GradCAM] = None

    # ── Lifecycle ──────────────────────────────────────────────

    async def load(self):
        model_path = settings.model_path_obj
        if model_path.exists():
            logger.info(f"Loading model from {model_path}")
            self.model = self._build_model()
            state = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state["model_state_dict"])
        else:
            logger.warning(f"No checkpoint at {model_path}. Using random weights (dev mode).")
            self.model = self._build_model()

        self.model.to(self.device)
        self.model.eval()
        self._setup_gradcam()
        logger.info(f"Model on {self.device}")

    async def unload(self):
        if self._gradcam:
            self._gradcam.__exit__(None, None, None)
        self.model = None
        logger.info("Model unloaded")

    # ── Inference ─────────────────────────────────────────────

    def predict(self, image: Image.Image) -> dict:
        """Return class probabilities + top prediction."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        t0 = time.perf_counter()
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        top_idx = int(probs.argmax())

        return {
            "class_code": settings.CLASS_CODES[top_idx],
            "class_name": settings.CLASS_NAMES[top_idx],
            "confidence": float(probs[top_idx]),
            "probabilities": {
                settings.CLASS_CODES[i]: float(probs[i])
                for i in range(settings.NUM_CLASSES)
            },
            "is_high_risk": settings.CLASS_CODES[top_idx] in settings.HIGH_RISK_CLASSES,
            "latency_ms": latency_ms,
            "device": str(self.device),
        }

    def gradcam(self, image: Image.Image, target_class: Optional[int] = None) -> dict:
        """Return Grad-CAM heatmap as numpy array (H×W, float32 0-1)."""
        if self._gradcam is None:
            raise RuntimeError("Grad-CAM not initialised")

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

        grayscale_cam = self._gradcam(input_tensor=tensor, targets=targets)
        heatmap = grayscale_cam[0]  # (H, W)

        # Overlay on original image
        rgb = np.array(image.resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE))) / 255.0
        overlay = show_cam_on_image(rgb.astype(np.float32), heatmap, use_rgb=True)

        return {
            "heatmap": heatmap.tolist(),          # (224, 224) float list
            "overlay_rgb": overlay.tolist(),       # (224, 224, 3) uint8 list
            "max_activation": float(heatmap.max()),
            "mean_activation": float(heatmap.mean()),
        }

    # ── Private helpers ────────────────────────────────────────

    def _build_model(self) -> nn.Module:
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, settings.NUM_CLASSES)
        return model

    def _build_transform(self) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=settings.NORM_MEAN, std=settings.NORM_STD),
        ])

    def _setup_gradcam(self):
        # Target the last conv block of MobileNetV3
        target_layer = self.model.features[-1]
        self._gradcam = GradCAM(model=self.model, target_layers=[target_layer])
