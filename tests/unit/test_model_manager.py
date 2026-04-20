"""
tests/unit/test_model_manager.py
Unit tests for ModelManager — predict, gradcam, transform pipeline.
"""
import io
import numpy as np
import pytest
import torch
from PIL import Image
from unittest.mock import AsyncMock, MagicMock, patch

from backend.core.model_manager import ModelManager
from backend.core.config import settings


def _make_rgb_image(size: int = 224) -> Image.Image:
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


class TestModelManager:
    def setup_method(self):
        self.mm = ModelManager()

    def test_transform_output_shape(self):
        img = _make_rgb_image()
        tensor = self.mm.transform(img)
        assert tensor.shape == (3, settings.IMAGE_SIZE, settings.IMAGE_SIZE)

    def test_transform_normalised(self):
        img = _make_rgb_image()
        tensor = self.mm.transform(img)
        # After ImageNet normalisation, values should be roughly in [-3, 3]
        assert tensor.min().item() > -4.0
        assert tensor.max().item() < 4.0

    @pytest.mark.asyncio
    async def test_load_creates_model(self):
        """Model should be created in dev mode (no checkpoint)."""
        await self.mm.load()
        assert self.mm.model is not None

    @pytest.mark.asyncio
    async def test_predict_returns_expected_keys(self):
        await self.mm.load()
        img = _make_rgb_image()
        result = self.mm.predict(img)
        for key in ["class_code", "class_name", "confidence", "probabilities", "is_high_risk", "latency_ms"]:
            assert key in result, f"Missing key: {key}"

    @pytest.mark.asyncio
    async def test_predict_probabilities_sum_to_one(self):
        await self.mm.load()
        img = _make_rgb_image()
        result = self.mm.predict(img)
        total = sum(result["probabilities"].values())
        assert abs(total - 1.0) < 1e-4

    @pytest.mark.asyncio
    async def test_predict_class_code_valid(self):
        await self.mm.load()
        img = _make_rgb_image()
        result = self.mm.predict(img)
        assert result["class_code"] in settings.CLASS_CODES

    @pytest.mark.asyncio
    async def test_gradcam_shape(self):
        await self.mm.load()
        img = _make_rgb_image()
        result = self.mm.gradcam(img)
        heatmap = np.array(result["heatmap"])
        assert heatmap.shape == (settings.IMAGE_SIZE, settings.IMAGE_SIZE)

    @pytest.mark.asyncio
    async def test_gradcam_heatmap_range(self):
        await self.mm.load()
        img = _make_rgb_image()
        result = self.mm.gradcam(img)
        heatmap = np.array(result["heatmap"])
        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0

    @pytest.mark.asyncio
    async def test_unload_clears_model(self):
        await self.mm.load()
        await self.mm.unload()
        assert self.mm.model is None
