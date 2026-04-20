"""
tests/unit/test_dataset.py
Unit tests for HAM10000Dataset and transform pipelines.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from pathlib import Path
from PIL import Image
from unittest.mock import patch, MagicMock

from training.data.dataset import build_transforms, LABEL_MAP, IDX_TO_CLASS


DUMMY_CFG = {
    "dataset": {"image_size": 224, "val_split": 0.15, "test_split": 0.10, "seed": 42, "use_class_weights": True},
    "augmentation": {
        "train": {
            "random_horizontal_flip": 0.5,
            "random_vertical_flip": 0.5,
            "random_rotation": 20,
            "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.1},
            "random_erasing": 0.1,
        }
    },
}


class TestTransforms:
    def test_train_transform_output_shape(self):
        t = build_transforms(DUMMY_CFG, "train")
        img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))
        out = t(img)
        assert out.shape == (3, 224, 224)

    def test_val_transform_output_shape(self):
        t = build_transforms(DUMMY_CFG, "val")
        img = Image.fromarray(np.random.randint(0, 255, (500, 400, 3), dtype=np.uint8))
        out = t(img)
        assert out.shape == (3, 224, 224)

    def test_transform_returns_tensor(self):
        t = build_transforms(DUMMY_CFG, "val")
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        out = t(img)
        assert isinstance(out, torch.Tensor)

    def test_transform_dtype_float(self):
        t = build_transforms(DUMMY_CFG, "val")
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        out = t(img)
        assert out.dtype == torch.float32


class TestLabelMap:
    def test_label_map_has_7_classes(self):
        assert len(LABEL_MAP) == 7

    def test_all_codes_present(self):
        for code in ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]:
            assert code in LABEL_MAP

    def test_labels_are_zero_indexed(self):
        assert set(LABEL_MAP.values()) == set(range(7))

    def test_idx_to_class_inverse(self):
        for code, idx in LABEL_MAP.items():
            assert IDX_TO_CLASS[idx] == code
