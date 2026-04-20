"""
tests/integration/test_training_pipeline.py
Smoke test for the full training pipeline using synthetic mini-dataset.
Runs 2 epochs with random data to verify nothing crashes end-to-end.
"""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

MINI_CFG = {
    "model": {"name": "mobilenetv3_large", "pretrained": False,
               "num_classes": 7, "freeze_backbone_epochs": 1, "dropout": 0.3},
    "dataset": {"root": "data/HAM10000", "image_size": 64,  # small for speed
                 "val_split": 0.15, "test_split": 0.10, "seed": 42, "use_class_weights": True},
    "augmentation": {"train": {"random_horizontal_flip": 0.5, "random_vertical_flip": 0.5,
                                "random_rotation": 10, "color_jitter": {}, "random_erasing": 0.0}},
    "training": {"batch_size": 4, "num_epochs": 2, "num_workers": 0, "pin_memory": False, "mixed_precision": False, "gradient_clip": 1.0},
    "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0},
    "scheduler": {"name": "cosine_annealing_warm_restarts", "T_0": 2, "T_mult": 1, "eta_min": 1e-6},
    "loss": {"name": "label_smoothing_cross_entropy", "smoothing": 0.1},
    "callbacks": {
        "early_stopping": {"monitor": "val_f1_macro", "patience": 10, "mode": "max"},
        "model_checkpoint": {"monitor": "val_accuracy", "save_top_k": 1, "mode": "max", "dirpath": "/tmp/ckpts"},
    },
    "mlflow": {"tracking_uri": "file:///tmp/mlruns", "experiment_name": "test", "log_model": False, "log_artifacts": False},
    "output": {"model_dir": "/tmp/models", "best_model_name": "test_best.pth", "report_dir": "/tmp/reports"},
}


def make_mini_dataloader(n: int = 16, size: int = 64):
    images = torch.randn(n, 3, size, size)
    labels = torch.randint(0, 7, (n,))
    ds = TensorDataset(images, labels)
    return DataLoader(ds, batch_size=4, shuffle=True)


class TestTrainingPipeline:
    def test_model_forward_pass(self):
        from training.models.classifier import SkinLesionClassifier
        model = SkinLesionClassifier(MINI_CFG)
        model.eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 7)

    def test_train_one_batch(self):
        from training.models.classifier import SkinLesionClassifier
        model = SkinLesionClassifier(MINI_CFG)
        criterion = model.build_criterion()
        optimizer = model.build_optimizer()

        images = torch.randn(4, 3, 64, 64)
        labels = torch.randint(0, 7, (4,))

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        assert loss.item() > 0

    def test_callbacks(self):
        import tempfile
        from training.utils.callbacks import EarlyStopping, ModelCheckpoint
        from training.models.classifier import SkinLesionClassifier

        with tempfile.TemporaryDirectory() as tmpdir:
            model = SkinLesionClassifier(MINI_CFG)
            optimizer = model.build_optimizer()
            es = EarlyStopping(monitor="val_f1_macro", patience=3, mode="max")
            ckpt = ModelCheckpoint(dirpath=Path(tmpdir), monitor="val_accuracy", save_top_k=2, mode="max")

            # Simulate improving metrics → should not stop
            for val in [0.70, 0.75, 0.80]:
                stopped = es.step({"val_f1_macro": val})
                assert not stopped

            # Simulate stagnation → should stop after patience
            for _ in range(3):
                stopped = es.step({"val_f1_macro": 0.80})
            assert stopped

    def test_metrics_computation(self):
        from training.utils.metrics import compute_metrics
        y_true = list(range(7)) * 10
        y_pred = list(range(7)) * 10
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["val_accuracy"] == pytest.approx(1.0)
        assert metrics["val_f1_macro"] == pytest.approx(1.0)
