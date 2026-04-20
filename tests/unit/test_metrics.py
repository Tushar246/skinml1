"""
tests/unit/test_metrics.py
Unit tests for training metrics computation.
"""
import numpy as np
import pytest
from training.utils.metrics import compute_metrics, get_confusion_matrix


def test_perfect_predictions():
    labels = [0, 1, 2, 3, 4, 5, 6]
    preds = [0, 1, 2, 3, 4, 5, 6]
    metrics = compute_metrics(labels, preds)
    assert metrics["val_accuracy"] == pytest.approx(1.0)
    assert metrics["val_f1_macro"] == pytest.approx(1.0)


def test_worst_predictions():
    labels = [0, 0, 0, 0]
    preds = [1, 2, 3, 4]
    metrics = compute_metrics(labels, preds)
    assert metrics["val_accuracy"] == pytest.approx(0.0)


def test_metrics_keys_present():
    labels = list(range(7)) * 10
    preds = list(range(7)) * 10
    metrics = compute_metrics(labels, preds)
    for key in ["val_accuracy", "val_f1_macro", "val_f1_weighted"]:
        assert key in metrics


def test_per_class_f1_keys():
    labels = list(range(7)) * 5
    preds = list(range(7)) * 5
    metrics = compute_metrics(labels, preds)
    for code in ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]:
        assert f"val_f1_{code}" in metrics


def test_confusion_matrix_shape():
    labels = list(range(7)) * 10
    preds = list(range(7)) * 10
    cm = get_confusion_matrix(labels, preds)
    assert cm.shape == (7, 7)


def test_confusion_matrix_diagonal_on_perfect():
    labels = list(range(7)) * 3
    preds = list(range(7)) * 3
    cm = get_confusion_matrix(labels, preds)
    assert np.all(cm == np.diag(np.diag(cm)))  # All off-diagonal must be 0
