"""
training/utils/metrics.py
Metrics computation for multi-class skin lesion classification.
"""
from typing import List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

CLASS_NAMES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
FULL_NAMES = [
    "Melanocytic nevi", "Melanoma", "Benign keratosis",
    "Basal cell carcinoma", "Actinic keratosis", "Vascular lesions", "Dermatofibroma",
]


def compute_metrics(y_true: List[int], y_pred: List[int]) -> dict:
    """Compute accuracy, per-class F1, macro F1, weighted F1."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    metrics = {
        "val_accuracy": float(accuracy_score(y_true, y_pred)),
        "val_f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "val_f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    for i, code in enumerate(CLASS_NAMES):
        metrics[f"val_f1_{code}"] = float(per_class_f1[i]) if i < len(per_class_f1) else 0.0

    return metrics


def print_classification_report(y_true: List[int], y_pred: List[int]):
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=FULL_NAMES, zero_division=0))


def get_confusion_matrix(y_true: List[int], y_pred: List[int]) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)
