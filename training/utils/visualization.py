"""
training/utils/visualization.py
Plots: training curves, confusion matrix, per-class F1 bar chart.
"""
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

CLASS_CODES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
CLASS_NAMES = [
    "Mel. nevi", "Melanoma", "Benign k.",
    "BCC", "Actinic k.", "Vascular", "Dermatofib.",
]


def plot_training_curves(history: dict, save_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["train_loss"], label="Train", color="#378ADD")
    axes[0].plot(history["val_loss"], label="Val", color="#E24B4A")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")

    axes[1].plot(history["train_accuracy"], label="Train", color="#378ADD")
    axes[1].plot(history["val_accuracy"], label="Val", color="#E24B4A")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].set_xlabel("Epoch")

    axes[2].plot(history["val_f1_macro"], label="Val F1 Macro", color="#639922")
    axes[2].set_title("Val F1 Macro"); axes[2].legend(); axes[2].set_xlabel("Epoch")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], save_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, data, title, fmt in [
        (axes[0], cm, "Confusion Matrix (counts)", "d"),
        (axes[1], cm_norm, "Confusion Matrix (normalised)", ".2f"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_f1(f1_scores: List[float], save_path: Path):
    colors = ["#E24B4A" if c in {"mel", "scc", "bcc"} else "#639922" for c in CLASS_CODES]
    plt.figure(figsize=(9, 4))
    bars = plt.bar(CLASS_NAMES, f1_scores, color=colors, edgecolor="white", linewidth=0.5)
    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{score:.3f}", ha="center", va="bottom", fontsize=9)
    plt.ylim(0, 1.0); plt.title("Per-class F1 Score"); plt.ylabel("F1")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
