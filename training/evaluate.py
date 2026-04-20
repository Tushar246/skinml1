"""
training/evaluate.py
Standalone evaluation script — loads a checkpoint and runs full evaluation
on the test split, printing metrics and saving reports.

Usage:
    python training/evaluate.py --checkpoint models/mobilenetv3_best.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from loguru import logger

from training.data.dataset import get_dataloaders
from training.models.classifier import SkinLesionClassifier
from training.utils.metrics import compute_metrics, print_classification_report
from training.utils.visualization import plot_confusion_matrix, plot_per_class_f1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/mobilenetv3_best.pth")
    p.add_argument("--config", default="training/config.yaml")
    p.add_argument("--report-dir", default="reports")
    return p.parse_args()


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path: str, cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluating on {device}")

    _, _, test_loader, _ = get_dataloaders(cfg)

    model = SkinLesionClassifier(cfg)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return all_labels, all_preds


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_labels, all_preds = evaluate_checkpoint(args.checkpoint, cfg)

    metrics = compute_metrics(all_labels, all_preds)
    print("\n=== TEST METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print_classification_report(all_labels, all_preds)

    plot_confusion_matrix(all_labels, all_preds, report_dir / "test_confusion_matrix.png")
    logger.info(f"Confusion matrix saved to {report_dir}")

    f1_scores = [metrics.get(f"val_f1_{c}", 0.0)
                 for c in ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]]
    plot_per_class_f1(f1_scores, report_dir / "test_per_class_f1.png")
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
