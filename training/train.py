"""
training/train.py — Main training entry point.

Usage:
    python training/train.py --config training/config.yaml
    python training/train.py --config training/config.yaml --resume models/checkpoints/last.pth
"""
import argparse
import os
import time
from pathlib import Path

import mlflow
import torch
import yaml
from loguru import logger
from torch.cuda.amp import GradScaler, autocast

from training.data.dataset import HAM10000Dataset, get_dataloaders
from training.models.classifier import SkinLesionClassifier
from training.utils.metrics import compute_metrics, print_classification_report
from training.utils.callbacks import EarlyStopping, ModelCheckpoint
from training.utils.visualization import plot_training_curves, plot_confusion_matrix


def parse_args():
    p = argparse.ArgumentParser(description="Train SkinML model")
    p.add_argument("--config", default="training/config.yaml")
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    p.add_argument("--debug", action="store_true", help="Fast debug run (2 batches/epoch)")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, cfg, debug=False):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        with autocast(enabled=cfg["training"]["mixed_precision"]):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if debug and i >= 1:
            break

    return {"train_loss": total_loss / (i + 1), "train_accuracy": correct / total}


@torch.no_grad()
def evaluate(model, loader, criterion, device, debug=False):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        if debug and i >= 1:
            break

    metrics = compute_metrics(all_labels, all_preds)
    metrics["val_loss"] = total_loss / (i + 1)
    return metrics, all_labels, all_preds


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # ── Device ────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on {device}")

    # ── Data ──────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(cfg)
    logger.info(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")

    # ── Model ─────────────────────────────────────────────────
    model = SkinLesionClassifier(cfg)
    model.to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Resumed from {args.resume}")

    # ── Loss / Optimizer / Scheduler ─────────────────────────
    weights_tensor = class_weights.to(device) if cfg["dataset"]["use_class_weights"] else None
    criterion = model.build_criterion(weights_tensor)
    optimizer = model.build_optimizer()
    scheduler = model.build_scheduler()
    scaler = GradScaler(enabled=cfg["training"]["mixed_precision"])

    # ── Callbacks ─────────────────────────────────────────────
    output_dir = Path(cfg["output"]["model_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["callbacks"]["model_checkpoint"]["dirpath"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    early_stop = EarlyStopping(**cfg["callbacks"]["early_stopping"])
    checkpointer = ModelCheckpoint(dirpath=ckpt_dir, **{k: v for k, v in cfg["callbacks"]["model_checkpoint"].items() if k != "dirpath"})

    # ── MLflow ────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": [], "val_f1_macro": []}

    with mlflow.start_run(run_name=cfg["model"]["name"]):
        mlflow.log_params({
            "model": cfg["model"]["name"],
            "lr": cfg["optimizer"]["lr"],
            "batch_size": cfg["training"]["batch_size"],
            "epochs": cfg["training"]["num_epochs"],
            "weight_decay": cfg["optimizer"]["weight_decay"],
            "augmentation": "standard",
        })

        best_val_acc = 0.0
        for epoch in range(1, cfg["training"]["num_epochs"] + 1):
            t0 = time.time()

            # Unfreeze backbone after warmup
            if epoch == cfg["model"]["freeze_backbone_epochs"] + 1:
                model.unfreeze_backbone()
                logger.info("Backbone unfrozen")

            train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, cfg, args.debug)
            val_metrics, val_labels, val_preds = evaluate(model, val_loader, criterion, device, args.debug)
            scheduler.step()

            elapsed = time.time() - t0
            all_metrics = {**train_metrics, **val_metrics}

            # Log to MLflow
            mlflow.log_metrics(all_metrics, step=epoch)

            # Update history
            for k in history:
                if k in all_metrics:
                    history[k].append(all_metrics[k])

            logger.info(
                f"Epoch {epoch:02d}/{cfg['training']['num_epochs']} | "
                f"loss={train_metrics['train_loss']:.4f} | "
                f"val_acc={val_metrics['val_accuracy']:.4f} | "
                f"val_f1={val_metrics['val_f1_macro']:.4f} | "
                f"{elapsed:.1f}s"
            )

            # Checkpoint
            checkpointer.step(val_metrics, model, optimizer, epoch)

            # Save best model
            if val_metrics["val_accuracy"] > best_val_acc:
                best_val_acc = val_metrics["val_accuracy"]
                torch.save(
                    {"model_state_dict": model.state_dict(), "epoch": epoch, "val_accuracy": best_val_acc},
                    output_dir / cfg["output"]["best_model_name"],
                )

            # Early stopping
            if early_stop.step(val_metrics):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # ── Final evaluation on test set ─────────────────────
        logger.info("Evaluating on test set...")
        test_metrics, test_labels, test_preds = evaluate(model, test_loader, criterion, device)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        print_classification_report(test_labels, test_preds)

        # ── Plots & artifacts ────────────────────────────────
        report_dir = Path(cfg["output"]["report_dir"])
        report_dir.mkdir(parents=True, exist_ok=True)
        plot_training_curves(history, report_dir / "training_curves.png")
        plot_confusion_matrix(test_labels, test_preds, report_dir / "confusion_matrix.png")
        mlflow.log_artifacts(str(report_dir))

        if cfg["mlflow"]["log_model"]:
            mlflow.pytorch.log_model(model, "model")

        logger.info(f"Training complete. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
