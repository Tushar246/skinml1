"""
training/utils/callbacks.py
EarlyStopping and ModelCheckpoint callbacks.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from loguru import logger


class EarlyStopping:
    def __init__(self, monitor: str = "val_f1_macro", patience: int = 7, mode: str = "max"):
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.best = float("-inf") if mode == "max" else float("inf")
        self.counter = 0

    def step(self, metrics: dict) -> bool:
        """Returns True if training should stop."""
        val = metrics.get(self.monitor, 0.0)
        improved = val > self.best if self.mode == "max" else val < self.best
        if improved:
            self.best = val
            self.counter = 0
        else:
            self.counter += 1
            logger.info(f"EarlyStopping: no improvement for {self.counter}/{self.patience} epochs")
        return self.counter >= self.patience


class ModelCheckpoint:
    def __init__(self, dirpath: Path, monitor: str = "val_accuracy",
                 save_top_k: int = 3, mode: str = "max"):
        self.dirpath = Path(dirpath)
        self.monitor = monitor
        self.save_top_k = save_top_k
        self.mode = mode
        self.scores: list[tuple[float, Path]] = []  # (score, path)

    def step(self, metrics: dict, model, optimizer, epoch: int):
        score = metrics.get(self.monitor, 0.0)
        path = self.dirpath / f"epoch{epoch:03d}_{self.monitor}{score:.4f}.pth"

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            self.monitor: score,
        }, path)

        self.scores.append((score, path))
        self.scores.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

        # Remove checkpoints beyond top_k
        while len(self.scores) > self.save_top_k:
            _, old_path = self.scores.pop()
            if old_path.exists():
                old_path.unlink()
                logger.debug(f"Removed old checkpoint: {old_path.name}")

        logger.info(f"Checkpoint saved: {path.name}")
