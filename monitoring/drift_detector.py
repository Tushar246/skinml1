"""
monitoring/drift_detector.py
PSI-based data drift detection for prediction probability distributions.
"""
from __future__ import annotations

import numpy as np
from collections import deque
from typing import List

_recent_probs: deque = deque(maxlen=1000)
_reference_probs: List[List[float]] = []

MIN_SAMPLES = 50  # minimum samples needed to compute PSI


def record_prediction(probs: List[float]) -> None:
    """Record a prediction's probability vector."""
    _recent_probs.append(probs)


def set_reference(probs: List[List[float]]) -> None:
    """Set the reference distribution (e.g. from training set)."""
    global _reference_probs
    _reference_probs = list(probs)


def _psi_single(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Compute PSI for a single feature."""
    # Clip to avoid log(0)
    eps = 1e-8
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)

    breakpoints = np.linspace(0, 1, buckets + 1)
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    expected_pct = expected_counts / (expected_counts.sum() + eps)
    actual_pct = actual_counts / (actual_counts.sum() + eps)

    expected_pct = np.clip(expected_pct, eps, None)
    actual_pct = np.clip(actual_pct, eps, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def compute_psi() -> float:
    """Compute overall PSI across all classes."""
    if len(_recent_probs) < MIN_SAMPLES:
        return 0.0

    recent = np.array(list(_recent_probs))

    if len(_reference_probs) >= MIN_SAMPLES:
        reference = np.array(_reference_probs)
    else:
        # Use first half of recent as reference if no reference set
        mid = len(recent) // 2
        if mid < 10:
            return 0.0
        reference = recent[:mid]
        recent = recent[mid:]

    n_classes = recent.shape[1]
    psi_values = [_psi_single(reference[:, c], recent[:, c]) for c in range(n_classes)]
    return float(np.mean(psi_values))
