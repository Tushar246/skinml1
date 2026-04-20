"""
tests/unit/test_drift_detector.py
Unit tests for PSI drift detection.
"""
import numpy as np
import pytest

from monitoring.drift_detector import compute_psi, record_prediction, set_reference, _psi_single


class TestPSI:
    def test_identical_distributions_zero_psi(self):
        """PSI should be near 0 when actual == expected."""
        data = np.random.dirichlet(np.ones(7), size=200)
        psi = _psi_single(data[:, 0], data[:, 0])
        assert psi < 0.05

    def test_very_different_distributions_high_psi(self):
        """PSI should be high when distributions diverge strongly."""
        expected = np.random.uniform(0.0, 0.3, size=200)
        actual = np.random.uniform(0.7, 1.0, size=200)
        psi = _psi_single(expected, actual)
        assert psi > 0.1

    def test_psi_non_negative(self):
        a = np.random.rand(100)
        b = np.random.rand(100)
        psi = _psi_single(a, b)
        assert psi >= 0.0


class TestDriftMonitor:
    def setup_method(self):
        """Reset module-level state before each test."""
        import monitoring.drift_detector as dd
        dd._recent_probs.clear()
        dd._reference_probs = []

    def test_compute_psi_returns_zero_without_data(self):
        result = compute_psi()
        assert result == 0.0

    def test_record_prediction_populates_buffer(self):
        import monitoring.drift_detector as dd
        probs = [0.1, 0.5, 0.1, 0.1, 0.05, 0.05, 0.1]
        for _ in range(60):
            record_prediction(probs)
        assert len(dd._recent_probs) == 60

    def test_set_reference_stores_data(self):
        import monitoring.drift_detector as dd
        ref = [[1/7] * 7 for _ in range(100)]
        set_reference(ref)
        assert len(dd._reference_probs) == 100

    def test_compute_psi_with_same_reference_and_recent(self):
        probs = [1/7] * 7
        ref = [probs for _ in range(200)]
        set_reference(ref)
        for _ in range(200):
            record_prediction(probs)
        psi = compute_psi()
        assert psi < 0.1  # Near-identical distributions → low drift
