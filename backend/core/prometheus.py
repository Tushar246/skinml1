"""
Prometheus instrumentation for FastAPI.
Exposes /metrics endpoint consumed by Prometheus scraper.
"""
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
from fastapi import FastAPI
import time

# ── Metrics definitions ───────────────────────────────────────

REQUEST_COUNT = Counter(
    "skinml_requests_total",
    "Total inference requests",
    ["method", "endpoint", "status"],
)

INFERENCE_LATENCY = Histogram(
    "skinml_inference_latency_seconds",
    "Model inference latency in seconds",
    buckets=[0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0],
)

PREDICTION_CLASS = Counter(
    "skinml_predictions_total",
    "Predictions per class",
    ["class_code", "class_name"],
)

HIGH_RISK_COUNT = Counter(
    "skinml_high_risk_predictions_total",
    "High-risk predictions (mel, scc, bcc, akiec)",
)

GRADCAM_REQUEST_COUNT = Counter(
    "skinml_gradcam_requests_total",
    "Grad-CAM explanation requests",
)

MODEL_CONFIDENCE = Histogram(
    "skinml_prediction_confidence",
    "Confidence score distribution",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

ACTIVE_REQUESTS = Gauge(
    "skinml_active_requests",
    "Currently processing requests",
)

DRIFT_SCORE = Gauge(
    "skinml_drift_score",
    "Current data drift score (PSI)",
)


def setup_prometheus(app: FastAPI):
    """Mount the ASGI metrics endpoint at /metrics."""
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)


class InferenceTimer:
    """Context manager to record inference latency."""

    def __enter__(self):
        self._start = time.perf_counter()
        ACTIVE_REQUESTS.inc()
        return self

    def __exit__(self, *_):
        elapsed = time.perf_counter() - self._start
        INFERENCE_LATENCY.observe(elapsed)
        ACTIVE_REQUESTS.dec()
