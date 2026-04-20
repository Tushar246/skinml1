"""
backend/utils/mlflow_logger.py
Thin async-safe wrapper around MLflow for logging inference events.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional

import mlflow
from loguru import logger

from backend.core.config import settings

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mlflow_log")


def _log_sync(metrics: Dict[str, float], params: Dict[str, str], run_name: str = "inference"):
    """Blocking MLflow log — runs in thread pool."""
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        with mlflow.start_run(run_name=run_name, nested=True):
            if params:
                mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
    except Exception as exc:
        logger.warning(f"MLflow logging failed (non-fatal): {exc}")


async def log_inference_async(
    class_code: str,
    confidence: float,
    latency_ms: float,
    is_high_risk: bool,
):
    """Non-blocking inference event logging."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        _executor,
        _log_sync,
        {"confidence": confidence, "latency_ms": latency_ms},
        {"class_code": class_code, "is_high_risk": str(is_high_risk)},
        "inference",
    )
