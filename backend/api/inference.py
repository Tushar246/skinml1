"""
Inference endpoints:
  POST /api/v1/predict       — classify an uploaded skin lesion image
  POST /api/v1/gradcam       — return Grad-CAM heatmap for an image
"""
import io
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from loguru import logger
from PIL import Image

from backend.core.config import settings
from backend.core.prometheus import (
    GRADCAM_REQUEST_COUNT,
    HIGH_RISK_COUNT,
    InferenceTimer,
    MODEL_CONFIDENCE,
    PREDICTION_CLASS,
    REQUEST_COUNT,
)
from backend.models.schemas import GradCAMResponse, PredictionResponse
from backend.utils.image_validator import validate_lesion_image
import mlflow

router = APIRouter()

MAX_BYTES = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024


def _open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return img
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not decode image: {exc}",
        )


def get_model_manager(request: Request):
    return request.app.state.model_manager


# ── POST /predict ─────────────────────────────────────────────

@router.post("/predict", response_model=PredictionResponse, summary="Classify skin lesion")
async def predict(
    file: UploadFile = File(..., description="Dermoscopic image (JPEG/PNG, max 10 MB)"),
    return_all_probs: bool = Form(True),
    mm=Depends(get_model_manager),
):
    raw = await file.read()

    # Hard file-size check
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit")

    # Image validation gate — runs BEFORE the model
    validation = validate_lesion_image(raw, mime_type=file.content_type)

    if not validation.is_valid:
        logger.info(
            f"Image rejected by validator: {validation.reason} "
            f"(size={len(raw)/1024:.1f} KB, "
            f"dims={validation.width}x{validation.height})"
        )
        REQUEST_COUNT.labels("POST", "/predict", "200_invalid").inc()
        return PredictionResponse(
            is_valid_lesion=False,
            validation_message=validation.reason,
            validation_warnings=validation.warnings,
        )

    # Model inference
    image = _open_image(raw)

    with InferenceTimer():
        result = mm.predict(image)

    # Prometheus
    REQUEST_COUNT.labels("POST", "/predict", "200").inc()
    PREDICTION_CLASS.labels(result["class_code"], result["class_name"]).inc()
    MODEL_CONFIDENCE.observe(result["confidence"])
    if result["is_high_risk"]:
        HIGH_RISK_COUNT.inc()

    # MLflow logging
    try:
        with mlflow.start_run(
            experiment_id=_get_or_create_experiment(),
            run_name="inference",
            nested=True,
        ):
            mlflow.log_metrics({
                "confidence": result["confidence"],
                "latency_ms": result["latency_ms"],
            })
            mlflow.log_param("predicted_class", result["class_code"])
    except Exception as e:
        logger.warning(f"MLflow logging failed (non-fatal): {e}")

    if not return_all_probs:
        result.pop("probabilities", None)

    logger.info(
        f"Predicted {result['class_name']} ({result['confidence']:.1%}) "
        f"in {result['latency_ms']}ms"
    )

    return PredictionResponse(
        is_valid_lesion=True,
        validation_warnings=validation.warnings,
        **result,
    )


# ── POST /gradcam ─────────────────────────────────────────────

@router.post("/gradcam", response_model=GradCAMResponse, summary="Grad-CAM heatmap")
async def gradcam(
    file: UploadFile = File(...),
    target_class: Optional[int] = Form(None, ge=0, lt=settings.NUM_CLASSES),
    mm=Depends(get_model_manager),
):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File too large")

    validation = validate_lesion_image(raw, mime_type=file.content_type)
    if not validation.is_valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation.reason,
        )

    image = _open_image(raw)
    GRADCAM_REQUEST_COUNT.inc()

    result = mm.gradcam(image, target_class=target_class)

    pred = mm.predict(image)
    result["class_code"] = pred["class_code"]
    result["class_name"] = pred["class_name"]
    result["confidence"] = pred["confidence"]

    return result


# ── Helpers ───────────────────────────────────────────────────

def _get_or_create_experiment() -> str:
    exp = mlflow.get_experiment_by_name(settings.MLFLOW_EXPERIMENT_NAME)
    if exp is None:
        return mlflow.create_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    return exp.experiment_id
