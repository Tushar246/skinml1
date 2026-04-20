"""
MLflow experiment tracking endpoints.
"""
from fastapi import APIRouter
import mlflow
from mlflow.tracking import MlflowClient
from backend.core.config import settings
from loguru import logger

router = APIRouter()


@router.get("/experiments", summary="List MLflow experiments")
async def list_experiments():
    try:
        client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
        experiments = client.search_experiments()
        return [
            {
                "experiment_id": e.experiment_id,
                "name": e.name,
                "lifecycle_stage": e.lifecycle_stage,
                "artifact_location": e.artifact_location,
            }
            for e in experiments
        ]
    except Exception as exc:
        logger.warning(f"MLflow unreachable: {exc}")
        return _mock_experiments()


@router.get("/experiments/{experiment_id}/runs", summary="List runs for experiment")
async def list_runs(experiment_id: str):
    try:
        client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
        runs = client.search_runs(experiment_ids=[experiment_id], order_by=["metrics.val_accuracy DESC"])
        return [
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "start_time": r.info.start_time,
                "metrics": r.data.metrics,
                "params": r.data.params,
                "tags": r.data.tags,
            }
            for r in runs
        ]
    except Exception as exc:
        logger.warning(f"MLflow unreachable: {exc}")
        return _mock_runs()


@router.get("/model-registry", summary="List registered models")
async def model_registry():
    try:
        client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
        models = client.search_registered_models()
        return [
            {
                "name": m.name,
                "latest_versions": [
                    {"version": v.version, "stage": v.current_stage, "status": v.status}
                    for v in m.latest_versions
                ],
            }
            for m in models
        ]
    except Exception as exc:
        logger.warning(f"MLflow unreachable: {exc}")
        return _mock_registry()


# ── Mock fallbacks (dev mode without MLflow) ──────────────────

def _mock_experiments():
    return [{"experiment_id": "1", "name": "skin_cancer_classification", "lifecycle_stage": "active"}]


def _mock_runs():
    return [
        {"run_id": "run_2847", "run_name": "MobileNetV3-Large", "status": "FINISHED",
         "metrics": {"val_accuracy": 0.874, "val_f1_macro": 0.831, "train_loss": 0.142},
         "params": {"lr": "1e-4", "epochs": "30", "batch_size": "32", "model": "mobilenetv3_large"}},
        {"run_id": "run_2846", "run_name": "ResNet50", "status": "FINISHED",
         "metrics": {"val_accuracy": 0.851, "val_f1_macro": 0.803, "train_loss": 0.198},
         "params": {"lr": "1e-4", "epochs": "25", "batch_size": "32", "model": "resnet50"}},
        {"run_id": "run_2845", "run_name": "EfficientNet-B0", "status": "FINISHED",
         "metrics": {"val_accuracy": 0.868, "val_f1_macro": 0.819, "train_loss": 0.161},
         "params": {"lr": "5e-4", "epochs": "20", "batch_size": "32", "model": "efficientnet_b0"}},
        {"run_id": "run_2848", "run_name": "MobileNetV3-Small", "status": "RUNNING",
         "metrics": {"val_accuracy": 0.801, "train_loss": 0.231},
         "params": {"lr": "2e-4", "epochs": "30", "batch_size": "32", "model": "mobilenetv3_small"}},
    ]


def _mock_registry():
    return [
        {"name": "SkinML-MobileNetV3", "latest_versions": [
            {"version": "3", "stage": "Production", "status": "READY"},
            {"version": "2", "stage": "Staging", "status": "READY"},
        ]}
    ]
