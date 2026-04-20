"""
mlflow_config/register_model.py
Register the best trained model to MLflow Model Registry
and optionally push to HuggingFace Hub.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from loguru import logger

from training.models.classifier import SkinLesionClassifier
from training.data.dataset import LABEL_MAP


def register_to_mlflow(
    model_path: str,
    run_id: str,
    model_name: str = "SkinML-MobileNetV3",
    stage: str = "Staging",
    cfg: dict = None,
):
    """Load checkpoint and register to MLflow Model Registry."""
    if cfg is None:
        import yaml
        with open("training/config.yaml") as f:
            cfg = yaml.safe_load(f)

    device = torch.device("cpu")
    model = SkinLesionClassifier(cfg)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with mlflow.start_run(run_id=run_id):
        model_uri = f"runs:/{run_id}/model"

    client = mlflow.tracking.MlflowClient()
    try:
        client.create_registered_model(
            model_name,
            description="MobileNetV3-Large fine-tuned on HAM10000 for 7-class skin lesion classification",
        )
        logger.info(f"Created registered model: {model_name}")
    except mlflow.exceptions.MlflowException:
        logger.info(f"Model '{model_name}' already exists in registry")

    version = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=run_id,
        description=f"Val accuracy: {ckpt.get('val_accuracy', 'N/A')}",
    )
    client.transition_model_version_stage(
        name=model_name,
        version=version.version,
        stage=stage,
        archive_existing_versions=True,
    )
    logger.info(f"Model v{version.version} registered and moved to {stage}")
    return version.version


def push_to_huggingface(model_path: str, repo_id: str, hf_token: str):
    """Upload model checkpoint to HuggingFace Hub."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.upload_file(
        path_or_fileobj=model_path,
        path_in_repo="mobilenetv3_best.pth",
        repo_id=repo_id,
        token=hf_token,
        repo_type="model",
    )
    logger.info(f"Model pushed to HuggingFace: {repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-name", default="SkinML-MobileNetV3")
    parser.add_argument("--stage", default="Staging")
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    register_to_mlflow(args.model_path, args.run_id, args.model_name, args.stage)

    if args.hf_repo and args.hf_token:
        push_to_huggingface(args.model_path, args.hf_repo, args.hf_token)
