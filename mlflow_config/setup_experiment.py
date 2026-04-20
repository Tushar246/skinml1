"""
mlflow_config/setup_experiment.py
Initialize MLflow experiment and log initial metadata.
Run once before training starts.

Usage:
    python mlflow_config/setup_experiment.py
"""
import mlflow
from mlflow.tracking import MlflowClient
from loguru import logger
import yaml


def setup():
    with open("training/config.yaml") as f:
        cfg = yaml.safe_load(f)

    tracking_uri = cfg["mlflow"]["tracking_uri"]
    exp_name = cfg["mlflow"]["experiment_name"]

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    existing = client.get_experiment_by_name(exp_name)
    if existing is not None:
        logger.info(f"Experiment '{exp_name}' already exists (id={existing.experiment_id})")
        return existing.experiment_id

    exp_id = mlflow.create_experiment(
        name=exp_name,
        tags={
            "project": "SkinML",
            "dataset": "HAM10000",
            "task": "multi-class-skin-lesion-classification",
            "authors": "Tushar Yadav, Uttla Tanvi",
        },
    )
    logger.info(f"Created experiment '{exp_name}' with id={exp_id}")
    return exp_id


if __name__ == "__main__":
    exp_id = setup()
    print(f"Experiment ID: {exp_id}")
    print(f"MLflow UI: {mlflow.get_tracking_uri()}/#/experiments/{exp_id}")
