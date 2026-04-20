"""
Centralised settings loaded from environment / .env file.
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Union

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    APP_NAME: str = "SkinML"
    APP_VERSION: str = "2.1.0"
    ENV: str = "development"

    # Model
    MODEL_PATH: str = "models/mobilenetv3_best.pth"
    MODEL_NAME: str = "mobilenetv3_large"
    NUM_CLASSES: int = 7
    IMAGE_SIZE: int = 224

    # Server
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    LOG_LEVEL: str = "info"
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_ORIGINS: Union[List[str], str] = ["http://localhost:8501", "http://frontend:8501"]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_allowed_origins(cls, v):
        if isinstance(v, str):
            # Strip JSON brackets if present, then split by comma
            v = v.strip().strip("[]")
            return [origin.strip().strip('"').strip("'") for origin in v.split(",") if origin.strip()]
        return v

    # MLflow
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "skin_cancer_classification"

    # Monitoring
    PROMETHEUS_PORT: int = 8001
    DRIFT_THRESHOLD: float = 0.15

    # Class labels
    CLASS_NAMES: List[str] = [
        "Melanocytic nevi",
        "Melanoma",
        "Benign keratosis",
        "Basal cell carcinoma",
        "Actinic keratosis",
        "Vascular lesions",
        "Dermatofibroma",
    ]
    CLASS_CODES: List[str] = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
    HIGH_RISK_CLASSES: List[str] = ["mel", "scc", "bcc", "akiec"]

    # Normalisation (ImageNet stats)
    NORM_MEAN: List[float] = [0.485, 0.456, 0.406]
    NORM_STD: List[float] = [0.229, 0.224, 0.225]

    @property
    def model_path_obj(self) -> Path:
        return Path(self.MODEL_PATH)

    @property
    def is_production(self) -> bool:
        return self.ENV == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
