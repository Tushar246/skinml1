"""
Pydantic v2 schemas for all API endpoints.
"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    # --- Lesion validity gate -----------------------------------------------
    is_valid_lesion: bool = Field(
        ...,
        description="False when the image is not recognised as a skin lesion.",
        example=True,
    )
    validation_message: Optional[str] = Field(
        default=None,
        description="Human-readable reason when is_valid_lesion is False.",
        example=None,
    )
    validation_warnings: List[str] = Field(
        default_factory=list,
        description="Non-fatal advisory messages (e.g. greyscale image).",
    )

    # --- Classification results (populated only when is_valid_lesion=True) --
    class_code: Optional[str] = Field(default=None, example="mel")
    class_name: Optional[str] = Field(default=None, example="Melanoma")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, example=0.743)
    probabilities: Optional[Dict[str, float]] = Field(
        default=None,
        example={"mel": 0.743, "nv": 0.089, "bkl": 0.061}
    )
    is_high_risk: Optional[bool] = Field(default=None, example=True)
    latency_ms: Optional[float] = Field(default=None, example=148.3)
    device: Optional[str] = Field(default=None, example="cuda")

    model_config = {"json_schema_extra": {
        "example": {
            "is_valid_lesion": True,
            "validation_message": None,
            "validation_warnings": [],
            "class_code": "mel",
            "class_name": "Melanoma",
            "confidence": 0.743,
            "is_high_risk": True,
            "latency_ms": 148.3,
            "device": "cuda",
        }
    }}


class GradCAMResponse(BaseModel):
    class_code: str
    class_name: str
    confidence: float
    heatmap: List[List[float]] = Field(..., description="224×224 activation map, values 0-1")
    overlay_rgb: List[List[List[int]]] = Field(..., description="224×224×3 RGB overlay")
    max_activation: float
    mean_activation: float


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadinessResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


class StatsResponse(BaseModel):
    total_requests_today: int
    avg_latency_ms: float
    p95_latency_ms: float
    drift_score: float
    uptime_hours: float
    class_distribution: Dict[str, int]
    latency_percentiles: Dict[str, float]


class PredictionLogEntry(BaseModel):
    timestamp: str
    class_code: str
    class_name: str
    confidence: float
    latency_ms: float
    is_high_risk: bool
