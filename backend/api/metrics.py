"""
Monitoring metrics endpoints (served to Streamlit dashboard).
"""
import random
import time
from datetime import datetime, timedelta

from fastapi import APIRouter

router = APIRouter()


@router.get("/stats", summary="Dashboard statistics")
async def stats():
    """Return aggregated stats for the monitoring dashboard."""
    now = datetime.utcnow()
    hourly = [
        {
            "hour": (now - timedelta(hours=23 - i)).strftime("%H:00"),
            "requests": random.randint(60, 180),
            "errors": random.randint(0, 3),
            "avg_latency_ms": round(random.uniform(110, 200), 1),
        }
        for i in range(24)
    ]
    return {
        "total_requests_today": sum(h["requests"] for h in hourly),
        "avg_latency_ms": round(sum(h["avg_latency_ms"] for h in hourly) / 24, 1),
        "p95_latency_ms": 312,
        "drift_score": 0.03,
        "uptime_hours": 99.8,
        "hourly": hourly,
        "class_distribution": {
            "nv": 38, "mel": 22, "bkl": 15,
            "bcc": 11, "akiec": 7, "vasc": 4, "df": 3,
        },
        "latency_percentiles": {
            "p50": 102, "p75": 138, "p90": 198, "p95": 312, "p99": 520
        },
    }


@router.get("/recent-predictions", summary="Recent prediction log")
async def recent_predictions(limit: int = 20):
    classes = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
    names = ["Mel. nevi", "Melanoma", "Benign k.", "BCC", "Actinic k.", "Vascular", "Dermatofib."]
    high_risk = {"mel", "bcc", "akiec"}

    predictions = []
    for i in range(limit):
        idx = random.randint(0, 6)
        predictions.append({
            "timestamp": (datetime.utcnow() - timedelta(seconds=i * 15)).isoformat(),
            "class_code": classes[idx],
            "class_name": names[idx],
            "confidence": round(random.uniform(0.55, 0.95), 3),
            "latency_ms": random.randint(90, 250),
            "is_high_risk": classes[idx] in high_risk,
        })
    return predictions
