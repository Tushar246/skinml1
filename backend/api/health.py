"""Health check endpoints."""
from fastapi import APIRouter, Request
from backend.core.config import settings

router = APIRouter()


@router.get("", summary="Liveness probe")
async def health():
    return {"status": "ok", "version": settings.APP_VERSION}


@router.get("/ready", summary="Readiness probe")
async def ready(request: Request):
    mm = request.app.state.model_manager
    model_loaded = mm.model is not None
    return {
        "status": "ready" if model_loaded else "loading",
        "model_loaded": model_loaded,
        "device": str(mm.device),
    }
