"""
SkinML FastAPI Backend
Entry point — mounts all routers and configures middleware.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from loguru import logger

from backend.api.inference import router as inference_router
from backend.api.health import router as health_router
from backend.api.metrics import router as metrics_router
from backend.api.experiments import router as experiments_router
from backend.core.config import settings
from backend.core.model_manager import ModelManager
from backend.core.logging import setup_logging
from backend.core.prometheus import setup_prometheus


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, release on shutdown."""
    setup_logging()
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    app.state.model_manager = ModelManager()
    await app.state.model_manager.load()
    logger.info("Model loaded and ready")
    yield
    logger.info("Shutting down...")
    await app.state.model_manager.unload()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Skin cancer lesion classification API with Grad-CAM explainability",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ── Prometheus metrics endpoint ───────────────────────────────
setup_prometheus(app)

# ── Routers ───────────────────────────────────────────────────
app.include_router(health_router, prefix="/health", tags=["Health"])
app.include_router(inference_router, prefix="/api/v1", tags=["Inference"])
app.include_router(metrics_router, prefix="/api/v1", tags=["Metrics"])
app.include_router(experiments_router, prefix="/api/v1", tags=["Experiments"])


@app.get("/", tags=["Root"])
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "status": "online",
    }
