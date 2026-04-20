"""
Structured logging configuration using loguru.
"""
import sys
from loguru import logger
from backend.core.config import settings


def setup_logging():
    logger.remove()
    fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    )
    logger.add(sys.stdout, format=fmt, level=settings.LOG_LEVEL.upper(), colorize=True)
    logger.add(
        "logs/skinml_{time:YYYY-MM-DD}.log",
        rotation="00:00",
        retention="14 days",
        compression="gz",
        level="DEBUG",
        format=fmt,
    )
