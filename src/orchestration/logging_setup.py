"""Structured logging. Prefers loguru (target stack); falls back to stdlib
logging so the system runs before dependencies are installed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.orchestration.config import PROJECT_ROOT


def setup_logging(level: str = "INFO", log_file: str | None = "data/reports/logs/system.log"):
    """Configure console + rotating file logging. Returns a logger-like object.

    Uses loguru if available, else the stdlib logging module with an equivalent
    format. Safe to call more than once.
    """
    log_path = (PROJECT_ROOT / log_file) if log_file else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from loguru import logger  # type: ignore

        logger.remove()
        logger.add(sys.stderr, level=level,
                   format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                          "<level>{level: <8}</level> | "
                          "<cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>")
        if log_path:
            logger.add(str(log_path), level=level, rotation="10 MB", retention="30 days",
                       enqueue=True, backtrace=False, diagnose=False)
        return logger
    except ImportError:
        pass

    # stdlib fallback
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_path:
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("swing")
