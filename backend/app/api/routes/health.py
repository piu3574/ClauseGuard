"""
Health check endpoints.

GET /api/health      — always returns 200; confirms the process is alive.
GET /api/health/db   — attempts a real database round-trip and reports the
                       outcome clearly, including a helpful message when
                       credentials are missing.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import get_engine

router = APIRouter(prefix="/health", tags=["health"])
logger = logging.getLogger(__name__)


@router.get("", status_code=status.HTTP_200_OK)
async def health() -> dict:
    """Basic liveness probe — no external dependencies."""
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "public_demo_read_only": settings.public_demo_read_only,
    }


@router.get("/db")
async def health_db() -> JSONResponse:
    """
    Database connectivity check.

    Returns 200 on success, 503 when the database is unreachable, and 503
    with a clear explanation when DATABASE_URL is not configured.
    """
    settings = get_settings()

    # --- Missing configuration -------------------------------------------
    if not settings.database_url:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unconfigured",
                "detail": (
                    "DATABASE_URL is not set. "
                    "Copy backend/.env.example to backend/.env and add your "
                    "Supabase connection string."
                ),
            },
        )

    # --- Attempt real connection -----------------------------------------
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            result = await conn.execute(text("SELECT 1"))
            row = result.scalar_one()
            assert row == 1  # sanity-check — if this fails something is very wrong

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ok", "detail": "Database connection successful."},
        )

    except RuntimeError:
        # get_engine() raises RuntimeError for missing config (redundant guard)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unconfigured",
                "detail": "Database connection is not configured.",
            },
        )

    except Exception as exc:
        # Driver exception strings may contain host, username, or connection
        # details. Keep the public health response and log free of raw errors.
        logger.warning("Database health check failed error_type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "error",
                "detail": "Database connection failed.",
            },
        )
