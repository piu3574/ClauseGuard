"""
SQLAlchemy async engine and session factory.

The engine is created lazily so the application starts up cleanly even when
DATABASE_URL is not yet configured — health checks will report the missing
configuration rather than crashing at import time.
"""

from __future__ import annotations

import sys
import asyncio
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings

# Module-level singletons — populated by get_engine() on first call.
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


def normalize_database_url(database_url: str) -> str:
    """Ensure bare PostgreSQL URLs use the installed async psycopg v3 driver."""
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://"):]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://"):]
    return database_url


def get_engine() -> AsyncEngine:
    """
    Return the shared async engine, creating it on first call.

    Raises RuntimeError if DATABASE_URL is not configured so callers can
    surface a clear error instead of an obscure SQLAlchemy message.
    """
    global _engine, _session_factory

    if _engine is not None:
        return _engine

    if sys.platform == "win32":
        try:
            asyncio.get_event_loop_policy()
        except RuntimeError:
            # No loop policy in this thread yet — common in some uvicorn workers
            pass
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError(
            "DATABASE_URL is not configured. "
            "Copy backend/.env.example to backend/.env and fill in your Supabase credentials."
        )

    _engine = create_async_engine(
        normalize_database_url(settings.database_url),
        echo=settings.debug,   # logs SQL when DEBUG=true
        pool_pre_ping=True,    # discard stale connections automatically
        pool_size=5,
        max_overflow=10,
    )

    _session_factory = async_sessionmaker(
        _engine,
        expire_on_commit=False,
    )

    return _engine


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields a database session per request.
    The session is closed (and the connection returned to the pool) when the
    request completes — whether it succeeded or raised an exception.
    """
    if _session_factory is None:
        get_engine()  # ensures _session_factory is initialised

    async with _session_factory() as session:  # type: ignore[misc]
        yield session
