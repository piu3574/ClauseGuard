"""
Health endpoint tests.

These tests use HTTPX's ASGITransport to call the FastAPI application
in-process — no real server is started.

NOTE on the database test:
    test_health_db_unconfigured() verifies the correct response when
    DATABASE_URL is absent.  It does NOT verify a real connection.
    A real connection can only be confirmed by running the server against
    a live Supabase instance and calling GET /api/health/db manually.
"""

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from unittest.mock import patch, MagicMock

import os
os.environ.pop("DATABASE_URL", None)

from app.core.config import get_settings, Settings
get_settings.cache_clear()

from app.main import app


@pytest_asyncio.fixture
async def client():
    """Async HTTPX client wired directly to the FastAPI ASGI app."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as c:
        yield c


# ---------------------------------------------------------------------------
# Basic liveness
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_health_returns_200(client):
    response = await client.get("/api/health")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_body(client):
    response = await client.get("/api/health")
    body = response.json()
    assert body["status"] == "ok"
    assert "app" in body
    assert "version" in body


# ---------------------------------------------------------------------------
# Database health — unconfigured state
#
# These tests patch get_settings to return a Settings with no DATABASE_URL,
# regardless of what is in the .env file or the lru_cache.
# ---------------------------------------------------------------------------

def _unconfigured_settings():
    """Return a Settings instance with no DATABASE_URL."""
    s = MagicMock(spec=Settings)
    s.database_url = ""
    s.app_name = "ClauseGuard"
    s.app_version = "0.1.0"
    return s


@pytest.mark.asyncio
async def test_health_db_unconfigured_returns_503(client):
    """
    When DATABASE_URL is not set the endpoint must return 503 with a clear
    explanation — not a 500 or an unhandled exception.
    """
    with patch("app.api.routes.health.get_settings", return_value=_unconfigured_settings()):
        response = await client.get("/api/health/db")
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_health_db_unconfigured_body(client):
    with patch("app.api.routes.health.get_settings", return_value=_unconfigured_settings()):
        response = await client.get("/api/health/db")
    body = response.json()
    assert body["status"] == "unconfigured"
    assert "DATABASE_URL" in body["detail"] or "env" in body["detail"].lower()


@pytest.mark.asyncio
async def test_health_db_does_not_expose_connection_error_details(client):
    settings = _unconfigured_settings()
    settings.database_url = "configured"
    sensitive_error = "postgresql://private-user:secret-password@private-host/db"
    engine = MagicMock()
    engine.connect.side_effect = Exception(sensitive_error)

    with (
        patch("app.api.routes.health.get_settings", return_value=settings),
        patch("app.api.routes.health.get_engine", return_value=engine),
    ):
        response = await client.get("/api/health/db")

    assert response.status_code == 503
    assert response.json() == {
        "status": "error",
        "detail": "Database connection failed.",
    }
    assert sensitive_error not in response.text


@pytest.mark.asyncio
async def test_health_db_runtime_error_does_not_expose_exception_details(client):
    settings = _unconfigured_settings()
    settings.database_url = "configured"
    sensitive_error = "postgresql://private-user:secret-password@private-host/db"

    with (
        patch("app.api.routes.health.get_settings", return_value=settings),
        patch("app.api.routes.health.get_engine", side_effect=RuntimeError(sensitive_error)),
    ):
        response = await client.get("/api/health/db")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unconfigured",
        "detail": "Database connection is not configured.",
    }
    assert sensitive_error not in response.text
