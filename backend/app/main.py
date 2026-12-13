"""
ClauseGuard FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload --app-dir backend
"""

import logging
import sys
import asyncio
from contextlib import asynccontextmanager
from time import perf_counter

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_cors_allowed_origins, get_settings
from app.api.routes.health import router as health_router
from app.api.routes.documents import router as documents_router
from app.api.routes.embeddings import router as embeddings_router
from app.api.routes.retrieval import router as retrieval_router
from app.api.routes.compliance import router as compliance_router
from app.api.routes.policy_analyses import router as policy_analyses_router
from app.services.embedder import embed_texts_async, get_embedder
from app.services.llm_provider import close_llm_provider

settings = get_settings()
logger = logging.getLogger(__name__)


class PublicDemoReadOnlyMiddleware:
    """ASGI-native write guard; avoids BaseHTTPMiddleware stream behavior."""

    def __init__(self, app, *, settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] == "http"
            and self.settings.public_demo_read_only
            and scope["path"].startswith("/api/")
            and scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}
        ):
            response = JSONResponse(
                status_code=403,
                content={"detail": "This public ClauseGuard demo is read-only."},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload embeddings for writable mode; public browsing needs no model."""
    if settings.public_demo_read_only:
        logger.info("Embedding model preload skipped public_demo_read_only=true")
    else:
        started = perf_counter()
        await embed_texts_async([], provider_factory=get_embedder)
        logger.info("Embedding model initialized elapsed_seconds=%.2f", perf_counter() - started)
    try:
        yield
    finally:
        await close_llm_provider()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

# Add the write guard before CORS so CORS remains the outer middleware and
# supplies headers even on 403 responses.
app.add_middleware(PublicDemoReadOnlyMiddleware, settings=settings)

# ---------------------------------------------------------------------------
# CORS — tighten origins before going to production
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_allowed_origins(settings),
    # ClauseGuard does not use browser cookies or credentialed cross-origin auth.
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(health_router, prefix="/api")
app.include_router(documents_router, prefix="/api")
app.include_router(embeddings_router, prefix="/api")
app.include_router(retrieval_router, prefix="/api")
app.include_router(compliance_router, prefix="/api")
app.include_router(policy_analyses_router, prefix="/api")
