"""
ClauseGuard FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload --app-dir backend
"""

import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.api.routes.health import router as health_router
from app.api.routes.documents import router as documents_router
from app.api.routes.embeddings import router as embeddings_router
from app.api.routes.retrieval import router as retrieval_router
from app.api.routes.compliance import router as compliance_router
from app.api.routes.policy_analyses import router as policy_analyses_router
from app.services.embedder import embed_texts_async, get_embedder

settings = get_settings()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the local embedding model before request deadlines apply."""
    started = perf_counter()
    await embed_texts_async([], provider_factory=get_embedder)
    logger.info("Embedding model initialized elapsed_seconds=%.2f", perf_counter() - started)
    yield

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS — tighten origins before going to production
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server default
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
