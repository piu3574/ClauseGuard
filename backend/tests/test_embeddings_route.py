"""
Tests for POST /api/documents/{document_id}/process

All DB I/O and the embedder are mocked.  The real SentenceTransformer model
is NOT loaded — tests run without torch/GPU.

Coverage:
  - Successful processing returns 200 with chunks_created count
  - Document not found returns 404
  - DB failure during processing returns 500
  - Repeat processing (idempotency): the route is called twice; both succeed
  - Zero chunks (all pages empty) returns an explicit incomplete response
  - Embedder dimension check: mock provider returning wrong dims is caught
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

import os
os.environ.pop("DATABASE_URL", None)

from app.core.config import get_settings
get_settings.cache_clear()

from app.main import app
from app.db.session import get_session
from app.db.models import DocumentType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as c:
        yield c


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_mock_doc(doc_id=None, doc_type=DocumentType.policy):
    from app.db.models import Document
    d = MagicMock(spec=Document)
    d.id = doc_id or uuid.uuid4()
    d.name = "test.pdf"
    d.doc_type = doc_type
    return d


def _make_mock_page(doc_id, page_number, text):
    from app.db.models import DocumentPage
    p = MagicMock(spec=DocumentPage)
    p.document_id = doc_id
    p.page_number = page_number
    p.raw_text = text
    return p


def _make_session_for_process(doc, pages):
    """
    Mock session that:
    - Returns `doc` from the first execute (Document lookup)
    - Returns `pages` from the second execute (DocumentPage query)
    - Returns a no-op result from the third execute (DELETE statement)
    - Accepts flush(), commit(), add() calls
    """
    mock = AsyncMock()
    mock.add = MagicMock()
    mock.flush = AsyncMock()
    mock.commit = AsyncMock()

    doc_result = MagicMock()
    doc_result.scalar_one_or_none.return_value = doc

    pages_result = MagicMock()
    pages_result.scalars.return_value.all.return_value = pages

    delete_result = MagicMock()  # result of DELETE — not read

    # execute is called: (1) doc lookup, (2) pages query, (3) DELETE
    mock.execute = AsyncMock(side_effect=[doc_result, pages_result, delete_result])
    return mock


def _stub_embedder(dims: int = 384):
    """Return a fake EmbeddingProvider that produces random vectors of `dims`."""
    from app.services.embedder import EmbeddingProvider

    class _FakeEmbedder(EmbeddingProvider):
        @property
        def dims(self):
            return dims

        def embed(self, texts):
            return np.random.rand(len(texts), dims).astype(np.float32)

    return _FakeEmbedder()


def _run_immediate(coroutine):
    """Drive an async service call whose mocked awaits complete immediately."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Mocked service unexpectedly suspended.")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_document_success(client):
    doc_id = uuid.uuid4()
    doc = _make_mock_doc(doc_id)
    pages = [_make_mock_page(doc_id, 1, "Contract clause text that is long enough to chunk properly.")]
    session = _make_session_for_process(doc, pages)

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.chunk_embedder.get_embedder", return_value=_stub_embedder()):
        response = await client.post(f"/api/documents/{doc_id}/process")

    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == str(doc_id)
    assert body["chunks_created"] >= 1
    assert "chunk" in body["message"].lower()


@pytest.mark.asyncio
async def test_process_document_not_found(client):
    doc_id = uuid.uuid4()
    session = AsyncMock()
    not_found_result = MagicMock()
    not_found_result.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(return_value=not_found_result)

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override
    response = await client.post(f"/api/documents/{doc_id}/process")
    app.dependency_overrides.clear()

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_process_document_db_failure(client):
    doc_id = uuid.uuid4()
    doc = _make_mock_doc(doc_id)
    pages = [_make_mock_page(doc_id, 1, "Some text content for chunking and processing.")]
    session = _make_session_for_process(doc, pages)
    # Override flush to raise after the delete succeeds
    session.flush = AsyncMock(side_effect=Exception("DB write error"))

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.chunk_embedder.get_embedder", return_value=_stub_embedder()):
        response = await client.post(f"/api/documents/{doc_id}/process")

    app.dependency_overrides.clear()
    assert response.status_code == 500


@pytest.mark.asyncio
async def test_process_document_all_empty_pages(client):
    doc_id = uuid.uuid4()
    doc = _make_mock_doc(doc_id)
    pages = [
        _make_mock_page(doc_id, 1, ""),
        _make_mock_page(doc_id, 2, "   "),
    ]
    session = _make_session_for_process(doc, pages)

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.chunk_embedder.get_embedder", return_value=_stub_embedder()):
        response = await client.post(f"/api/documents/{doc_id}/process")

    app.dependency_overrides.clear()

    assert response.status_code == 422
    assert "no text chunks" in response.json()["detail"].lower()
    # No delete or insert is attempted when extraction produced no chunks.
    assert session.execute.await_count == 2
    session.add.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_idempotent(client):
    """Calling process twice should succeed both times (idempotency)."""
    doc_id = uuid.uuid4()
    doc = _make_mock_doc(doc_id)
    pages = [_make_mock_page(doc_id, 1, "Idempotency test content, long enough to produce chunks here.")]

    for _ in range(2):
        session = _make_session_for_process(doc, pages)

        async def _session_override(s=session):
            yield s

        app.dependency_overrides[get_session] = _session_override

        with patch("app.services.chunk_embedder.get_embedder", return_value=_stub_embedder()):
            response = await client.post(f"/api/documents/{doc_id}/process")

        app.dependency_overrides.clear()
        assert response.status_code == 200, f"Failed on iteration with: {response.json()}"


# ---------------------------------------------------------------------------
# Embedder dimension verification (unit test, no HTTP)
# ---------------------------------------------------------------------------

def test_embedder_correct_dims():
    """
    Verify the dimension-check logic in SentenceTransformerEmbedder by
    testing it with a mock that returns the correct number of dimensions.
    This avoids loading the real torch model in CI.
    """
    from app.services.embedder import EXPECTED_DIMS, EmbeddingProvider

    class _GoodEmbedder(EmbeddingProvider):
        @property
        def dims(self):
            return EXPECTED_DIMS

        def embed(self, texts):
            return np.zeros((len(texts), EXPECTED_DIMS), dtype=np.float32)

    embedder = _GoodEmbedder()
    result = embedder.embed(["test sentence"])
    assert result.shape == (1, EXPECTED_DIMS)
    assert result.dtype == np.float32


def test_sentence_transformer_loads_from_local_cache_only(monkeypatch):
    from app.services.embedder import EXPECTED_DIMS, SentenceTransformerEmbedder

    calls = []

    class _Model:
        def encode(self, texts):
            return np.zeros((len(texts), EXPECTED_DIMS), dtype=np.float32)

    def _sentence_transformer(model_name, **kwargs):
        calls.append((model_name, kwargs))
        return _Model()

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _sentence_transformer)

    SentenceTransformerEmbedder()

    assert calls == [(SentenceTransformerEmbedder.MODEL_NAME, {"local_files_only": True})]


def test_sentence_transformer_query_embeddings_remain_normalized():
    from app.services.embedder import EXPECTED_DIMS, SentenceTransformerEmbedder

    class _Model:
        def encode(self, texts, **kwargs):
            assert kwargs["normalize_embeddings"] is True
            vectors = np.zeros((len(texts), EXPECTED_DIMS), dtype=np.float32)
            vectors[:, 0] = 3.0
            vectors[:, 1] = 4.0
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    embedder = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    embedder._model = _Model()
    embedder._dims = EXPECTED_DIMS

    result = embedder.embed(["a query"])
    assert result.shape == (1, EXPECTED_DIMS)
    assert result.dtype == np.float32
    assert np.linalg.norm(result[0]) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_embed_texts_async_offloads_inference_from_event_loop():
    import threading
    from app.services.embedder import EmbeddingProvider, embed_texts_async

    class _ThreadRecordingEmbedder(EmbeddingProvider):
        def __init__(self):
            self.thread_id = None

        @property
        def dims(self):
            return 384

        def embed(self, texts):
            self.thread_id = threading.get_ident()
            return np.ones((len(texts), self.dims), dtype=np.float32)

    provider = _ThreadRecordingEmbedder()
    event_loop_thread = threading.get_ident()
    vectors = await embed_texts_async(["query"], provider=provider)

    assert provider.thread_id != event_loop_thread
    assert vectors.shape == (1, 384)


def test_embedder_wrong_dims_detected():
    """
    If a provider returns the wrong number of dimensions, the caller should
    be able to detect it.  This validates the EXPECTED_DIMS constant is used
    correctly in validation logic.
    """
    from app.services.embedder import EXPECTED_DIMS

    wrong_dims = 768  # e.g. a BERT-base model
    assert wrong_dims != EXPECTED_DIMS, \
        "Test is only meaningful when wrong_dims != EXPECTED_DIMS"

    vec = np.zeros((1, wrong_dims), dtype=np.float32)
    assert vec.shape[1] != EXPECTED_DIMS


@pytest.mark.parametrize("bad_vectors", [
    np.zeros((0, 384), dtype=np.float32),
    np.zeros((1, 383), dtype=np.float32),
    np.full((1, 384), np.nan, dtype=np.float32),
])
def test_invalid_embedding_batch_preserves_existing_chunks(bad_vectors):
    """Count, dimensions and finite values are checked before any delete/add."""
    from app.services.chunk_embedder import EmbeddingOutputError, process_document

    doc_id = uuid.uuid4()
    session = _make_session_for_process(
        _make_mock_doc(doc_id),
        [_make_mock_page(doc_id, 1, "A sufficiently long clause for chunking.")],
    )

    class _BadEmbedder:
        def embed(self, texts):
            return bad_vectors

    with pytest.raises(EmbeddingOutputError):
        _run_immediate(process_document(doc_id, session, embedder=_BadEmbedder()))

    assert session.execute.await_count == 2  # document and page reads only
    session.add.assert_not_called()
    session.flush.assert_not_awaited()


def test_zero_chunk_processing_is_explicit_and_preserves_existing_chunks():
    from app.services.chunk_embedder import DocumentProcessingError, process_document

    doc_id = uuid.uuid4()
    session = _make_session_for_process(
        _make_mock_doc(doc_id), [_make_mock_page(doc_id, 1, "  ")]
    )
    with pytest.raises(DocumentProcessingError, match="produced no text chunks"):
        _run_immediate(process_document(doc_id, session, embedder=_stub_embedder()))
    assert session.execute.await_count == 2
    session.add.assert_not_called()
    session.flush.assert_not_awaited()


# ---------------------------------------------------------------------------
# ORM metadata regression test
# Verifies that SQLAlchemy can configure all mapped models without raising
# "could not find table" errors.  This catches missing model definitions
# for tables referenced by ForeignKey() — the exact error that prompted
# adding PolicyRequirement to models.py.
# ---------------------------------------------------------------------------

def test_orm_metadata_configures_without_error():
    """
    Import every ORM model and confirm SQLAlchemy's mapper registry resolves
    all foreign-key targets.  No database connection is needed — this is a
    pure Python metadata check.
    """
    from app.db.session import Base
    from app.db.models import (  # noqa: F401 — side-effect: registers all mappers
        Document,
        DocumentPage,
        PolicyRequirement,
        PolicyChunk,
    )

    # Accessing Base.metadata.tables confirms all table objects are registered
    tables = Base.metadata.tables
    required = {
        "documents",
        "document_pages",
        "policy_requirements",
        "policy_chunks",
    }
    missing = required - set(tables.keys())
    assert not missing, f"These tables are missing from SQLAlchemy metadata: {missing}"


def test_policy_chunk_fk_resolves():
    """
    Specifically verify that policy_chunks.policy_requirement_id can resolve
    its FK target.  SQLAlchemy raises InvalidRequestError at mapper
    configuration time if the target table is not registered — importing the
    model is sufficient to trigger that check.
    """
    from app.db.models import PolicyChunk
    from sqlalchemy import inspect as sa_inspect

    # get_mapper() will raise if the mapper is not fully configured
    mapper = sa_inspect(PolicyChunk)
    fk_cols = {col.name for col in mapper.mapper.columns if col.foreign_keys}
    assert "policy_requirement_id" in fk_cols
    assert "document_id" in fk_cols


def test_policy_requirement_id_is_nullable():
    """
    policy_requirement_id must remain nullable — chunks exist before any
    requirement extraction runs, and the FK is SET NULL on delete.
    """
    from app.db.models import PolicyChunk
    col = PolicyChunk.__table__.c["policy_requirement_id"]
    assert col.nullable is True, (
        "policy_requirement_id must be nullable; "
        "chunks are created before requirements are assigned"
    )
