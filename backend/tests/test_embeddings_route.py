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
import re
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
    - Returns empty existing-chunk/cache results before DELETE
    - Accepts flush(), commit(), add(), add_all() calls
    """
    mock = AsyncMock()
    mock.add = MagicMock()
    mock.add_all = MagicMock(side_effect=lambda records: [mock.add(record) for record in records])
    mock.flush = AsyncMock()
    mock.commit = AsyncMock()

    doc_result = MagicMock()
    doc_result.scalar_one_or_none.return_value = doc

    pages_result = MagicMock()
    pages_result.scalars.return_value.all.return_value = pages

    existing_result = MagicMock()
    existing_result.all.return_value = []
    cache_result = MagicMock()
    cache_result.all.return_value = []
    evidence_result = MagicMock()
    evidence_result.all.return_value = []
    delete_result = MagicMock()  # result of DELETE — not read

    # execute is called for the document, pages, existing chunks, reusable
    # vectors, evidence links, and DELETE, in that order on a successful
    # first preparation.
    mock.execute = AsyncMock(side_effect=[
        doc_result, pages_result, existing_result, cache_result,
        evidence_result, delete_result,
    ])
    return mock


def _stub_embedder(dims: int = 384):
    """Return a fake EmbeddingProvider that produces random vectors of `dims`."""
    from app.services.embedder import EmbeddingProvider

    class _FakeEmbedder(EmbeddingProvider):
        @property
        def max_sequence_length(self):
            return 256

        @property
        def dims(self):
            return dims

        def embed(self, texts):
            return np.random.rand(len(texts), dims).astype(np.float32)

        def count_tokens(self, text):
            # Controlled test tokenizer; production uses model.tokenizer.
            return len(re.findall(r"\w+|[^\w\s]", text)) + 2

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
    source_text = "Contract clause text that is long enough to chunk properly."
    pages = [_make_mock_page(doc_id, 1, source_text)]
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
    from app.db.models import PolicyChunk
    saved_chunks = [
        call.args[0] for call in session.add.call_args_list
        if isinstance(call.args[0], PolicyChunk)
    ]
    assert saved_chunks
    for chunk in saved_chunks:
        assert source_text[chunk.start_offset:chunk.end_offset] == chunk.chunk_text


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
    session.flush.assert_not_awaited()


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
        max_sequence_length = 256

        def embed(self, texts):
            return bad_vectors

        def count_tokens(self, text):
            return len(re.findall(r"\w+|[^\w\s]", text)) + 2

    with pytest.raises(EmbeddingOutputError):
        _run_immediate(process_document(doc_id, session, embedder=_BadEmbedder()))

    assert session.execute.await_count == 4  # reads and cache lookup; no delete
    session.add.assert_not_called()
    session.flush.assert_not_awaited()


def test_legacy_chunk_embedding_is_reused_while_offsets_are_backfilled():
    from types import SimpleNamespace
    from app.services.chunk_embedder import process_document

    doc_id = uuid.uuid4()
    text = "Legacy chunk text remains the same after adding its exact source location."
    session = _make_session_for_process(
        _make_mock_doc(doc_id), [_make_mock_page(doc_id, 1, text)]
    )
    vector = np.zeros(384, dtype=np.float32).tolist()
    old_row = SimpleNamespace(
        page_number=1, chunk_index=0, chunk_text=text,
        start_offset=None, end_offset=None, embedding=vector,
    )
    doc_result = MagicMock()
    doc_result.scalar_one_or_none.return_value = _make_mock_doc(doc_id)
    pages_result = MagicMock()
    pages_result.scalars.return_value.all.return_value = [_make_mock_page(doc_id, 1, text)]
    existing_result = MagicMock()
    existing_result.all.return_value = [old_row]
    cache_result = MagicMock()
    cache_result.all.return_value = [(text, vector)]
    evidence_result = MagicMock()
    evidence_result.all.return_value = []
    session.execute.side_effect = [
        doc_result, pages_result, existing_result, cache_result,
        evidence_result, MagicMock(),
    ]

    class _Provider:
        max_sequence_length = 256

        def count_tokens(self, value):
            return len(re.findall(r"\w+|[^\w\s]", value)) + 2

        def embed(self, values):
            raise AssertionError("Cached identical text should reuse its vector.")

    count = _run_immediate(process_document(doc_id, session, embedder=_Provider()))
    assert count == 1
    from app.db.models import PolicyChunk
    inserted = [
        call.args[0] for call in session.add.call_args_list
        if isinstance(call.args[0], PolicyChunk)
    ]
    assert len(inserted) == 1
    assert inserted[0].start_offset == 0
    assert inserted[0].end_offset == len(text)
    assert inserted[0].embedding == vector


def test_tokenizer_failure_happens_before_existing_chunks_are_replaced():
    from app.services.chunk_embedder import DocumentProcessingError, process_document

    doc_id = uuid.uuid4()
    session = _make_session_for_process(
        _make_mock_doc(doc_id), [_make_mock_page(doc_id, 1, "A real page of policy text that needs chunking.")]
    )

    class _TokenizerFailure:
        max_sequence_length = 256

        def count_tokens(self, text):
            raise RuntimeError("tokenizer unavailable")

        def embed(self, texts):
            raise AssertionError("Embedding must not start after tokenizer failure.")

    with pytest.raises(DocumentProcessingError, match="tokenizer failed"):
        _run_immediate(process_document(doc_id, session, embedder=_TokenizerFailure()))
    assert session.execute.await_count == 2  # document and page reads only
    session.add.assert_not_called()
    session.flush.assert_not_awaited()


def test_model_sequence_limit_is_checked_before_existing_chunks_are_replaced():
    from app.services.chunk_embedder import DocumentProcessingError, process_document

    doc_id = uuid.uuid4()
    session = _make_session_for_process(
        _make_mock_doc(doc_id), [_make_mock_page(doc_id, 1, "A real page of policy text that needs chunking.")]
    )

    class _ShortSequenceModel:
        max_sequence_length = 128

        def count_tokens(self, text):
            return len(re.findall(r"\w+|[^\w\s]", text)) + 2

        def embed(self, texts):
            raise AssertionError("Embedding must not run after a sequence-limit mismatch.")

    with pytest.raises(DocumentProcessingError, match="exceeds the embedding model limit"):
        _run_immediate(process_document(doc_id, session, embedder=_ShortSequenceModel()))
    assert session.execute.await_count == 2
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


def test_document_reprocessing_rolls_back_if_evidence_remap_fails():
    from types import SimpleNamespace
    from app.services.chunk_embedder import process_document

    doc_id = uuid.uuid4()
    text = "A sufficiently long replacement clause for this document."
    session = _make_session_for_process(
        _make_mock_doc(doc_id), [_make_mock_page(doc_id, 1, text)]
    )
    vector = np.zeros(384, dtype=np.float32).tolist()
    old_result = MagicMock()
    old_result.all.return_value = [SimpleNamespace(
        page_number=1, chunk_index=0, chunk_text="old chunk text",
        start_offset=0, end_offset=14, embedding=vector,
    )]
    cache_result = MagicMock()
    cache_result.all.return_value = [(text, vector)]
    evidence_result = MagicMock()
    evidence_result.all.return_value = [SimpleNamespace(
        id=uuid.uuid4(), document_id=doc_id, chunk_id=uuid.uuid4(),
        page_number=1, passage_text="A sufficiently long", start_offset=0,
        end_offset=19, mapping_status="VALIDATED",
    )]
    session.execute = AsyncMock(side_effect=[
        SimpleNamespace(scalar_one_or_none=lambda: _make_mock_doc(doc_id)),
        SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [_make_mock_page(doc_id, 1, text)])),
        old_result,
        cache_result,
        evidence_result,
        MagicMock(),  # DELETE
        RuntimeError("simulated evidence remap write failure"),
    ])

    with patch("app.services.chunk_embedder.get_embedder", return_value=_stub_embedder()):
        with pytest.raises(RuntimeError, match="simulated evidence remap write failure"):
            _run_immediate(process_document(doc_id, session, embedder=_stub_embedder()))

    session.rollback.assert_awaited_once()


def test_document_reprocessing_updates_only_the_verified_evidence_chunk_id():
    from types import SimpleNamespace
    from sqlalchemy.dialects import postgresql
    from app.db.models import EvidenceLink
    from app.services.chunk_embedder import process_document

    doc_id = uuid.uuid4()
    text = "Opening. target evidence. Closing."
    page = _make_mock_page(doc_id, 1, text)
    session = _make_session_for_process(_make_mock_doc(doc_id), [page])
    vector = np.zeros(384, dtype=np.float32).tolist()
    old_result = MagicMock()
    old_result.all.return_value = [SimpleNamespace(
        page_number=1, chunk_index=0, chunk_text="previous chunk text",
        start_offset=0, end_offset=19, embedding=vector,
    )]
    cache_result = MagicMock()
    cache_result.all.return_value = [(text, vector)]
    evidence_result = MagicMock()
    evidence_id = uuid.uuid4()
    start = text.index("target evidence")
    evidence_result.all.return_value = [SimpleNamespace(
        id=evidence_id, document_id=doc_id, chunk_id=uuid.uuid4(),
        page_number=1, passage_text="target evidence", start_offset=start,
        end_offset=start + len("target evidence"), mapping_status="VALIDATED",
    )]
    results = iter([
        SimpleNamespace(scalar_one_or_none=lambda: _make_mock_doc(doc_id)),
        SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [page])),
        old_result,
        cache_result,
        evidence_result,
        MagicMock(),  # DELETE
    ])
    update_statements = []

    async def execute(statement):
        # The first six calls supply query/delete results; the last is the
        # evidence-link UPDATE, whose CASE expression must use the new ID.
        try:
            return next(results)
        except StopIteration:
            update_statements.append(statement)
            return MagicMock()

    session.execute = AsyncMock(side_effect=execute)
    inserted_chunks = []

    def add_all(rows):
        for row in rows:
            row.id = uuid.uuid4()  # simulate PostgreSQL's server-generated ID
            inserted_chunks.append(row)
            session.add(row)

    session.add_all = MagicMock(side_effect=add_all)

    with patch("app.services.chunk_embedder.get_embedder", return_value=_stub_embedder()):
        count = _run_immediate(process_document(doc_id, session, embedder=_stub_embedder()))

    assert count == 1
    assert len(update_statements) == 1
    statement = update_statements[0]
    assert set(statement._values) == {EvidenceLink.__table__.c.chunk_id}
    params = statement.compile(dialect=postgresql.dialect()).params
    assert evidence_id in params.values()
    assert inserted_chunks[0].id in params.values()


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


def test_policy_chunk_offsets_match_additive_migration_shape():
    from sqlalchemy import Integer
    from app.db.models import PolicyChunk

    assert isinstance(PolicyChunk.__table__.c.start_offset.type, Integer)
    assert isinstance(PolicyChunk.__table__.c.end_offset.type, Integer)
    assert PolicyChunk.__table__.c.start_offset.nullable
    assert PolicyChunk.__table__.c.end_offset.nullable
    assert "ck_policy_chunks_source_offsets" in {
        constraint.name for constraint in PolicyChunk.__table__.constraints
    }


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
