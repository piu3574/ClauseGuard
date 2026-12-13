"""
Tests for document upload, listing, and retrieval endpoints.

All database I/O is mocked — these tests verify routing, validation,
extraction, and error-mapping logic without a real PostgreSQL connection.

What is tested:
  - Valid policy and contract PDF uploads succeed (201)
  - Invalid content-type returns 415
  - Empty file returns 400
  - Missing PDF magic bytes returns 400
  - File exceeding size limit returns 413
  - Scanned (image-only) PDF returns 422
  - Corrupt PDF bytes return 400
  - Unexpected extraction error returns 500
  - DB commit failure returns 500
  - List documents returns 200
  - Get document by ID returns 200 with pages
  - Get unknown document returns 404

What is NOT tested here (requires a live database):
  - Actual data persistence to PostgreSQL
  - Duplicate file_hash handling
  - Cascade deletes
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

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
# PDF fixtures built with PyMuPDF so they are real, openable PDFs
# ---------------------------------------------------------------------------

def _make_pdf(text: str) -> bytes:
    import fitz
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), text, fontsize=11)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _scanned_pdf() -> bytes:
    """Valid PDF with no text layer — simulates an image-only scan."""
    import fitz
    doc = fitz.open()
    doc.new_page(width=595, height=842)   # blank page, no text
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


GOOD_TEXT = "This document contains sufficient extractable text for ClauseGuard processing."


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_mock_doc(name: str = "upload.pdf", doc_type: DocumentType = DocumentType.policy):
    from app.db.models import Document
    doc = MagicMock(spec=Document)
    doc.id = uuid.uuid4()
    doc.name = name
    doc.doc_type = doc_type
    doc.file_hash = "a" * 64
    doc.page_count = 1
    doc.uploaded_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    doc.metadata_ = {}
    doc.pages = []
    return doc


def _session_that_succeeds(doc: MagicMock):
    """Return a mock session whose refresh() copies attributes onto the passed object."""
    mock = AsyncMock()
    mock.add = MagicMock()
    mock.flush = AsyncMock()

    async def _refresh(obj):
        for attr in ("id", "name", "doc_type", "file_hash", "page_count",
                     "uploaded_at", "metadata_", "pages"):
            if hasattr(doc, attr):
                setattr(obj, attr, getattr(doc, attr))

    mock.refresh = _refresh
    mock.commit = AsyncMock()

    result = MagicMock()
    result.scalars.return_value.all.return_value = []
    result.scalar_one_or_none.return_value = None
    mock.execute = AsyncMock(return_value=result)
    return mock


def _session_with_commit_error():
    mock = AsyncMock()
    mock.add = MagicMock()
    mock.flush = AsyncMock()
    mock.commit = AsyncMock(side_effect=Exception("DB offline"))
    return mock


def _session_returning_docs(docs: list):
    mock = AsyncMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = docs
    result.scalar_one_or_none.return_value = None
    mock.execute = AsyncMock(return_value=result)
    return mock


def _session_returning_doc(doc):
    mock = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = doc
    mock.execute = AsyncMock(return_value=result)
    return mock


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
# Upload — valid files
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upload_policy_success(client):
    pdf = _make_pdf(GOOD_TEXT)
    mock_doc = _make_mock_doc(name="policy.pdf", doc_type=DocumentType.policy)
    mock_session = _session_that_succeeds(mock_doc)

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("policy.pdf", pdf, "application/pdf")},
    )
    app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    assert body["doc_type"] == "policy"
    assert body["name"] == "policy.pdf"


@pytest.mark.asyncio
async def test_upload_contract_success(client):
    pdf = _make_pdf(GOOD_TEXT)
    mock_doc = _make_mock_doc(name="contract.pdf", doc_type=DocumentType.vendor_contract)
    mock_session = _session_that_succeeds(mock_doc)

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/contract",
        files={"file": ("contract.pdf", pdf, "application/pdf")},
    )
    app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["doc_type"] == "vendor_contract"


@pytest.mark.asyncio
async def test_upload_saves_original_pdf_with_server_generated_filename(client, tmp_path):
    from types import SimpleNamespace

    pdf = _make_pdf(GOOD_TEXT)
    mock_doc = _make_mock_doc(name="../../outside.pdf", doc_type=DocumentType.policy)
    mock_session = _session_that_succeeds(mock_doc)

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(max_upload_bytes=20 * 1024 * 1024, document_storage_dir=tmp_path),
    ):
        response = await client.post(
            "/api/documents/policy",
            files={"file": ("../../outside.pdf", pdf, "application/pdf")},
        )
    app.dependency_overrides.clear()

    assert response.status_code == 201
    stored_document = mock_session.add.call_args_list[0].args[0]
    assert stored_document.storage_path.endswith(".pdf")
    assert "/" not in stored_document.storage_path
    assert "\\" not in stored_document.storage_path
    saved_pdf = tmp_path / stored_document.storage_path
    assert saved_pdf.read_bytes() == pdf


@pytest.mark.asyncio
async def test_upload_commit_failure_removes_saved_pdf(client, tmp_path):
    from types import SimpleNamespace

    pdf = _make_pdf(GOOD_TEXT)
    mock_session = _session_with_commit_error()

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(max_upload_bytes=20 * 1024 * 1024, document_storage_dir=tmp_path),
    ):
        response = await client.post(
            "/api/documents/policy",
            files={"file": ("policy.pdf", pdf, "application/pdf")},
        )
    app.dependency_overrides.clear()

    assert response.status_code == 500
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Upload — validation failures
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upload_wrong_content_type(client):
    # Session override needed: FastAPI injects the dependency before the route body runs
    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("doc.txt", b"hello world", "text/plain")},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 415


@pytest.mark.asyncio
async def test_upload_empty_file(client):
    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_upload_not_a_pdf(client):
    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("fake.pdf", b"This is definitely not a pdf", "application/pdf")},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_upload_exceeds_size_limit(client):
    pdf = _make_pdf(GOOD_TEXT)

    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    with patch("app.api.routes.documents.get_settings") as mock_cfg:
        cfg = MagicMock()
        cfg.max_upload_bytes = 10
        mock_cfg.return_value = cfg
        response = await client.post(
            "/api/documents/policy",
            files={"file": ("big.pdf", pdf, "application/pdf")},
        )
    app.dependency_overrides.clear()
    assert response.status_code == 413


# ---------------------------------------------------------------------------
# Upload — extraction failures
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upload_scanned_pdf(client):
    pdf = _scanned_pdf()

    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("scanned.pdf", pdf, "application/pdf")},
    )
    app.dependency_overrides.clear()

    assert response.status_code == 422
    detail = response.json()["detail"].lower()
    assert "scanned" in detail or "ocr" in detail


@pytest.mark.asyncio
async def test_upload_corrupt_pdf(client):
    """Bytes start with %PDF but are otherwise garbage."""
    junk = b"%PDF-1.4 \x00\x01\x02\x03 corrupted"

    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("corrupt.pdf", junk, "application/pdf")},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_upload_unexpected_extraction_error(client):
    pdf = _make_pdf(GOOD_TEXT)

    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    with patch("app.api.routes.documents.extract_pages", side_effect=RuntimeError("boom")):
        response = await client.post(
            "/api/documents/policy",
            files={"file": ("test.pdf", pdf, "application/pdf")},
        )
    app.dependency_overrides.clear()
    assert response.status_code == 500


# ---------------------------------------------------------------------------
# Upload — database failure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upload_db_commit_failure(client):
    pdf = _make_pdf(GOOD_TEXT)
    mock_session = _session_with_commit_error()

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/documents/policy",
        files={"file": ("test.pdf", pdf, "application/pdf")},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 500


# ---------------------------------------------------------------------------
# List documents
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_documents_empty(client):
    async def _override():
        yield _session_returning_docs([])

    app.dependency_overrides[get_session] = _override
    response = await client.get("/api/documents")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.asyncio
async def test_list_documents_returns_items(client):
    mock_doc = _make_mock_doc()
    mock_session = _session_returning_docs([mock_doc])

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    response = await client.get("/api/documents")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert len(response.json()) == 1


# ---------------------------------------------------------------------------
# Get document by ID
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_document_not_found(client):
    async def _override():
        yield _session_returning_doc(None)

    app.dependency_overrides[get_session] = _override
    response = await client.get(f"/api/documents/{uuid.uuid4()}")
    app.dependency_overrides.clear()

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_document_returns_pages(client):
    from app.db.models import DocumentPage

    mock_doc = _make_mock_doc()
    mock_page = MagicMock(spec=DocumentPage)
    mock_page.id = uuid.uuid4()
    mock_page.document_id = mock_doc.id
    mock_page.page_number = 1
    mock_page.raw_text = "Page one text"
    mock_page.word_map = None
    mock_page.page_geometry = None
    mock_doc.pages = [mock_page]

    async def _override():
        yield _session_returning_doc(mock_doc)

    app.dependency_overrides[get_session] = _override
    response = await client.get(f"/api/documents/{mock_doc.id}")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert "pages" in body
    assert len(body["pages"]) == 1
    assert body["pages"][0]["page_number"] == 1


@pytest.mark.asyncio
async def test_get_original_pdf_returns_stored_file_inline(client, tmp_path):
    from types import SimpleNamespace

    pdf = _make_pdf(GOOD_TEXT)
    mock_doc = _make_mock_doc()
    mock_doc.storage_path = f"{uuid.uuid4().hex}.pdf"
    (tmp_path / mock_doc.storage_path).write_bytes(pdf)
    mock_session = _session_returning_doc(mock_doc)

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(
            local_pdf_download_enabled=True,
            document_storage_dir=tmp_path,
        ),
    ):
        response = await client.get(f"/api/documents/{mock_doc.id}/pdf")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "inline" in response.headers["content-disposition"]
    assert response.content == pdf


@pytest.mark.asyncio
async def test_get_original_pdf_missing_document_returns_404(client, tmp_path):
    from types import SimpleNamespace

    mock_session = _session_returning_doc(None)

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(
            local_pdf_download_enabled=True,
            document_storage_dir=tmp_path,
        ),
    ):
        response = await client.get(f"/api/documents/{uuid.uuid4()}/pdf")
    app.dependency_overrides.clear()

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


@pytest.mark.asyncio
async def test_get_original_pdf_missing_file_returns_404(client, tmp_path):
    from types import SimpleNamespace

    mock_doc = _make_mock_doc()
    mock_doc.storage_path = f"{uuid.uuid4().hex}.pdf"

    async def _override():
        yield _session_returning_doc(mock_doc)

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(
            local_pdf_download_enabled=True,
            document_storage_dir=tmp_path,
        ),
    ):
        response = await client.get(f"/api/documents/{mock_doc.id}/pdf")
    app.dependency_overrides.clear()

    assert response.status_code == 404
    assert response.json()["detail"] == "Original PDF not found."


@pytest.mark.asyncio
async def test_get_original_pdf_rejects_traversal_storage_key(client, tmp_path):
    from types import SimpleNamespace

    outside_pdf = tmp_path.parent / "outside.pdf"
    outside_pdf.write_bytes(_make_pdf(GOOD_TEXT))
    mock_doc = _make_mock_doc()
    mock_doc.storage_path = "../outside.pdf"

    async def _override():
        yield _session_returning_doc(mock_doc)

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(
            local_pdf_download_enabled=True,
            document_storage_dir=tmp_path,
        ),
    ):
        response = await client.get(f"/api/documents/{mock_doc.id}/pdf")
    app.dependency_overrides.clear()

    assert response.status_code == 404
    assert response.json()["detail"] == "Original PDF not found."


@pytest.mark.asyncio
async def test_get_original_pdf_is_disabled_by_default(client, tmp_path):
    from types import SimpleNamespace

    mock_session = _session_returning_doc(_make_mock_doc())

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(
            local_pdf_download_enabled=False,
            document_storage_dir=tmp_path,
        ),
    ):
        response = await client.get(f"/api/documents/{uuid.uuid4()}/pdf")
    app.dependency_overrides.clear()

    assert response.status_code == 404
    mock_session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_original_pdf_rejects_non_loopback_client(tmp_path):
    from types import SimpleNamespace

    from httpx import ASGITransport, AsyncClient

    mock_session = _session_returning_doc(_make_mock_doc())

    async def _override():
        yield mock_session

    app.dependency_overrides[get_session] = _override
    with patch(
        "app.api.routes.documents.get_settings",
        return_value=SimpleNamespace(
            local_pdf_download_enabled=True,
            document_storage_dir=tmp_path,
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app, client=("192.0.2.10", 12345)),
            base_url="http://testserver",
        ) as remote_client:
            response = await remote_client.get(f"/api/documents/{uuid.uuid4()}/pdf")
    app.dependency_overrides.clear()

    assert response.status_code == 404
    mock_session.execute.assert_not_awaited()
