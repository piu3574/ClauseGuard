"""
Document upload, listing, and retrieval endpoints.

⚠ SECURITY NOTE: These endpoints are currently unauthenticated.
  Authentication and authorisation will be added in a future phase.
  Do not expose this API publicly without adding auth first.

Endpoints:
  POST /api/documents/policy    — upload a policy PDF
  POST /api/documents/contract  — upload a vendor contract PDF
  GET  /api/documents           — list all documents
  GET  /api/documents/{id}      — retrieve document metadata + extracted pages
"""

from __future__ import annotations

import io
import ipaddress
import logging
from time import perf_counter
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings, parse_uuid_allowlist
from app.db.models import Document, DocumentPage, DocumentType
from app.db.session import get_session
from app.schemas.documents import DocumentResponse, DocumentWithPagesResponse
from app.services.pdf_extractor import (
    EmptyPDFError,
    InvalidPDFError,
    ScannedPDFError,
    extract_pages,
)
from app.services.pdf_storage import (
    remove_original_pdf,
    resolve_original_pdf,
    save_original_pdf,
)

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

# PDF magic bytes — every valid PDF starts with %PDF
_PDF_MAGIC = b"%PDF"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_upload(file: UploadFile, raw: bytes, max_bytes: int) -> None:
    """
    Validate content-type, magic bytes, size, and non-emptiness.
    Raises HTTPException on any violation.
    """
    # Content-Type header check (browser-supplied, not fully trusted)
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are accepted (content-type must be application/pdf).",
        )

    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if not raw.startswith(_PDF_MAGIC):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File does not appear to be a valid PDF (missing %PDF header).",
        )

    if len(raw) > max_bytes:
        mb = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the maximum allowed size of {mb} MB.",
        )


async def _ingest_pdf(
    file: UploadFile,
    doc_type: DocumentType,
    session: AsyncSession,
) -> Document:
    """
    Core ingestion logic shared by both upload endpoints.
    Reads, validates, extracts, and persists the document.
    """
    upload_started = perf_counter()
    settings = get_settings()
    raw: bytes = await file.read()

    _validate_upload(file, raw, settings.max_upload_bytes)

    # --- Extract text -------------------------------------------------------
    extraction_started = perf_counter()
    try:
        pages, file_hash = extract_pages(raw)
    except InvalidPDFError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except EmptyPDFError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except ScannedPDFError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected extraction error: {exc}",
        )
    text_char_count = sum(len(page.text) for page in pages)
    logger.info(
        "PDF text extraction completed doc_type=%s page_count=%s text_chars=%s elapsed_seconds=%.2f",
        doc_type.value, len(pages), text_char_count, perf_counter() - extraction_started,
    )

    persistence_started = perf_counter()
    storage_key: str | None = None
    doc: Document | None = None
    try:
        # Flush to obtain the database-generated document ID before storing the
        # PDF. The storage service uses its own UUID filename, never file.filename.
        doc = Document(
            name=file.filename or "unnamed.pdf",
            doc_type=doc_type,
            file_hash=file_hash,
            page_count=len(pages),
            metadata_={},
        )
        session.add(doc)
        await session.flush()

        storage_key = save_original_pdf(raw, settings.document_storage_dir)
        doc.storage_path = storage_key

        # --- Persist pages --------------------------------------------------
        for p in pages:
            session.add(
                DocumentPage(
                    document_id=doc.id,
                    page_number=p.page_number,
                    raw_text=p.text,
                    word_map=p.word_map,
                    page_geometry=p.geometry,
                )
            )

        await session.commit()
    except Exception as exc:
        try:
            await session.rollback()
        except Exception:
            logger.exception("Document upload rollback failed")
        if storage_key is not None:
            remove_original_pdf(storage_key, settings.document_storage_dir)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save document and its original PDF.",
        ) from exc

    assert doc is not None
    await session.refresh(doc)
    logger.info(
        "Document upload completed doc_type=%s page_count=%s text_chars=%s pdf_bytes=%s "
        "persistence_seconds=%.2f total_elapsed_seconds=%.2f",
        doc_type.value, len(pages), text_char_count, len(raw),
        perf_counter() - persistence_started, perf_counter() - upload_started,
    )
    return doc

# ---------------------------------------------------------------------------

@router.post(
    "/policy",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a policy PDF",
    description=(
        "Accepts a PDF policy document, extracts text page by page, "
        "and stores it as doc_type='policy'. "
        "**Currently unauthenticated — add auth before production use.**"
    ),
)
async def upload_policy(
    file: UploadFile,
    session: AsyncSession = Depends(get_session),
) -> DocumentResponse:
    doc = await _ingest_pdf(file, DocumentType.policy, session)
    return DocumentResponse.model_validate(doc)


@router.post(
    "/contract",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a vendor contract PDF",
    description=(
        "Accepts a PDF vendor contract, extracts text page by page, "
        "and stores it as doc_type='vendor_contract'. "
        "**Currently unauthenticated — add auth before production use.**"
    ),
)
async def upload_contract(
    file: UploadFile,
    session: AsyncSession = Depends(get_session),
) -> DocumentResponse:
    doc = await _ingest_pdf(file, DocumentType.vendor_contract, session)
    return DocumentResponse.model_validate(doc)


# ---------------------------------------------------------------------------
# List / retrieve endpoints
# ---------------------------------------------------------------------------

@router.get(
    "",
    response_model=list[DocumentResponse],
    summary="List all documents",
)
async def list_documents(
    session: AsyncSession = Depends(get_session),
) -> list[DocumentResponse]:
    settings = get_settings()
    statement = select(Document).order_by(Document.uploaded_at.desc())
    if settings.public_demo_read_only:
        public_ids = parse_uuid_allowlist(
            settings.public_demo_pdf_document_ids, "PUBLIC_DEMO_PDF_DOCUMENT_IDS"
        )
        if not public_ids:
            return []
        statement = statement.where(Document.id.in_(public_ids))
    result = await session.execute(statement)
    docs = result.scalars().all()
    return [DocumentResponse.model_validate(d) for d in docs]


@router.get(
    "/{document_id}",
    response_model=DocumentWithPagesResponse,
    summary="Get a document with its extracted pages",
)
async def get_document(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> DocumentWithPagesResponse:
    settings = get_settings()
    if settings.public_demo_read_only:
        public_ids = parse_uuid_allowlist(
            settings.public_demo_pdf_document_ids, "PUBLIC_DEMO_PDF_DOCUMENT_IDS"
        )
        if document_id not in public_ids:
            raise HTTPException(status_code=404, detail="Document not found.")

    result = await session.execute(
        select(Document)
        .options(selectinload(Document.pages))
        .where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )

    # Sort pages by page_number before returning
    doc.pages.sort(key=lambda p: p.page_number)
    return DocumentWithPagesResponse.model_validate(doc)


@router.get(
    "/{document_id}/pdf",
    response_class=FileResponse,
    summary="Retrieve an uploaded original PDF",
    description=(
        "In local mode, this unauthenticated endpoint is disabled by default and "
        "serves loopback clients only when LOCAL_PDF_DOWNLOAD_ENABLED=true. In "
        "PUBLIC_DEMO_READ_ONLY mode, it serves only document IDs explicitly listed "
        "in PUBLIC_DEMO_PDF_DOCUMENT_IDS."
    ),
)
async def get_original_pdf(
    document_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> FileResponse:
    settings = get_settings()
    if settings.public_demo_read_only:
        public_ids = parse_uuid_allowlist(
            settings.public_demo_pdf_document_ids, "PUBLIC_DEMO_PDF_DOCUMENT_IDS"
        )
        if document_id not in public_ids:
            raise HTTPException(status_code=404, detail="PDF retrieval is not available.")
    else:
        if not settings.local_pdf_download_enabled:
            raise HTTPException(status_code=404, detail="PDF retrieval is not available.")

        client_host = request.client.host if request.client is not None else None
        try:
            is_loopback = bool(client_host) and ipaddress.ip_address(client_host).is_loopback
        except ValueError:
            is_loopback = False
        if not is_loopback:
            raise HTTPException(status_code=404, detail="PDF retrieval is not available.")

    result = await session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    pdf_path = resolve_original_pdf(document.storage_path, settings.document_storage_dir)
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="Original PDF not found.")

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"{document_id}.pdf",
        content_disposition_type="inline",
    )
