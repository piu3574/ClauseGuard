"""
Chunk and embedding endpoints.

⚠ SECURITY NOTE: Currently unauthenticated — add auth before production use.

Endpoints:
  POST /api/documents/{document_id}/process
      Chunk and embed an already-uploaded document.
      Idempotent: reprocessing replaces existing chunks.
"""

from __future__ import annotations

import logging
from time import perf_counter
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.schemas.chunks import ProcessDocumentResponse
from app.services.chunk_embedder import DocumentProcessingError, process_document

router = APIRouter(tags=["embeddings"])
logger = logging.getLogger(__name__)


@router.post(
    "/documents/{document_id}/process",
    response_model=ProcessDocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Chunk and embed a document",
    description=(
        "Splits the document's extracted page text into overlapping chunks, "
        "generates 384-dimensional embeddings with all-MiniLM-L6-v2, and "
        "stores them in `policy_chunks`. "
        "Reprocessing a document replaces its previous chunks (idempotent). "
        "**Currently unauthenticated.**"
    ),
)
async def process_document_endpoint(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> ProcessDocumentResponse:
    processing_started = perf_counter()
    try:
        count = await process_document(document_id, session)
        commit_started = perf_counter()
        await session.commit()
        logger.info(
            "Document preparation transaction committed document_id=%s chunk_count=%s "
            "commit_seconds=%.2f total_elapsed_seconds=%.2f",
            document_id, count, perf_counter() - commit_started,
            perf_counter() - processing_started,
        )
    except ValueError as exc:
        # Document not found
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {exc}",
        )

    return ProcessDocumentResponse(
        document_id=document_id,
        chunks_created=count,
        message=f"Successfully created {count} chunk(s).",
    )
