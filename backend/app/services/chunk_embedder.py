"""
Orchestration: load pages → chunk → embed → upsert to policy_chunks.

Idempotency:
  Existing chunks for a document are deleted before new ones are inserted.
  The UNIQUE(document_id, page_number, chunk_index) constraint in the DB
  acts as a secondary guard, but DELETE+INSERT is cleaner than ON CONFLICT
  UPDATE for bulk operations.
"""

from __future__ import annotations

from uuid import UUID

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentPage, PolicyChunk
from app.services.chunker import chunk_pages
from app.core.config import get_settings
from app.services.embedder import EXPECTED_DIMS, EmbeddingProvider, embed_texts_async, get_embedder


class DocumentProcessingError(RuntimeError):
    """Document text or embeddings are incomplete; existing chunks are retained."""


class EmbeddingOutputError(DocumentProcessingError):
    """The embedder returned vectors incompatible with the stored schema."""


async def process_document(
    document_id: UUID,
    session: AsyncSession,
    embedder: EmbeddingProvider | None = None,
) -> int:
    """
    Chunk and embed all pages of a document, persisting results to policy_chunks.

    Idempotent: calling this multiple times for the same document_id replaces
    the previous chunks rather than duplicating them.

    Args:
        document_id: UUID of an already-uploaded document.
        session: SQLAlchemy async session (caller manages commit/rollback).
        embedder: optional provider override (used in tests to inject a mock).

    Returns:
        Number of chunks created.

    Raises:
        ValueError: document not found.
    """
    settings = get_settings()

    # --- Load document and its pages ----------------------------------------
    result = await session.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise ValueError(f"Document {document_id} not found.")

    pages_result = await session.execute(
        select(DocumentPage)
        .where(DocumentPage.document_id == document_id)
        .order_by(DocumentPage.page_number)
    )
    pages = pages_result.scalars().all()

    page_tuples = [(p.page_number, p.raw_text) for p in pages]

    # --- Chunk ----------------------------------------------------------------
    chunks = chunk_pages(
        document_id=str(document_id),
        pages=page_tuples,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )

    if not chunks:
        raise DocumentProcessingError(
            f"Document {document_id} produced no text chunks; existing chunks were preserved."
        )

    # Validate the complete batch before touching existing rows. In particular,
    # never let zip silently turn a short embedding response into partial storage.
    texts = [c.chunk_text for c in chunks]
    try:
        vectors = np.asarray(await embed_texts_async(
            texts, provider=embedder, provider_factory=get_embedder
        ))
    except Exception as exc:
        raise EmbeddingOutputError(
            "Embedding generation failed; existing chunks were preserved."
        ) from exc
    if vectors.shape != (len(chunks), EXPECTED_DIMS):
        raise EmbeddingOutputError(
            f"Embedder returned shape {vectors.shape}; expected ({len(chunks)}, {EXPECTED_DIMS}). "
            "Existing chunks were preserved."
        )
    if not np.issubdtype(vectors.dtype, np.number) or not np.isfinite(vectors).all():
        raise EmbeddingOutputError(
            "Embedder returned non-numeric or non-finite vectors; "
            "existing chunks were preserved."
        )
    vectors = vectors.astype(np.float32, copy=False)

    # --- Delete existing chunks for idempotency ------------------------------
    await session.execute(
        delete(PolicyChunk).where(PolicyChunk.document_id == document_id)
    )
    await session.flush()

    # --- Insert ---------------------------------------------------------------
    for chunk, vector in zip(chunks, vectors):
        session.add(
            PolicyChunk(
                document_id=document_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.chunk_text,
                embedding=vector.tolist(),   # pgvector accepts a plain list
            )
        )

    await session.flush()
    return len(chunks)
