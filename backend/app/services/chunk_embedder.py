"""
Orchestration: load pages → chunk → embed → upsert to policy_chunks.

Idempotency:
  Existing chunks for a document are deleted before new ones are inserted.
  The UNIQUE(document_id, page_number, chunk_index) constraint in the DB
  acts as a secondary guard, but DELETE+INSERT is cleaner than ON CONFLICT
  UPDATE for bulk operations.
"""

from __future__ import annotations

import logging
from time import perf_counter
from uuid import UUID

import numpy as np
from sqlalchemy import case, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentPage, EvidenceLink, PolicyChunk
from app.services.chunker import ChunkTokenizerUnavailableError, chunk_pages
from app.core.config import get_settings
from app.services.embedder import EXPECTED_DIMS, EmbeddingProvider, embed_texts_async, get_embedder
from app.services.evidence_provenance import match_validated_evidence_to_chunk

logger = logging.getLogger(__name__)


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
    processing_started = perf_counter()
    settings = get_settings()

    # --- Load document and its pages ----------------------------------------
    result = await session.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise ValueError(f"Document {document_id} not found.")

    pages_started = perf_counter()
    pages_result = await session.execute(
        select(DocumentPage)
        .where(DocumentPage.document_id == document_id)
        .order_by(DocumentPage.page_number)
    )
    pages = pages_result.scalars().all()
    logger.info(
        "Document pages loaded page_count=%s elapsed_seconds=%.2f",
        len(pages), perf_counter() - pages_started,
    )

    page_tuples = [(p.page_number, p.raw_text) for p in pages]

    # --- Chunk ----------------------------------------------------------------
    chunk_started = perf_counter()
    selected_embedder = embedder
    token_counter = None
    if any(text.strip() for _, text in page_tuples):
        try:
            selected_embedder = selected_embedder or get_embedder()
            token_counter = getattr(selected_embedder, "count_tokens", None)
        except Exception as exc:
            raise DocumentProcessingError(
                "The all-MiniLM-L6-v2 tokenizer could not be loaded; "
                "token-aware chunking cannot proceed."
            ) from exc
        if not callable(token_counter):
            raise DocumentProcessingError(
                "The embedding provider does not expose its tokenizer; "
                "token-aware chunking cannot proceed."
            )
        model_limit = getattr(selected_embedder, "max_sequence_length", None)
        if not isinstance(model_limit, int) or model_limit < 1:
            raise DocumentProcessingError(
                "The embedding provider does not expose its sequence limit; "
                "safe chunking cannot be verified."
            )
        if settings.chunk_max_tokens > model_limit:
            raise DocumentProcessingError(
                f"Configured chunk token target ({settings.chunk_max_tokens}) exceeds "
                f"the embedding model limit ({model_limit}); refusing potentially truncated input."
            )
    try:
        chunks = chunk_pages(
            document_id=str(document_id),
            pages=page_tuples,
            token_counter=token_counter,
            max_tokens=settings.chunk_max_tokens,
        )
    except ChunkTokenizerUnavailableError as exc:
        raise DocumentProcessingError(str(exc)) from exc

    if not chunks:
        raise DocumentProcessingError(
            f"Document {document_id} produced no text chunks; existing chunks were preserved."
        )
    logger.info(
        "Document chunking completed page_count=%s chunk_count=%s max_tokens=%s elapsed_seconds=%.2f",
        len(pages), len(chunks), settings.chunk_max_tokens,
        perf_counter() - chunk_started,
    )

    existing_result = await session.execute(
        select(
            PolicyChunk.page_number, PolicyChunk.chunk_index, PolicyChunk.chunk_text,
            PolicyChunk.start_offset, PolicyChunk.end_offset, PolicyChunk.embedding,
        )
        .where(PolicyChunk.document_id == document_id)
        .order_by(PolicyChunk.page_number, PolicyChunk.chunk_index)
    )
    existing_rows = existing_result.all()
    expected_rows = [
        (chunk.page_number, chunk.chunk_index, chunk.chunk_text, chunk.start_offset, chunk.end_offset)
        for chunk in chunks
    ]
    if (len(existing_rows) == len(expected_rows)
            and all(
                (row.page_number, row.chunk_index, row.chunk_text, row.start_offset, row.end_offset) == expected
                and row.embedding is not None
                and len(row.embedding) == EXPECTED_DIMS
                for row, expected in zip(existing_rows, expected_rows)
            )):
        logger.info(
            "Document embeddings reused document_id=%s chunk_count=%s reason=unchanged_document elapsed_seconds=%.2f",
            document_id, len(chunks), perf_counter() - processing_started,
        )
        return len(chunks)

    # Reuse vectors already stored for identical text (including repeat uploads),
    # and batch only the previously unseen text through Sentence Transformers.
    embedding_started = perf_counter()
    unique_texts = list(dict.fromkeys(chunk.chunk_text for chunk in chunks))
    vector_cache: dict[str, np.ndarray] = {}
    for offset in range(0, len(unique_texts), 300):
        text_batch = unique_texts[offset:offset + 300]
        cached_result = await session.execute(
            select(PolicyChunk.chunk_text, PolicyChunk.embedding)
            .where(
                PolicyChunk.embedding.is_not(None),
                PolicyChunk.chunk_text.in_(text_batch),
            )
        )
        for text, vector in cached_result.all():
            vector_cache.setdefault(text, np.asarray(vector, dtype=np.float32))
    missing_texts = [text for text in unique_texts if text not in vector_cache]
    if missing_texts:
        try:
            embedded = np.asarray(await embed_texts_async(
                missing_texts, provider=selected_embedder, provider_factory=get_embedder
            ))
        except Exception as exc:
            raise EmbeddingOutputError(
                "Embedding generation failed; existing chunks were preserved."
            ) from exc
        if embedded.shape != (len(missing_texts), EXPECTED_DIMS):
            raise EmbeddingOutputError(
                f"Embedder returned shape {embedded.shape}; expected ({len(missing_texts)}, {EXPECTED_DIMS}). "
                "Existing chunks were preserved."
            )
        if not np.issubdtype(embedded.dtype, np.number) or not np.isfinite(embedded).all():
            raise EmbeddingOutputError(
                "Embedder returned non-numeric or non-finite vectors; existing chunks were preserved."
            )
        embedded = embedded.astype(np.float32, copy=False)
        vector_cache.update({text: embedded[index] for index, text in enumerate(missing_texts)})
    vectors = np.stack([vector_cache[chunk.chunk_text] for chunk in chunks])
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
    logger.info(
        "Document embeddings prepared chunk_count=%s reused_text_count=%s generated_text_count=%s "
        "elapsed_seconds=%.2f",
        len(chunks), len(unique_texts) - len(missing_texts), len(missing_texts),
        perf_counter() - embedding_started,
    )

    # Snapshot evidence links attached to the old chunks before deletion. The
    # FK uses ON DELETE SET NULL; keeping these source fields lets us safely
    # restore only links whose exact source range fits one new chunk.
    evidence_result = await session.execute(
        select(
            EvidenceLink.id, EvidenceLink.document_id, EvidenceLink.chunk_id,
            EvidenceLink.page_number, EvidenceLink.passage_text,
            EvidenceLink.start_offset, EvidenceLink.end_offset,
            EvidenceLink.mapping_status,
        )
        .join(PolicyChunk, EvidenceLink.chunk_id == PolicyChunk.id)
        .where(PolicyChunk.document_id == document_id)
    )
    evidence_rows = evidence_result.all()

    # --- Delete existing chunks for idempotency ------------------------------
    persistence_started = perf_counter()
    try:
        await session.execute(
            delete(PolicyChunk).where(PolicyChunk.document_id == document_id)
        )
        await session.flush()

        # --- Insert -----------------------------------------------------------
        new_chunk_rows = [
            PolicyChunk(
                document_id=document_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.chunk_text,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                embedding=vector.tolist(),   # pgvector accepts a plain list
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        session.add_all(new_chunk_rows)
        await session.flush()

        page_map = {(page.document_id, page.page_number): page for page in pages}
        remapped_ids: dict[UUID, UUID] = {}
        for row in evidence_rows:
            page = page_map.get((row.document_id, row.page_number))
            new_id = match_validated_evidence_to_chunk(
                evidence=row,
                page=page,
                new_chunks=new_chunk_rows,
            )
            if new_id is not None:
                remapped_ids[row.id] = new_id

        # The FK action nulls deleted references. Explicitly write the chosen
        # association (or NULL) for every captured link in this transaction;
        # evidence text, offsets, status, and link IDs are left untouched.
        evidence_ids = [row.id for row in evidence_rows]
        if evidence_ids:
            chunk_id_value = (
                case(remapped_ids, value=EvidenceLink.id, else_=None)
                if remapped_ids else None
            )
            await session.execute(
                update(EvidenceLink)
                .where(EvidenceLink.id.in_(evidence_ids))
                .values(chunk_id=chunk_id_value)
            )
    except Exception:
        # The caller owns commit, but this service owns the destructive
        # replacement boundary. Roll back delete, inserts, and remaps together.
        await session.rollback()
        raise

    logger.info(
        "Document chunk persistence completed chunk_count=%s elapsed_seconds=%.2f",
        len(chunks), perf_counter() - persistence_started,
    )
    logger.info(
        "Document processing completed chunk_count=%s total_elapsed_seconds=%.2f",
        len(chunks), perf_counter() - processing_started,
    )
    return len(chunks)
