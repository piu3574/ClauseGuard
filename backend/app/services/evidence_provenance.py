"""Source validation for persisted finding evidence."""

from __future__ import annotations

from typing import Any, Iterable
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentPage, PolicyChunk


def match_validated_evidence_to_chunk(
    *,
    evidence: Any,
    page: Any,
    new_chunks: Iterable[Any],
) -> UUID | None:
    """Return the unique new chunk containing a previously validated passage.

    Matching is based only on the saved half-open offsets and canonical page
    text. It deliberately does not search for passage text, so repeated quotes
    cannot be attached to an arbitrary occurrence.
    """
    if getattr(evidence, "mapping_status", None) != "VALIDATED" or page is None:
        return None

    document_id = getattr(evidence, "document_id", None)
    page_number = getattr(evidence, "page_number", None)
    start = getattr(evidence, "start_offset", None)
    end = getattr(evidence, "end_offset", None)
    passage = getattr(evidence, "passage_text", None)
    raw_text = getattr(page, "raw_text", None)
    if (document_id != getattr(page, "document_id", None)
            or page_number != getattr(page, "page_number", None)
            or type(start) is not int or type(end) is not int
            or start < 0 or end <= start
            or not isinstance(passage, str)
            or not isinstance(raw_text, str)
            or end > len(raw_text)
            or raw_text[start:end] != passage):
        return None

    matches: list[UUID] = []
    for chunk in new_chunks:
        chunk_start = getattr(chunk, "start_offset", None)
        chunk_end = getattr(chunk, "end_offset", None)
        chunk_text = getattr(chunk, "chunk_text", None)
        chunk_id = getattr(chunk, "id", None)
        if (getattr(chunk, "document_id", None) != document_id
                or getattr(chunk, "page_number", None) != page_number
                or not isinstance(chunk_id, UUID)
                or type(chunk_start) is not int or type(chunk_end) is not int
                or chunk_start < 0 or chunk_end <= chunk_start
                or chunk_end > len(raw_text)
                or raw_text[chunk_start:chunk_end] != chunk_text
                or chunk_start > start or chunk_end < end):
            continue
        matches.append(chunk_id)

    return matches[0] if len(matches) == 1 else None


async def validate_evidence_mappings(
    session: AsyncSession,
    citations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return evidence records with validated offsets or explicit failure state.

    Missing offsets are UNAVAILABLE. Proposed offsets that fail source chunk,
    page, bounds, or exact-text checks become INVALID and are cleared.
    """
    if not citations:
        return []

    document_ids = {item["document_id"] for item in citations}
    page_numbers = {item["page_number"] for item in citations}
    chunk_ids = {item.get("chunk_id") for item in citations if item.get("chunk_id")}

    pages = (await session.execute(
        select(DocumentPage).where(
            DocumentPage.document_id.in_(document_ids),
            DocumentPage.page_number.in_(page_numbers),
        )
    )).scalars().all()
    page_map = {(item.document_id, item.page_number): item for item in pages}
    chunks = (await session.execute(
        select(PolicyChunk).where(PolicyChunk.id.in_(chunk_ids))
    )).scalars().all() if chunk_ids else []
    chunk_map = {item.id: item for item in chunks}

    validated: list[dict[str, Any]] = []
    for citation in citations:
        item = dict(citation)
        start = item.get("start_offset")
        end = item.get("end_offset")
        chunk = chunk_map.get(item.get("chunk_id"))
        page = page_map.get((item["document_id"], item["page_number"]))

        source_matches = bool(
            chunk is not None
            and chunk.document_id == item["document_id"]
            and chunk.page_number == item["page_number"]
            and page is not None
        )
        if start is None and end is None:
            item["mapping_status"] = "UNAVAILABLE" if source_matches else "INVALID"
            item["start_offset"] = item["end_offset"] = None
        elif (type(start) is not int or type(end) is not int or start < 0 or end <= start
              or not source_matches or page is None or chunk is None
              or chunk.start_offset is None or chunk.end_offset is None
              or chunk.start_offset < 0 or chunk.end_offset > len(page.raw_text)
              or page.raw_text[chunk.start_offset:chunk.end_offset] != chunk.chunk_text
              or start < chunk.start_offset or end > chunk.end_offset
              or end > len(page.raw_text)
              or page.raw_text[start:end] != item["passage_text"]):
            item["mapping_status"] = "INVALID"
            item["start_offset"] = item["end_offset"] = None
        else:
            item["mapping_status"] = "VALIDATED"
        validated.append(item)
    return validated


def retrieved_evidence(
    *,
    document_id: UUID,
    chunk_id: UUID,
    page_number: int,
    passage_text: str,
    start_offset: int | None,
    end_offset: int | None,
    similarity_score: float | None = None,
) -> dict[str, Any]:
    """Build a consistent evidence record from a retrieval result."""
    return {
        "document_id": document_id,
        "chunk_id": chunk_id,
        "page_number": page_number,
        "passage_text": passage_text,
        "start_offset": start_offset,
        "end_offset": end_offset,
        "similarity_score": similarity_score,
    }
