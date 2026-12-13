"""
Hybrid retrieval endpoint.

⚠ SECURITY NOTE: Currently unauthenticated — add auth before production use.

Endpoints:
  POST /api/retrieval/search
      Embed the query, run semantic + FTS retrieval, merge with RRF,
      return ranked evidence with page-level traceability.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.schemas.retrieval import SearchRequest, SearchResponse, EvidenceItem
from app.services.retrieval import hybrid_search

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Hybrid semantic + full-text search",
    description=(
        "Embeds the query with the same model used during document processing, "
        "runs cosine-distance vector search and PostgreSQL full-text search in "
        "parallel, then merges results using Reciprocal Rank Fusion (RRF). "
        "Each result carries document name, type, page number, chunk index, "
        "chunk text, RRF score, individual ranks, and raw cosine distance. "
        "**Currently unauthenticated.**"
    ),
)
async def search(
    body: SearchRequest,
    session: AsyncSession = Depends(get_session),
) -> SearchResponse:
    try:
        hits = await hybrid_search(
            query=body.query,
            session=session,
            top_k=body.top_k,
            doc_type_filter=body.doc_type.value if body.doc_type else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval failed: {exc}",
        )

    items = [
        EvidenceItem(
            chunk_id=h.chunk_id,
            document_id=h.document_id,
            document_name=h.document_name,
            document_type=h.document_type,
            page_number=h.page_number,
            chunk_index=h.chunk_index,
            chunk_text=h.chunk_text,
            rrf_score=h.rrf_score,
            semantic_rank=h.semantic_rank,
            fts_rank=h.fts_rank,
            cosine_distance=h.cosine_distance,
            start_offset=h.start_offset,
            end_offset=h.end_offset,
        )
        for h in hits
    ]

    return SearchResponse(query=body.query, total=len(items), results=items)
