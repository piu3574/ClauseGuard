"""
Pydantic request/response schemas for the retrieval endpoint.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.db.models import DocumentType


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural-language search query.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return (1–50).")
    doc_type: DocumentType | None = Field(
        default=None,
        description=(
            "Optional filter: 'policy' or 'vendor_contract'. "
            "When set, only chunks from documents of that type are returned."
        ),
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class EvidenceItem(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_name: str
    document_type: DocumentType
    page_number: int
    chunk_index: int
    chunk_text: str
    rrf_score: float
    semantic_rank: int | None = None
    fts_rank: int | None = None
    cosine_distance: float | None = None
    start_offset: int | None = None
    end_offset: int | None = None


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[EvidenceItem]
