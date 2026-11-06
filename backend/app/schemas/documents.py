"""
Pydantic response schemas for document-related endpoints.
These are separate from the ORM models so the API shape is decoupled from
the database representation.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.db.models import DocumentType


class DocumentPageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    page_number: int
    raw_text: str


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    doc_type: DocumentType
    file_hash: str | None
    page_count: int | None
    uploaded_at: datetime


class DocumentWithPagesResponse(DocumentResponse):
    pages: list[DocumentPageResponse] = []
