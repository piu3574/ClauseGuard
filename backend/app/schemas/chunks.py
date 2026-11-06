"""
Pydantic schemas for chunk/embedding endpoints.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel


class ProcessDocumentResponse(BaseModel):
    document_id: UUID
    chunks_created: int
    message: str
