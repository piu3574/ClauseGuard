"""
SQLAlchemy ORM models.

Column names match the schema defined by the ordered migrations in
backend/migrations — do not rename columns without a corresponding migration.
"""

from __future__ import annotations

import enum
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

# pgvector type — imported conditionally so unit tests that don't need the
# actual Postgres dialect can still import this module.
try:
    from pgvector.sqlalchemy import Vector  # type: ignore[import]
except ImportError:
    # Fallback: store as Text so the ORM model loads without pgvector installed.
    # Real inserts still pass a list; the column is TEXT in this fallback mode,
    # which means the app will fail at DB write time — but tests that mock the
    # session will work fine.
    from sqlalchemy import Text as Vector  # type: ignore[assignment]

from app.db.session import Base


# ---------------------------------------------------------------------------
# Enums — must match the PostgreSQL ENUM definitions in the migration
# ---------------------------------------------------------------------------

class DocumentType(str, enum.Enum):
    vendor_contract = "vendor_contract"
    policy = "policy"


class AnalysisStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class FindingSeverity(str, enum.Enum):
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"
    unassessed = "unassessed"
    info = "info"


class ReviewDecisionType(str, enum.Enum):
    accept = "accept"
    reject = "reject"
    escalate = "escalate"
    waive = "waive"


# ---------------------------------------------------------------------------
# documents
# ---------------------------------------------------------------------------

class Document(Base):
    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    doc_type: Mapped[DocumentType] = mapped_column(
        Enum(DocumentType, name="document_type"), nullable=False
    )
    storage_path: Mapped[str | None] = mapped_column(Text)
    file_hash: Mapped[str | None] = mapped_column(Text)
    page_count: Mapped[int | None] = mapped_column(Integer)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, server_default="{}"
    )

    # relationships
    pages: Mapped[list[DocumentPage]] = relationship(
        "DocumentPage", back_populates="document", cascade="all, delete-orphan"
    )
    chunks: Mapped[list["PolicyChunk"]] = relationship(
        "PolicyChunk", back_populates="document", cascade="all, delete-orphan"
    )


# ---------------------------------------------------------------------------
# document_pages
# ---------------------------------------------------------------------------

class DocumentPage(Base):
    __tablename__ = "document_pages"
    __table_args__ = (UniqueConstraint("document_id", "page_number"),)

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    # One entry per PyMuPDF word; bbox and offsets are null when exact alignment
    # to raw_text could not be established without guessing.
    word_map: Mapped[list[dict] | None] = mapped_column(JSONB)
    page_geometry: Mapped[dict | None] = mapped_column(JSONB)

    # relationships
    document: Mapped[Document] = relationship("Document", back_populates="pages")


# ---------------------------------------------------------------------------
# policy_requirements
# High-level requirement headings extracted from a policy document.
# Table exists in 001_initial_schema.sql — model added here so SQLAlchemy's
# metadata registry can resolve the FK from policy_chunks.policy_requirement_id.
# ---------------------------------------------------------------------------

class PolicyRequirement(Base):
    __tablename__ = "policy_requirements"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    section_ref: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    source_chunk_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("policy_chunks.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # relationships
    chunks: Mapped[list["PolicyChunk"]] = relationship(
        "PolicyChunk",
        back_populates="policy_requirement",
        foreign_keys="PolicyChunk.policy_requirement_id",
    )


# ---------------------------------------------------------------------------
# policy_chunks
# Used for both policy documents and vendor contracts — the name reflects the
# original schema intent, but the table stores chunks from any document type.
# ---------------------------------------------------------------------------

class PolicyChunk(Base):
    __tablename__ = "policy_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "page_number", "chunk_index"),
        CheckConstraint(
            "(start_offset IS NULL AND end_offset IS NULL) OR "
            "(start_offset IS NOT NULL AND end_offset IS NOT NULL AND "
            "start_offset >= 0 AND end_offset > start_offset)",
            name="ck_policy_chunks_source_offsets",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    # Nullable FK — populated when this chunk maps to a known policy requirement
    policy_requirement_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("policy_requirements.id", ondelete="SET NULL"),
        nullable=True,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Half-open offsets into DocumentPage.raw_text; nullable for legacy chunks.
    start_offset: Mapped[int | None] = mapped_column(Integer)
    end_offset: Mapped[int | None] = mapped_column(Integer)
    # Vector column — pgvector VECTOR(384); falls back to Text if pgvector not installed
    embedding: Mapped[list | None] = mapped_column(Vector(384), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # relationships
    document: Mapped[Document] = relationship("Document", back_populates="chunks")
    policy_requirement: Mapped["PolicyRequirement | None"] = relationship(
        "PolicyRequirement",
        back_populates="chunks",
        foreign_keys=[policy_requirement_id],
    )


# ---------------------------------------------------------------------------
# contract_clauses
# Individual clauses parsed from a vendor contract.
# ---------------------------------------------------------------------------

class ContractClause(Base):
    __tablename__ = "contract_clauses"
    __table_args__ = (UniqueConstraint("document_id", "clause_index"),)

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    clause_index: Mapped[int] = mapped_column(Integer, nullable=False)
    clause_text: Mapped[str] = mapped_column(Text, nullable=False)
    section_ref: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# ---------------------------------------------------------------------------
# analysis_runs
# One run = one contract evaluated against one policy document.
# ---------------------------------------------------------------------------

class AnalysisBatch(Base):
    __tablename__ = "analysis_batches"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True,
        default=uuid4, server_default=func.gen_random_uuid()
    )
    policy_document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="running")
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    runs: Mapped[list["AnalysisRun"]] = relationship(
        "AnalysisRun", back_populates="batch"
    )


# ---------------------------------------------------------------------------
# analysis_runs
# One run = one contract evaluated against one policy document.
# ---------------------------------------------------------------------------

class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True,
        default=uuid4, server_default=func.gen_random_uuid()
    )
    contract_document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    batch_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("analysis_batches.id", ondelete="CASCADE"),
        nullable=True,
    )
    policy_document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[AnalysisStatus] = mapped_column(
        Enum(AnalysisStatus, name="analysis_status"),
        nullable=False,
        server_default="pending",
    )
    llm_model: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # relationships
    findings: Mapped[list["Finding"]] = relationship(
        "Finding", back_populates="analysis_run", cascade="all, delete-orphan"
    )
    batch: Mapped[AnalysisBatch | None] = relationship(
        "AnalysisBatch", back_populates="runs"
    )


# ---------------------------------------------------------------------------
# findings
# A single compliance gap identified during an analysis run.
# summary   = short verdict headline (e.g. "NON_COMPLIANT: 72h > 24h limit")
# explanation = rationale text (LLM-generated or deterministic)
# ---------------------------------------------------------------------------

class Finding(Base):
    __tablename__ = "findings"
    __table_args__ = (
        CheckConstraint(
            "compliance_status IN ('COMPLIANT', 'PARTIAL', 'NEEDS_REVIEW', 'NON_COMPLIANT')",
            name="ck_findings_compliance_status",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True,
        default=uuid4, server_default=func.gen_random_uuid()
    )
    analysis_run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    policy_requirement_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("policy_requirements.id", ondelete="SET NULL"),
        nullable=True,
    )
    contract_clause_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("contract_clauses.id", ondelete="SET NULL"),
        nullable=True,
    )
    severity: Mapped[FindingSeverity] = mapped_column(
        Enum(FindingSeverity, name="finding_severity"),
        nullable=False,
        server_default="medium",
    )
    requirement_text: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    compliance_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="NEEDS_REVIEW"
    )
    risk_category: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="Other contractual obligation"
    )
    risk_explanation: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    contract_commitment: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    matching_elements: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    gap_summary: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    confidence: Mapped[float | None] = mapped_column(Float)
    evaluation_method: Mapped[str] = mapped_column(Text, nullable=False, server_default="legacy")
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # relationships
    analysis_run: Mapped[AnalysisRun] = relationship(
        "AnalysisRun", back_populates="findings"
    )
    evidence_links: Mapped[list["EvidenceLink"]] = relationship(
        "EvidenceLink", back_populates="finding", cascade="all, delete-orphan"
    )


# ---------------------------------------------------------------------------
# evidence_links
# Maps each finding to one or more source passages.
# ---------------------------------------------------------------------------

class EvidenceLink(Base):
    __tablename__ = "evidence_links"
    __table_args__ = (
        CheckConstraint(
            "(start_offset IS NULL AND end_offset IS NULL) OR "
            "(start_offset IS NOT NULL AND end_offset IS NOT NULL AND "
            "start_offset >= 0 AND end_offset > start_offset)",
            name="ck_evidence_links_source_offsets",
        ),
        CheckConstraint(
            "mapping_status IN ('VALIDATED', 'UNAVAILABLE', 'INVALID')",
            name="ck_evidence_links_mapping_status",
        ),
        CheckConstraint(
            "(mapping_status = 'VALIDATED' AND start_offset IS NOT NULL AND end_offset IS NOT NULL) OR "
            "(mapping_status IN ('UNAVAILABLE', 'INVALID') AND start_offset IS NULL AND end_offset IS NULL)",
            name="ck_evidence_links_mapping_offsets",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True,
        default=uuid4, server_default=func.gen_random_uuid()
    )
    finding_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("findings.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("policy_chunks.id", ondelete="SET NULL"),
        nullable=True,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    passage_text: Mapped[str] = mapped_column(Text, nullable=False)
    start_offset: Mapped[int | None] = mapped_column(Integer)
    end_offset: Mapped[int | None] = mapped_column(Integer)
    mapping_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="UNAVAILABLE"
    )
    similarity_score: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # relationships
    finding: Mapped[Finding] = relationship(
        "Finding", back_populates="evidence_links"
    )
