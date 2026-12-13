"""
Pydantic request/response schemas for compliance evaluation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class EvaluateRequest(BaseModel):
    policy_document_id: UUID = Field(..., description="UUID of the uploaded policy document.")
    contract_document_id: UUID = Field(..., description="UUID of the uploaded vendor contract.")
    requirement_text: str = Field(
        ...,
        min_length=10,
        max_length=4000,
        description="The policy clause or requirement to evaluate.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Evidence chunks to retrieve per search path.",
    )


class CitationOut(BaseModel):
    document_id: UUID
    chunk_id: UUID
    page_number: int
    quoted_text: str
    document_type: str
    start_offset: int | None = None
    end_offset: int | None = None
    mapping_status: Literal["VALIDATED", "UNAVAILABLE", "INVALID"] = "UNAVAILABLE"


class EvaluateResponse(BaseModel):
    analysis_run_id: UUID
    finding_id: UUID
    verdict: str                           # COMPLIANT | NON_COMPLIANT | NEEDS_REVIEW
    summary: str
    explanation: str
    confidence: float
    method: str                            # "deterministic" | "llm" | "no_evidence"
    policy_citations: list[CitationOut]
    contract_citations: list[CitationOut]


class PolicyAnalysisRequest(BaseModel):
    policy_document_id: UUID
    contract_document_ids: list[UUID] = Field(..., min_length=1, max_length=20)
    top_k: int = Field(default=5, ge=1, le=20)


ComplianceStatus = Literal["COMPLIANT", "PARTIAL", "NEEDS_REVIEW", "NON_COMPLIANT"]
RiskSeverityValue = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNASSESSED"]


class AnalysisCitationOut(BaseModel):
    document_id: UUID
    chunk_id: UUID | None
    page_number: int
    quoted_text: str
    document_type: str
    document_name: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    mapping_status: Literal["VALIDATED", "UNAVAILABLE", "INVALID"] = "UNAVAILABLE"


class RequirementFindingOut(BaseModel):
    finding_id: UUID
    policy_requirement_id: UUID
    requirement_text: str
    compliance_status: ComplianceStatus
    risk_category: str
    severity: RiskSeverityValue
    risk_explanation: str
    contract_commitment: str
    matching_elements: str
    gap_summary: str
    explanation: str
    recommended_action: str
    confidence: float | None
    method: str
    policy_citations: list[AnalysisCitationOut]
    contract_citations: list[AnalysisCitationOut]


class VendorAnalysisOut(BaseModel):
    analysis_run_id: UUID
    contract_document_id: UUID
    contract_name: str
    status: Literal["completed", "failed"]
    error_message: str | None = None
    findings: list[RequirementFindingOut] = Field(default_factory=list)


class PolicyAnalysisCounts(BaseModel):
    compliant: int = 0
    partial: int = 0
    needs_review: int = 0
    non_compliant: int = 0
    critical: int = 0
    high: int = 0
    medium: int = 0
    low: int = 0
    unassessed: int = 0


class PolicyAnalysisSummary(BaseModel):
    analysis_id: UUID
    policy_document_id: UUID
    policy_name: str
    created_at: datetime
    status: Literal["running", "completed", "partial", "failed"]
    error_message: str | None = None
    vendor_count: int
    finding_count: int
    counts: PolicyAnalysisCounts


class PolicyAnalysisDetailOut(PolicyAnalysisSummary):
    vendors: list[VendorAnalysisOut]
