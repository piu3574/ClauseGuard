"""
Compliance evaluation endpoint.

⚠ SECURITY NOTE: Currently unauthenticated — add auth before production use.

Endpoints:
  POST /api/analyses
      Evaluate a policy requirement against a vendor contract.
      Returns verdict, explanation, confidence, and source citations.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.schemas.compliance import CitationOut, EvaluateRequest, EvaluateResponse
from app.services.compliance import evaluate_compliance

router = APIRouter(prefix="/analyses", tags=["compliance"])


@router.post(
    "",
    response_model=EvaluateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate policy requirement against a vendor contract",
    description=(
        "Retrieves relevant evidence from both documents using hybrid search, "
        "applies deterministic checks for numeric requirements, and uses an LLM "
        "for semantic interpretation when needed. "
        "Citations are validated against retrieved evidence — no invented sources. "
        "Returns NEEDS_REVIEW when evidence is missing or ambiguous. "
        "**Currently unauthenticated.**"
    ),
)
async def evaluate(
    body: EvaluateRequest,
    session: AsyncSession = Depends(get_session),
) -> EvaluateResponse:
    try:
        run, finding, result = await evaluate_compliance(
            policy_document_id=body.policy_document_id,
            contract_document_id=body.contract_document_id,
            requirement_text=body.requirement_text,
            session=session,
            top_k=body.top_k,
        )
        await session.commit()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Compliance evaluation failed: {exc}",
        )

    return EvaluateResponse(
        analysis_run_id=run.id,
        finding_id=finding.id,
        verdict=result.verdict,
        summary=result.summary,
        explanation=result.explanation,
        confidence=result.confidence,
        method=result.method,
        policy_citations=[
            CitationOut(
                document_id=c.document_id,
                chunk_id=c.chunk_id,
                page_number=c.page_number,
                quoted_text=c.quoted_text,
                document_type=c.document_type,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
                mapping_status=c.mapping_status,
            )
            for c in result.policy_citations
        ],
        contract_citations=[
            CitationOut(
                document_id=c.document_id,
                chunk_id=c.chunk_id,
                page_number=c.page_number,
                quoted_text=c.quoted_text,
                document_type=c.document_type,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
                mapping_status=c.mapping_status,
            )
            for c in result.contract_citations
        ],
    )
