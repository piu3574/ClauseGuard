"""Policy-wide multi-contract analysis endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback
from time import perf_counter
from uuid import UUID, uuid4
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings, parse_uuid_allowlist
from app.db.models import AnalysisBatch, Document, DocumentType, PolicyChunk
from app.db.session import get_engine, get_session
from app.schemas.compliance import (
    PolicyAnalysisDetailOut,
    PolicyAnalysisRequest,
    PolicyAnalysisSummary,
)
from app.services.policy_analysis import (
    PolicyAnalysisError,
    create_policy_analysis,
    get_policy_analysis_detail,
    list_policy_analyses,
)
from sqlalchemy.ext.asyncio import async_sessionmaker

router = APIRouter(prefix="/policy-analyses", tags=["policy analyses"])
logger = logging.getLogger(__name__)
ANALYSIS_TIMEOUT_SECONDS = 240
_async_session_factory = None


def _get_async_session_factory():
    """Create the background-job session factory only when a job is run.

    Keeping engine creation out of module import lets liveness and public,
    read-only routes start without database configuration. Database-backed
    operations still call ``get_engine()`` and surface configuration errors.
    """
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _async_session_factory


async def _run_policy_analysis_job(
    analysis_id: UUID,
    policy_document_id: UUID,
    contract_document_ids: list[UUID],
    top_k: int,
) -> None:
    """Run a queued analysis outside the HTTP request with its own session."""
    job_started = perf_counter()
    try:
        async with _get_async_session_factory() as session:
            analysis_id = await asyncio.wait_for(
                create_policy_analysis(
                    policy_document_id=policy_document_id,
                    contract_document_ids=contract_document_ids,
                    top_k=top_k,
                    session=session,
                    batch_id=analysis_id,
                ),
                timeout=ANALYSIS_TIMEOUT_SECONDS,
            )
            commit_started = perf_counter()
            await session.commit()
            logger.info(
                "Queued policy analysis job completed analysis_id=%s commit_seconds=%.2f "
                "total_elapsed_seconds=%.2f",
                analysis_id, perf_counter() - commit_started,
                perf_counter() - job_started,
            )
    except Exception as exc:
        try:
            async with _async_session_factory() as status_session:
                batch = await status_session.get(AnalysisBatch, analysis_id)
                if batch is not None and batch.status == "running":
                    batch.status = "failed"
                    batch.error_message = f"Analysis failed ({type(exc).__name__})."
                    batch.completed_at = datetime.now(timezone.utc)
                    await status_session.commit()
        except Exception as status_exc:
            logger.error(
                "Queued policy analysis failure status could not be persisted "
                "analysis_id=%s error_type=%s status_error_type=%s",
                analysis_id,
                type(exc).__name__,
                type(status_exc).__name__,
            )
        else:
            logger.error(
                "Queued policy analysis failed analysis_id=%s error_type=%s",
                analysis_id,
                type(exc).__name__,
            )


@router.post(
    "/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a policy analysis and return its persisted batch ID",
)
async def queue_analysis(
    body: PolicyAnalysisRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    contract_ids = list(dict.fromkeys(body.contract_document_ids))
    if not contract_ids:
        raise HTTPException(status_code=422, detail="Select at least one vendor contract.")
    documents = (await session.execute(
        select(Document).where(Document.id.in_([body.policy_document_id, *contract_ids]))
    )).scalars().all()
    document_map = {document.id: document for document in documents}
    policy = document_map.get(body.policy_document_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Policy document was not found.")
    if policy.doc_type != DocumentType.policy:
        raise HTTPException(status_code=422, detail="Selected policy document is not a policy.")
    if any(document_id not in document_map for document_id in contract_ids):
        raise HTTPException(status_code=404, detail="One or more selected vendor contracts were not found.")
    if any(document_map[item].doc_type != DocumentType.vendor_contract for item in contract_ids):
        raise HTTPException(status_code=422, detail="Every selected vendor document must be a vendor contract.")
    chunk_exists = (await session.execute(
        select(PolicyChunk.id).where(PolicyChunk.document_id == body.policy_document_id).limit(1)
    )).scalar_one_or_none()
    if chunk_exists is None:
        raise HTTPException(
            status_code=409,
            detail="The selected policy has no processed chunks. Prepare the policy document before analyzing it.",
        )

    analysis_id = uuid4()
    session.add(AnalysisBatch(
        id=analysis_id,
        policy_document_id=body.policy_document_id,
        status="running",
        created_at=datetime.now(timezone.utc),
    ))
    await session.commit()
    background_tasks.add_task(
        _run_policy_analysis_job,
        analysis_id,
        body.policy_document_id,
        contract_ids,
        body.top_k,
    )
    logger.info(
        "Policy analysis queued analysis_id=%s contract_count=%s",
        analysis_id,
        len(contract_ids),
    )
    return {"analysis_id": analysis_id, "status": "running"}


def _sanitized_exception_trace(exc: Exception) -> str:
    """Serialize traceback structure only; omit source lines and exception text."""
    chain: list[dict[str, object]] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    relation = "original"

    while current is not None and id(current) not in seen and len(chain) < 10:
        seen.add(id(current))
        frames = traceback.extract_tb(current.__traceback__, limit=50)
        chain.append({
            "relation": relation,
            "exception_type": type(current).__name__,
            "frames": [
                {
                    "filename": os.path.basename(frame.filename.replace("\\", "/")),
                    "function": frame.name,
                    "line": frame.lineno,
                }
                for frame in frames
            ],
        })

        if current.__cause__ is not None:
            current = current.__cause__
            relation = "cause"
        elif current.__context__ is not None and not current.__suppress_context__:
            current = current.__context__
            relation = "context"
        else:
            current = None

    return json.dumps(chain, separators=(",", ":"), ensure_ascii=True)


@router.post(
    "",
    response_model=PolicyAnalysisDetailOut,
    status_code=status.HTTP_201_CREATED,
    summary="Analyze a policy against multiple vendor contracts",
    description=(
        "Extracts source-anchored obligations from a processed policy, assesses "
        "each selected contract independently, and persists requirement-level "
        "findings with validated evidence. Currently unauthenticated."
    ),
)
async def create_analysis(
    body: PolicyAnalysisRequest,
    session: AsyncSession = Depends(get_session),
) -> PolicyAnalysisDetailOut:
    started = perf_counter()
    outcome = "failed"
    logger.info(
        "Policy analysis request received contract_count=%s top_k=%s",
        len(body.contract_document_ids),
        body.top_k,
    )
    try:
        analysis_id = await asyncio.wait_for(
            create_policy_analysis(
                policy_document_id=body.policy_document_id,
                contract_document_ids=body.contract_document_ids,
                top_k=body.top_k,
                session=session,
            ),
            timeout=ANALYSIS_TIMEOUT_SECONDS,
        )
        logger.info("Policy analysis processing completed elapsed_seconds=%.2f", perf_counter() - started)
        await session.commit()
        logger.info("Policy analysis persisted elapsed_seconds=%.2f", perf_counter() - started)
        detail = await get_policy_analysis_detail(session, analysis_id)
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The analysis was saved but could not be loaded.",
            )
        outcome = "completed"
        return PolicyAnalysisDetailOut.model_validate(detail)
    except PolicyAnalysisError as exc:
        await session.rollback()
        logger.warning(
            "Policy analysis rejected elapsed_seconds=%.2f status=%s reason=%s",
            perf_counter() - started,
            exc.status_code,
            str(exc),
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except asyncio.TimeoutError as exc:
        await session.rollback()
        logger.warning("Policy analysis timed out elapsed_seconds=%.2f", perf_counter() - started)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Policy analysis exceeded the 4-minute processing limit. No analysis was saved; reduce the selected source size or retry later.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        try:
            await session.rollback()
        except Exception as rollback_exc:
            logger.error(
                "Policy analysis rollback failed elapsed_seconds=%.2f "
                "error_type=%s rollback_error_type=%s exception_trace=%s rollback_trace=%s",
                perf_counter() - started,
                type(exc).__name__,
                type(rollback_exc).__name__,
                _sanitized_exception_trace(exc),
                _sanitized_exception_trace(rollback_exc),
            )
            raise
        logger.error(
            "Policy analysis failed elapsed_seconds=%.2f error_type=%s exception_trace=%s",
            perf_counter() - started,
            type(exc).__name__,
            _sanitized_exception_trace(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Policy analysis could not be completed. Check server logs for diagnostics.",
        ) from exc
    finally:
        logger.info(
            "Policy analysis total duration outcome=%s elapsed_seconds=%.2f",
            outcome, perf_counter() - started,
        )


@router.get(
    "",
    response_model=list[PolicyAnalysisSummary],
    summary="List persisted policy analyses",
)
async def list_analyses(
    limit: int = Query(default=50, ge=1, le=100),
    session: AsyncSession = Depends(get_session),
) -> list[PolicyAnalysisSummary]:
    items = await list_policy_analyses(session, limit=limit)
    settings = get_settings()
    if settings.public_demo_read_only:
        allowed_analyses = parse_uuid_allowlist(
            settings.public_demo_analysis_ids, "PUBLIC_DEMO_ANALYSIS_IDS"
        )
        allowed_documents = parse_uuid_allowlist(
            settings.public_demo_pdf_document_ids, "PUBLIC_DEMO_PDF_DOCUMENT_IDS"
        )
        items = [
            item for item in items
            if item["analysis_id"] in allowed_analyses
            and item["policy_document_id"] in allowed_documents
        ]
    return [PolicyAnalysisSummary.model_validate(item) for item in items]


def _analysis_sources_are_public(detail: dict[str, Any], allowed_documents: frozenset[UUID]) -> bool:
    """Only expose saved analyses whose every source is an approved demo PDF."""
    if detail.get("policy_document_id") not in allowed_documents:
        return False
    for vendor in detail.get("vendors", []):
        if vendor.get("contract_document_id") not in allowed_documents:
            return False
        for finding in vendor.get("findings", []):
            for key in ("policy_citations", "contract_citations"):
                for citation in finding.get(key, []):
                    if citation.get("document_id") not in allowed_documents:
                        return False
    return True


@router.get(
    "/{analysis_id}",
    response_model=PolicyAnalysisDetailOut,
    summary="Get a persisted policy analysis",
)
async def get_analysis(
    analysis_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> PolicyAnalysisDetailOut:
    settings = get_settings()
    if settings.public_demo_read_only:
        allowed_analyses = parse_uuid_allowlist(
            settings.public_demo_analysis_ids, "PUBLIC_DEMO_ANALYSIS_IDS"
        )
        if analysis_id not in allowed_analyses:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Policy analysis not found.")

    detail = await get_policy_analysis_detail(session, analysis_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Policy analysis not found.")
    if settings.public_demo_read_only:
        allowed_documents = parse_uuid_allowlist(
            settings.public_demo_pdf_document_ids, "PUBLIC_DEMO_PDF_DOCUMENT_IDS"
        )
        if not _analysis_sources_are_public(detail, allowed_documents):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Policy analysis not found.")
    return PolicyAnalysisDetailOut.model_validate(detail)
