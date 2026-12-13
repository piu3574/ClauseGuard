"""
Compliance evaluation service.

Evaluation strategy (in order):
  1. Retrieve policy evidence and contract evidence using hybrid_search.
  2. Run a deterministic check for clear numeric requirements
     (e.g. "24 hours" vs "72 hours").  No LLM call needed when a regex
     match unambiguously resolves the comparison.
  3. Fall back to a structured LLM call only when deterministic parsing
     cannot reach a conclusion.
  4. Validate every citation against the retrieved evidence set.
     A claim that references a chunk not in the retrieved evidence is
     replaced with NEEDS_REVIEW.
  5. Persist the result to analysis_runs, findings, and evidence_links
     using the existing schema.

Verdicts:
  COMPLIANT     — contract provision satisfies the policy requirement.
  NON_COMPLIANT — contract provision contradicts or falls short of policy.
  NEEDS_REVIEW  — evidence is missing, ambiguous, or LLM call failed.
                  We never invent compliance.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import AnalysisRun, AnalysisStatus, EvidenceLink, Finding, FindingSeverity
from app.services.evidence_provenance import validate_evidence_mappings
from app.services.llm_provider import LLMError, LLMProvider, get_llm_provider
from app.services.retrieval import RetrievalResult, hybrid_search

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class Verdict(str):
    COMPLIANT = "COMPLIANT"
    NON_COMPLIANT = "NON_COMPLIANT"
    NEEDS_REVIEW = "NEEDS_REVIEW"


@dataclass
class Citation:
    document_id: UUID
    chunk_id: UUID
    page_number: int
    quoted_text: str
    document_type: str   # "policy" | "vendor_contract"
    start_offset: int | None = None
    end_offset: int | None = None
    mapping_status: str = "UNAVAILABLE"


@dataclass
class ComplianceResult:
    verdict: str                         # Verdict constant
    summary: str                         # short headline
    explanation: str                     # full rationale
    confidence: float                    # 0.0–1.0
    policy_citations: list[Citation]
    contract_citations: list[Citation]
    method: str                          # "deterministic" | "llm" | "no_evidence"


# ---------------------------------------------------------------------------
# Numeric-hours extraction helpers (deterministic path)
# ---------------------------------------------------------------------------

# Digit form: "72 hours", "24 hrs", "48-hour", "12 hr"
_DIGIT_HOUR_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*[-]?\s*(?:hour|hr)s?',
    re.IGNORECASE,
)

# Word forms: pattern → hours value.
# Matched independently — the word does not need to be immediately before
# "hours" in the text (handles "seventy-two (72) hours").
# A guard requires "hour" to appear somewhere nearby in the text.
_WORD_HOUR_MAP: list[tuple[re.Pattern, float]] = [
    (re.compile(r'\bseventy[\s-]two\b', re.IGNORECASE), 72.0),
    (re.compile(r'\bforty[\s-]eight\b', re.IGNORECASE), 48.0),
    (re.compile(r'\btwenty[\s-]four\b', re.IGNORECASE), 24.0),
    (re.compile(r'\bthirty[\s-]six\b', re.IGNORECASE), 36.0),
    (re.compile(r'\bninety[\s-]six\b', re.IGNORECASE), 96.0),
    (re.compile(r'\bone\s+hundred\s+(?:and\s+)?twenty\b', re.IGNORECASE), 120.0),
    (re.compile(r'\bforty\b', re.IGNORECASE), 40.0),
    (re.compile(r'\btwelve\b', re.IGNORECASE), 12.0),
]

_HAS_HOUR_RE = re.compile(r'\bhours?\b', re.IGNORECASE)


def _extract_hours(text: str) -> list[float]:
    """
    Return all hour-durations found in text, as floats (deduplicated, ordered
    by first appearance).

    Handles:
      - Digit forms: "72 hours", "24-hour", "48 hrs"
      - Word forms:  "seventy-two (72) hours", "twenty-four hours"

    Word forms require the word "hour" to appear somewhere in the text to
    avoid false positives (e.g. "seventy-two employees").
    """
    seen: set[float] = set()
    results: list[float] = []

    def _add(v: float) -> None:
        if v not in seen:
            seen.add(v)
            results.append(v)

    # Digit form matches
    for m in _DIGIT_HOUR_RE.finditer(text):
        _add(float(m.group(1)))

    # Word form matches — only when "hour" appears in the text
    if _HAS_HOUR_RE.search(text):
        for pattern, value in _WORD_HOUR_MAP:
            if pattern.search(text):
                _add(value)

    return results


def _deterministic_check(
    requirement_text: str,
    contract_chunks: list[RetrievalResult],
) -> ComplianceResult | None:
    """
    Return a ComplianceResult if the numeric comparison is unambiguous,
    or None to signal that the LLM path should be used.
    """
    policy_hours = _extract_hours(requirement_text)
    if not policy_hours:
        return None   # no numeric threshold → can't do deterministic check

    policy_limit = min(policy_hours)  # tightest policy constraint

    contract_hours_found: list[float] = []
    for chunk in contract_chunks:
        contract_hours_found.extend(_extract_hours(chunk.chunk_text))

    if not contract_hours_found:
        return None   # found numbers in policy but not in contract → LLM path

    contract_limit = max(contract_hours_found)  # most permissive contract value

    contract_citations = [
        Citation(
            document_id=c.document_id,
            chunk_id=c.chunk_id,
            page_number=c.page_number,
            quoted_text=c.chunk_text[:500],
            document_type=c.document_type,
            start_offset=c.start_offset,
            end_offset=(c.start_offset + min(500, len(c.chunk_text)) if c.start_offset is not None else None),
        )
        for c in contract_chunks[:3]
        if _extract_hours(c.chunk_text)
    ]

    if contract_limit <= policy_limit:
        return ComplianceResult(
            verdict=Verdict.COMPLIANT,
            summary=f"Contract requires notification within {contract_limit:.0f}h, within the {policy_limit:.0f}h policy limit.",
            explanation=(
                f"Policy requires notification within {policy_limit:.0f} hours. "
                f"The contract stipulates {contract_limit:.0f} hours, which satisfies the requirement."
            ),
            confidence=0.95,
            policy_citations=[],
            contract_citations=contract_citations,
            method="deterministic",
        )
    else:
        return ComplianceResult(
            verdict=Verdict.NON_COMPLIANT,
            summary=f"Contract allows {contract_limit:.0f}h; policy requires ≤{policy_limit:.0f}h.",
            explanation=(
                f"Policy requires notification within {policy_limit:.0f} hours. "
                f"The contract permits up to {contract_limit:.0f} hours — "
                f"a gap of {contract_limit - policy_limit:.0f} hours."
            ),
            confidence=0.95,
            policy_citations=[],
            contract_citations=contract_citations,
            method="deterministic",
        )


# ---------------------------------------------------------------------------
# LLM path
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a contract compliance analyst.
You will be given:
  - A policy requirement.
  - Relevant contract excerpts with chunk IDs.

Respond ONLY with valid JSON matching this exact schema:
{
  "verdict": "COMPLIANT" | "NON_COMPLIANT" | "NEEDS_REVIEW",
  "summary": "<one sentence, ≤120 chars>",
  "explanation": "<2-4 sentences with reasoning>",
  "confidence": <float 0.0–1.0>,
  "cited_chunk_ids": ["<uuid>", ...]
}

Rules:
- verdict NEEDS_REVIEW when evidence is insufficient or ambiguous.
- cited_chunk_ids must only reference chunk IDs from the provided excerpts.
- Never fabricate facts or invent chunk IDs.
- confidence reflects how clearly the evidence supports your verdict.
- Write the summary and explanation in simple, natural professional English for a business reviewer.
- Prefer short sentences and everyday words; avoid legal jargon, formal phrasing, and repetition.
- State what the contract says and what is missing, while preserving parties, triggers, deadlines, conditions, and exceptions.
- Use only supplied excerpts. Do not add or infer contract terms.
"""


def _build_user_message(
    requirement: str,
    contract_evidence: list[RetrievalResult],
) -> str:
    excerpts = "\n\n".join(
        f"[chunk_id: {c.chunk_id}] (page {c.page_number})\n{c.chunk_text}"
        for c in contract_evidence
    )
    return (
        f"POLICY REQUIREMENT:\n{requirement}\n\n"
        f"CONTRACT EXCERPTS:\n{excerpts}"
    )


async def _llm_evaluate(
    requirement: str,
    contract_evidence: list[RetrievalResult],
    provider: LLMProvider,
) -> ComplianceResult:
    """
    Call the LLM and parse its JSON response.
    Returns NEEDS_REVIEW on any parse or validation error.
    """
    if not contract_evidence:
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="No contract evidence found for this requirement.",
            explanation="Hybrid search returned no relevant contract chunks.",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="no_evidence",
        )

    user_msg = _build_user_message(requirement, contract_evidence)

    try:
        raw = await provider.chat(_SYSTEM_PROMPT, user_msg)
    except LLMError as exc:
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="LLM evaluation failed — manual review required.",
            explanation=str(exc),
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="llm",
        )

    if not isinstance(raw, str):
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="LLM returned an invalid response — manual review required.",
            explanation="LLM response content was missing or was not text.",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="llm",
        )

    # Strip markdown code fences if present
    raw = raw.strip()
    if not raw:
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="LLM returned an empty response — manual review required.",
            explanation="The LLM returned no content to evaluate.",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="llm",
        )

    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="LLM returned non-JSON — manual review required.",
            explanation=f"Raw response: {raw[:300]}",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="llm",
        )

    if not isinstance(data, dict):
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="LLM returned malformed JSON — manual review required.",
            explanation="The LLM response must be a JSON object matching the evaluation schema.",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="llm",
        )

    if not all(isinstance(data.get(field), str) and data[field].strip()
               for field in ("verdict", "summary", "explanation")):
        return ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="LLM returned an incomplete response — manual review required.",
            explanation="The LLM response is missing a non-empty verdict, summary, or explanation.",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="llm",
        )

    # Validate verdict
    verdict = str(data.get("verdict", "NEEDS_REVIEW"))
    if verdict not in (Verdict.COMPLIANT, Verdict.NON_COMPLIANT, Verdict.NEEDS_REVIEW):
        verdict = Verdict.NEEDS_REVIEW

    # Validate cited chunk IDs against retrieved evidence
    valid_ids = {str(c.chunk_id) for c in contract_evidence}
    raw_cited = data.get("cited_chunk_ids", [])
    if not isinstance(raw_cited, list):
        raw_cited = []
    cited_ids = [cid for cid in raw_cited if isinstance(cid, str) and cid in valid_ids]

    # Build citations only from validated IDs
    chunk_map = {str(c.chunk_id): c for c in contract_evidence}
    contract_citations = [
        Citation(
            document_id=chunk_map[cid].document_id,
            chunk_id=chunk_map[cid].chunk_id,
            page_number=chunk_map[cid].page_number,
            quoted_text=chunk_map[cid].chunk_text[:500],
            document_type=chunk_map[cid].document_type,
            start_offset=chunk_map[cid].start_offset,
            end_offset=(chunk_map[cid].start_offset + min(500, len(chunk_map[cid].chunk_text))
                        if chunk_map[cid].start_offset is not None else None),
        )
        for cid in cited_ids
    ]

    # If LLM claimed COMPLIANT/NON_COMPLIANT but cited no valid chunks,
    # downgrade to NEEDS_REVIEW — we cannot assert compliance without evidence.
    if verdict != Verdict.NEEDS_REVIEW and not contract_citations:
        verdict = Verdict.NEEDS_REVIEW
        explanation = (
            "LLM returned a verdict but cited no valid evidence chunks. "
            "Downgraded to NEEDS_REVIEW."
        )
    else:
        explanation = str(data.get("explanation", ""))

    try:
        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.5

    return ComplianceResult(
        verdict=verdict,
        summary=str(data.get("summary", ""))[:200],
        explanation=explanation,
        confidence=confidence,
        policy_citations=[],
        contract_citations=contract_citations,
        method="llm",
    )


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

_SEVERITY_MAP: dict[str, FindingSeverity] = {
    Verdict.NON_COMPLIANT: FindingSeverity.high,
    Verdict.NEEDS_REVIEW: FindingSeverity.medium,
    Verdict.COMPLIANT: FindingSeverity.info,
}


async def _persist_finding(
    session: AsyncSession,
    run_id: UUID,
    result: ComplianceResult,
    policy_evidence: list[RetrievalResult],
) -> Finding:
    """
    Write a Finding and its EvidenceLinks.
    The caller must commit the session.
    """
    finding = Finding(
        id=uuid4(),                        # generate Python-side so tests work without DB
        analysis_run_id=run_id,
        severity=_SEVERITY_MAP.get(result.verdict, FindingSeverity.medium),
        summary=f"{result.verdict}: {result.summary}",
        explanation=result.explanation,
    )
    session.add(finding)
    await session.flush()  # write to DB (no-op in tests)

    evidence_records: list[dict] = []
    # Policy evidence links
    for ev in policy_evidence[:5]:
        passage = ev.chunk_text[:1000]
        evidence_records.append({
            "finding_id": finding.id,
            "document_id": ev.document_id,
            "chunk_id": ev.chunk_id,
            "page_number": ev.page_number,
            "passage_text": passage,
            "start_offset": ev.start_offset,
            "end_offset": (ev.start_offset + len(passage) if ev.start_offset is not None else None),
            "similarity_score": 1.0 - (ev.cosine_distance or 1.0),
        })

    # Contract evidence links (only validated citations)
    for cit in result.contract_citations:
        evidence_records.append({
            "finding_id": finding.id,
            "document_id": cit.document_id,
            "chunk_id": cit.chunk_id,
            "page_number": cit.page_number,
            "passage_text": cit.quoted_text[:1000],
            "start_offset": cit.start_offset,
            "end_offset": cit.end_offset,
        })

    validated = await validate_evidence_mappings(session, evidence_records)
    session.add_all([EvidenceLink(**item) for item in validated])
    for citation in result.policy_citations + result.contract_citations:
        mapped = next((item for item in validated if (
            item["document_id"] == citation.document_id
            and item.get("chunk_id") == citation.chunk_id
            and item["page_number"] == citation.page_number
            and item["passage_text"].startswith(citation.quoted_text)
        )), None)
        if mapped:
            citation.start_offset = mapped["start_offset"]
            citation.end_offset = (
                citation.start_offset + len(citation.quoted_text)
                if mapped["mapping_status"] == "VALIDATED" and citation.start_offset is not None
                else None
            )
            citation.mapping_status = mapped["mapping_status"]

    await session.flush()
    return finding


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def evaluate_compliance(
    *,
    policy_document_id: UUID,
    contract_document_id: UUID,
    requirement_text: str,
    session: AsyncSession,
    llm_provider: LLMProvider | None = None,
    top_k: int = 5,
) -> tuple[AnalysisRun, Finding, ComplianceResult]:
    """
    Evaluate a single policy requirement against a vendor contract.

    Steps:
      1. Create an analysis_run record (status=running).
      2. Retrieve policy evidence and contract evidence via hybrid_search.
      3. Deterministic check → LLM fallback → no-evidence fallback.
      4. Persist findings and evidence_links.
      5. Mark analysis_run completed (or failed).
      6. Return (run, finding, result) — caller commits the session.

    Args:
        policy_document_id:    UUID of the policy document.
        contract_document_id:  UUID of the vendor contract document.
        requirement_text:      The policy clause text to evaluate.
        session:               Async SQLAlchemy session.
        llm_provider:          Override for testing; defaults to get_llm_provider().
        top_k:                 Number of evidence chunks to retrieve per search.

    Returns:
        Tuple of (AnalysisRun, Finding, ComplianceResult).
    """
    settings = get_settings()
    provider = llm_provider or get_llm_provider()

    # --- Create analysis run ------------------------------------------------
    run = AnalysisRun(
        id=uuid4(),                        # generate Python-side so tests work without DB
        contract_document_id=contract_document_id,
        policy_document_id=policy_document_id,
        status=AnalysisStatus.running,
        llm_model=getattr(provider, "model_name", settings.llm_model),
        started_at=datetime.now(timezone.utc),
    )
    session.add(run)
    await session.flush()  # write to DB (no-op in tests with mock session)

    try:
        # --- Retrieve evidence ----------------------------------------------
        policy_evidence = await hybrid_search(
            query=requirement_text,
            session=session,
            top_k=top_k,
            doc_type_filter="policy",
            document_id_filter=policy_document_id,
        )
        contract_evidence = await hybrid_search(
            query=requirement_text,
            session=session,
            top_k=top_k,
            doc_type_filter="vendor_contract",
            document_id_filter=contract_document_id,
        )

        # Filter to only evidence from the specified documents
        policy_evidence = [
            e for e in policy_evidence
            if e.document_id == policy_document_id
        ]
        contract_evidence = [
            e for e in contract_evidence
            if e.document_id == contract_document_id
        ]
        logger.info(
            "Compliance retrieval filtered evidence policy_chunks=%d contract_chunks=%d",
            len(policy_evidence),
            len(contract_evidence),
        )

        # --- Evaluate -------------------------------------------------------
        result = _deterministic_check(requirement_text, contract_evidence)
        if result is None:
            result = await _llm_evaluate(requirement_text, contract_evidence, provider)

        # --- Attach policy citations to result ------------------------------
        # Both _deterministic_check and _llm_evaluate return policy_citations=[]
        # because they have no access to the retrieved policy evidence.
        # Build citations here from the actual retrieved policy chunks so the
        # response carries real, source-grounded policy evidence.
        result.policy_citations = [
            Citation(
                document_id=e.document_id,
                chunk_id=e.chunk_id,
                page_number=e.page_number,
                quoted_text=e.chunk_text[:500],
                document_type=e.document_type,
                start_offset=e.start_offset,
                end_offset=(e.start_offset + min(500, len(e.chunk_text)) if e.start_offset is not None else None),
            )
            for e in policy_evidence[:5]  # cap at 5, same as _persist_finding
        ]

        # --- Persist --------------------------------------------------------
        finding = await _persist_finding(session, run.id, result, policy_evidence)

        # --- Mark completed -------------------------------------------------
        run.status = AnalysisStatus.completed
        run.completed_at = datetime.now(timezone.utc)
        await session.flush()

    except Exception as exc:
        run.status = AnalysisStatus.failed
        run.error_message = str(exc)[:500]
        run.completed_at = datetime.now(timezone.utc)
        await session.flush()
        raise

    return run, finding, result
