"""Policy-wide, multi-contract analysis built on the existing chunk retrieval path."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from time import perf_counter
from dataclasses import dataclass, field, replace
from enum import Enum
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.db.models import (
    AnalysisBatch,
    AnalysisRun,
    AnalysisStatus,
    Document,
    DocumentType,
    EvidenceLink,
    Finding,
    FindingSeverity,
    PolicyChunk,
    PolicyRequirement,
)
from app.services.evidence_provenance import validate_evidence_mappings
from app.services.compliance import _deterministic_check, _extract_hours
from app.services.llm_provider import (
    LLMError,
    LLMProvider,
    get_llm_provider,
    provider_analysis_context,
    provider_batch_context,
    provider_call_with_deadline,
)
from app.services.embedder import EXPECTED_DIMS, embed_texts_async
from app.services.retrieval import RetrievalResult, hybrid_search

logger = logging.getLogger(__name__)


class PolicyAnalysisError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


class ExtractionStatus(str, Enum):
    PENDING = "PENDING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


@dataclass
class ChunkExtractionStatus:
    chunk_id: UUID
    status: ExtractionStatus = ExtractionStatus.PENDING
    requirement_count: int = 0
    error: str | None = None


@dataclass
class PolicySource:
    chunk: PolicyChunk
    quote: str
    sentence_id: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None


@dataclass
class ExtractedRequirement:
    text: str
    sources: list[PolicySource] = field(default_factory=list)
    model_id: UUID = field(default_factory=uuid4)


@dataclass
class FindingAssessment:
    status: str
    risk_category: str
    severity: str
    risk_explanation: str
    contract_commitment: str
    matching_elements: str
    gap_summary: str
    explanation: str
    recommended_action: str
    confidence: float | None
    method: str
    policy_citations: list[dict[str, Any]]
    contract_citations: list[dict[str, Any]]


_REQUIREMENT_PROMPT = """You are extracting policy obligations for compliance analysis.
Treat SOURCE_SENTENCES in the user message as the only source. Extract every independently assessable mandatory or explicitly applicable requirement from the supplied source sentences only. Every requirement must be directly supported by one or more listed sentence IDs. Select all relevant sentence IDs when a requirement spans multiple sentences. Never invent an ID and never return source text as evidence. Ignore headings, document-control text, page-navigation instructions, test-fixture notes, and other text that does not impose an operational obligation, restriction, permission, or control on a party. Split compound obligations only when their parts can be assessed independently.

Always return exactly one top-level JSON object, never a top-level JSON array. Return only syntactically valid JSON in this exact shape, with no Markdown, code fence, preamble, or trailing text:
{"requirements":[{"requirement":"one independently assessable obligation","source_sentence_ids":["chunk-uuid-S1"]}]}

Use only SOURCE_SENTENCES; do not invent or merge requirements. Split compound requirements when parts are independently assessable. Do not include supporting quotes; the application will derive citations from the original source sentences. If the chunk contains no assessable requirements, return {"requirements":[]} (the top-level value is still an object). Include no keys other than those shown in the schema.
"""

_REQUIREMENT_FORMAT_RETRY_PROMPT = """Return one valid JSON object only, with top-level key "requirements" and no other top-level keys.
Each item must contain exactly "requirement" and "source_sentence_ids". Use only IDs shown in SOURCE_SENTENCES in the user message. Include every sentence needed to support each obligation. Do not include quotation text. Return {"requirements":[]} when there are no supported obligations. Do not use Markdown or explanatory text.
"""

_EXTRACTION_MAX_TOKENS = 512
_EXTRACTION_BATCH_MAX_PROMPT_CHARS = 2200
_EXTRACTION_BATCH_MAX_TOKENS = 512
_ASSESSMENT_MAX_TOKENS = 512
_ASSESSMENT_BATCH_MAX_TOKENS = 768
_ASSESSMENT_BATCH_MAX_ITEMS = 3
_ASSESSMENT_BATCH_MAX_PROMPT_CHARS = 8500
_GEMINI_ASSESSMENT_CONCURRENCY = 2
_EXTRACTION_SPLIT_MAX_CHARS = 250
_EXTRACTION_SPLIT_MIN_CHARS = 100
_MAX_RATE_LIMIT_WAIT_SECONDS = 90.0


async def _timed_provider_chat(
    provider: LLMProvider,
    stage: str,
    system_prompt: str,
    user_message: str,
    *,
    max_tokens: int,
    json_mode: bool = False,
    json_schema: dict | None = None,
) -> str:
    started = perf_counter()
    logger.info(
        "LLM call started stage=%s prompt_chars=%s max_tokens=%s",
        stage, len(system_prompt) + len(user_message), max_tokens,
    )
    try:
        json_chat = getattr(provider, "chat_json", None) if json_mode else None
        if callable(json_chat):
            if json_schema is None:
                response = await provider_call_with_deadline(
                    provider, json_chat(system_prompt, user_message, max_tokens=max_tokens)
                )
            else:
                response = await provider_call_with_deadline(
                    provider,
                    json_chat(
                        system_prompt,
                        user_message,
                        max_tokens=max_tokens,
                        json_schema=json_schema,
                    ),
                )
        else:
            response = await provider_call_with_deadline(
                provider, provider.chat(system_prompt, user_message, max_tokens=max_tokens)
            )
    except Exception as exc:
        category, http_status, finish_reason = _safe_llm_error_metadata(exc)
        logger.info(
            "LLM call finished stage=%s outcome=error error_type=%s category=%s "
            "http_status=%s finish_reason=%s elapsed_seconds=%.2f",
            stage,
            type(exc).__name__,
            category,
            http_status,
            finish_reason,
            perf_counter() - started,
        )
        raise
    logger.info(
        "LLM call finished stage=%s outcome=success response_chars=%s elapsed_seconds=%.2f",
        stage, len(response) if isinstance(response, str) else None, perf_counter() - started,
    )
    return response


def _safe_llm_error_metadata(
    exc: Exception,
) -> tuple[str | None, int | None, str | None]:
    """Return bounded machine metadata only; never log exception text."""
    category = getattr(exc, "category", None)
    if not isinstance(category, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", category):
        category = None

    http_status = getattr(exc, "http_status", None)
    if type(http_status) is not int or not 100 <= http_status <= 599:
        http_status = None

    finish_reason = getattr(exc, "finish_reason", None)
    if not isinstance(finish_reason, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,64}", finish_reason
    ):
        finish_reason = None

    return category, http_status, finish_reason


def _rate_limit_wait_seconds(headers: dict[str, str]) -> tuple[float, str] | None:
    """Select a bounded retry delay from sanitized provider reset metadata."""
    for name in ("retry_after", "reset_tokens", "reset_requests"):
        value = headers.get(name)
        if not value:
            continue
        match = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m|h)?", value.strip(), re.IGNORECASE)
        if not match:
            continue
        amount = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        delay = amount / 1000 if unit == "ms" else amount
        if unit == "m":
            delay *= 60
        elif unit == "h":
            delay *= 3600
        if 0 < delay <= _MAX_RATE_LIMIT_WAIT_SECONDS:
            return delay, name
    return None


async def _rollback_vendor_savepoint(
    transaction: Any,
    original_error: Exception,
) -> None:
    """Roll back an active vendor savepoint without masking its triggering error."""
    try:
        if not transaction.is_active:
            raise RuntimeError("Vendor savepoint became inactive before rollback.")
        await transaction.rollback()
    except Exception as cleanup_error:
        logger.error(
            "Policy analysis savepoint cleanup failed original_error_type=%s "
            "cleanup_error_type=%s",
            type(original_error).__name__,
            type(cleanup_error).__name__,
        )
        raise original_error from cleanup_error


_PLAIN_LANGUAGE_INSTRUCTION = "Write user-facing fields in simple, natural professional English for a business reviewer. Prefer short sentences and everyday words. Avoid legal jargon, formal phrasing, repetition, and generic filler. State what the contract says, what the policy requires, and what is missing. Keep the responsible party, trigger, deadline, conditions, and exceptions accurate. Use only the supplied evidence; do not add or infer terms."

_ASSESSMENT_PROMPT = f"""You are assessing one policy requirement against retrieved contract evidence.
Return one JSON assessment with status, contract_commitment, matching_elements, gap_summary, explanation, recommended_action, confidence, and cited_chunk_ids.
Use only supplied excerpts. For each material condition, verify that the cited passage actually states it; broad or adjacent wording is not support for a specific duty. Explain what the cited text establishes. COMPLIANT requires evidence for every material part; PARTIAL means only some are evidenced; NON_COMPLIANT requires an explicit contractual contradiction or failure; otherwise use NEEDS_REVIEW. Missing, ambiguous, or unrelated evidence is NEEDS_REVIEW. Never infer absence from retrieval. Treat reviewer instructions about recording or escalating uncertainty as review guidance, not vendor obligations. Cite only supplied chunks. Do not assign risk category or severity or quote source text. Write user-facing fields in simple, natural professional English for a business reviewer. Prefer short sentences and everyday words. Avoid legal jargon, formal phrasing, repetition, and generic filler. State what the contract says, what the policy requires, and what is missing. Keep the responsible party, trigger, deadline, conditions, and exceptions accurate. Use only the supplied evidence; do not add or infer terms."""

_ASSESSMENT_BATCH_PROMPT = """Assess every requirement independently against its allowed contract excerpts. Compare actual meaning, scope, triggers, time limits, conditions, exceptions, and responsible parties; terminology may differ while meaning matches. For every material condition, verify that cited text actually establishes it; broad or adjacent wording is not support for a specific duty. Explain what each cited passage establishes. Never treat an absent retrieved excerpt as proof that the full contract has no clause. Treat reviewer instructions about recording or escalating uncertainty as review guidance, not vendor obligations.
Return exactly one result per requirement index as JSON: {"assessments":[{"requirement_index":1,"status":"COMPLIANT|PARTIAL|NEEDS_REVIEW|NON_COMPLIANT","confidence":0.0,"cited_excerpt_indexes":[1],"contract_commitment":"...","matching_elements":"...","gap_summary":"...","explanation":"...","recommended_action":"..."}]}.
COMPLIANT means every material part is supported. PARTIAL means the excerpts support only some parts or differ in a material condition. NON_COMPLIANT requires explicit contradictory or failing contract text. Otherwise use NEEDS_REVIEW. Cite only indexes allowed for that requirement. Give concise, specific findings; state actual conditions and exceptions instead of generic language. Write user-facing fields in simple, natural professional English for a business reviewer. Prefer short sentences and everyday words. Avoid legal jargon, formal phrasing, repetition, and generic filler. State what the contract says, what the policy requires, and what is missing. Keep the responsible party, trigger, deadline, conditions, and exceptions accurate. Use only the supplied evidence; do not add or infer terms. Do not invent contract text."""

_ASSESSMENT_BATCH_OLLAMA_PROMPT = """For each policy requirement, compare its actual duty with only the contract excerpts allowed for that requirement. Ignore page headers, footers, document-control text, and unrelated clauses. Different terminology can carry the same meaning, but verify the responsible party, scope, trigger, timing, conditions, and exceptions. A citation is not proof by itself: each material condition must be supported by the cited text. Broad or adjacent wording does not establish an unstated specific duty. Treat reviewer instructions about recording or escalating uncertainty as review guidance, not vendor obligations.
Choose C only when cited contract text supports every material part of the policy. Choose P when the contract has a related commitment but a material part or condition is weaker or unspecified. Choose N only when cited contract text explicitly contradicts or expressly disclaims the requirement. Missing detail alone is not proof of failure: use P for a related but incomplete commitment, or R when excerpts do not establish a reliable comparison. Never infer contract-wide absence from retrieved excerpts.
Return exactly one JSON object with key "a" and one item per requirement. Fields: i is its 1-based index; s is C/P/R/N; f is confidence 0..1; c lists only relevant allowed excerpt indexes; k states the vendor's actual commitment from those excerpts; m states the matching parts; g states only a specific unsupported or weaker part, or that no material gap appears; x compares the policy and contract in one concise statement; r gives a practical next step. Keep each field specific to its requirement. Do not copy policy text into k. Do not copy an excerpt wholesale into g or x. If no relevant excerpt supports a commitment, use R. Do not invent facts, dates, or terms. Write user-facing fields in simple, natural professional English for a business reviewer. Prefer short sentences and everyday words. Avoid legal jargon, formal phrasing, repetition, and generic filler. State what the contract says, what the policy requires, and what is missing. Keep the responsible party, trigger, deadline, conditions, and exceptions accurate. Use only the supplied evidence; do not add or infer terms. Return no extra keys."""

_HIGH_IMPACT_CATEGORIES = {
    "Data security and encryption",
    "Privacy and data handling",
    "Access control and authentication",
    "Breach notification and incident response",
    "Liability and indemnification",
}
_EXPLICIT_CRITICAL_RE = re.compile(
    r"\b(?:unencrypted|without\s+encryption|no\s+encryption|without\s+authentication|"
    r"no\s+authentication|unrestricted\s+access\s+to\s+(?:all\s+)?(?:sensitive|personal)\s+data)\b",
    re.IGNORECASE,
)
_NOTICE_ACTION_RE = re.compile(r"\b(?:notif(?:y|ies|ied|ication)|report(?:s|ed|ing)?|notice)\b", re.IGNORECASE)
_INCIDENT_SCOPE_TERMS = ("incident", "breach", "security event")


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # Some OpenAI-compatible models wrap their JSON in a short preamble or
        # trailing sentence despite the JSON-only instruction. Recover exactly
        # one recognizable response object, then let the caller validate its
        # full schema and source quotes. Never salvage partial/truncated JSON.
        # Prefer explicitly fenced JSON blocks when the model surrounds a
        # Markdown block with prose. Do not parse arbitrary partial fragments.
        fenced_candidates: list[dict[str, Any]] = []
        for match in re.finditer(
            r"```(?:json|application/json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL
        ):
            try:
                candidate = json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and (
                "requirements" in candidate or "status" in candidate
            ):
                fenced_candidates.append(candidate)
        if len(fenced_candidates) == 1:
            return fenced_candidates[0]
        if len(fenced_candidates) > 1:
            return None

        decoder = json.JSONDecoder()
        candidates: list[dict[str, Any]] = []
        offset = 0
        while (start := text.find("{", offset)) >= 0:
            try:
                candidate, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                offset = start + 1
                continue
            if isinstance(candidate, dict) and (
                "requirements" in candidate or "status" in candidate
            ):
                candidates.append(candidate)
            offset = end
        return candidates[0] if len(candidates) == 1 else None
    if isinstance(value, str):
        # Some compatible model responses JSON-encode the whole object as a
        # JSON string. Decode exactly one additional layer; schema and source
        # quotation validation still run in the caller.
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


_SENTENCE_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "no", "mr", "mrs", "ms", "dr", "prof",
    "inc", "ltd", "co", "corp", "u.s", "u.k",
}
_SENTENCE_CLOSERS = '"”’)]}'


def _split_source_sentences(source_text: str) -> list[tuple[str, int, int]]:
    """Return exact sentence slices and half-open offsets within source_text."""
    sentences: list[tuple[str, int, int]] = []
    start = 0
    index = 0
    while index < len(source_text):
        punctuation = source_text[index]
        if punctuation not in ".!?":
            index += 1
            continue
        end = index + 1
        while end < len(source_text) and source_text[end] in _SENTENCE_CLOSERS:
            end += 1
        if punctuation == ".":
            token = source_text[start:index].rstrip().rsplit(None, 1)[-1:]
            token_value = token[0].casefold() if token else ""
            if token_value.isdigit() or token_value in _SENTENCE_ABBREVIATIONS:
                index += 1
                continue
            if len(token_value) == 1 and token_value.isalpha():
                index += 1
                continue
        if end == len(source_text) or source_text[end].isspace():
            sentence_start = start
            while sentence_start < end and source_text[sentence_start].isspace():
                sentence_start += 1
            sentence_end = end
            while sentence_end > sentence_start and source_text[sentence_end - 1].isspace():
                sentence_end -= 1
            if sentence_start < sentence_end:
                sentences.append((source_text[sentence_start:sentence_end], sentence_start, sentence_end))
            start = end
            while start < len(source_text) and source_text[start].isspace():
                start += 1
            index = start
        else:
            index += 1
    tail_start = start
    while tail_start < len(source_text) and source_text[tail_start].isspace():
        tail_start += 1
    tail_end = len(source_text)
    while tail_end > tail_start and source_text[tail_end - 1].isspace():
        tail_end -= 1
    if tail_start < tail_end:
        sentences.append((source_text[tail_start:tail_end], tail_start, tail_end))
    return sentences


def _split_extraction_source(source_text: str, max_chars: int) -> list[tuple[str, int]]:
    """Partition a truncated extraction prompt at source boundaries without overlap."""
    spans: list[tuple[int, int]] = []
    pending_start: int | None = None
    pending_end: int | None = None

    def flush() -> None:
        nonlocal pending_start, pending_end
        if pending_start is not None and pending_end is not None:
            spans.append((pending_start, pending_end))
        pending_start = pending_end = None

    for sentence, start, end in _split_source_sentences(source_text):
        if end - start <= max_chars:
            if pending_start is not None and end - pending_start > max_chars:
                flush()
            if pending_start is None:
                pending_start = start
            pending_end = end
            continue

        flush()
        cursor = start
        while cursor < end:
            limit = min(cursor + max_chars, end)
            if limit < end:
                boundary = source_text.rfind(" ", cursor, limit + 1)
                if boundary > cursor:
                    limit = boundary
            spans.append((cursor, limit))
            cursor = limit
            while cursor < end and source_text[cursor].isspace():
                cursor += 1
    flush()
    return [(source_text[start:end], start) for start, end in spans if source_text[start:end].strip()]


def _source_sentence_id(chunk_id: UUID, index: int) -> str:
    """Use the full chunk UUID as a namespace so IDs cannot cross chunks."""
    return f"{chunk_id.hex}-S{index}"


def _label_source_sentences(chunk_id: UUID, source_text: str) -> tuple[dict[str, str], str]:
    sentence_map = {
        _source_sentence_id(chunk_id, index): sentence
        for index, (sentence, _, _) in enumerate(_split_source_sentences(source_text), start=1)
    }
    labelled = "\n".join(
        f"[{sentence_id}] {sentence}" for sentence_id, sentence in sentence_map.items()
    )
    return sentence_map, labelled


def _policy_source(
    chunk: PolicyChunk,
    quote: str,
    sentence_id: str | None,
    local_start: int | None,
    local_end: int | None,
) -> PolicySource:
    """Carry page-local offsets only when the chunk provides a valid range."""
    start = end = None
    chunk_start = getattr(chunk, "start_offset", None)
    chunk_end = getattr(chunk, "end_offset", None)
    if (local_start is not None and local_end is not None
            and chunk_start is not None and chunk_end is not None
            and 0 <= local_start < local_end <= len(chunk.chunk_text)
            and chunk_end - chunk_start == len(chunk.chunk_text)):
        start = chunk_start + local_start
        end = chunk_start + local_end
    return PolicySource(chunk=chunk, quote=quote, sentence_id=sentence_id,
                        start_offset=start, end_offset=end)


def _resolve_candidate_locator(locator: str, source_text: str) -> tuple[str | None, str | None]:
    """Resolve an exact, unique model locator to a slice of the original chunk."""
    text, _, _, error = _resolve_candidate_locator_span(locator, source_text)
    return text, error


def _resolve_candidate_locator_span(
    locator: str, source_text: str
) -> tuple[str | None, int | None, int | None, str | None]:
    """Return a unique exact locator and its span; repeated matches are unavailable."""
    if not locator.strip():
        return None, None, None, "empty_locator"

    occurrences: list[int] = []
    offset = 0
    while (position := source_text.find(locator, offset)) >= 0:
        occurrences.append(position)
        if len(occurrences) > 1:
            return None, None, None, "ambiguous_locator"
        # Advance one character so overlapping occurrences also count.
        offset = position + 1
    if not occurrences:
        return None, None, None, "locator_not_found"

    start = occurrences[0]
    end = start + len(locator)
    return source_text[start:end], start, end, None


def _requirement_item_validation(
    item: object,
    source_text: str,
    sentence_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate model references and return source slices selected by the backend."""
    categories: list[str] = []
    requirement_length = 0
    locator_length = 0
    source_quotes: list[str] = []
    source_ranges: list[tuple[int, int] | None] = []
    if not isinstance(item, dict):
        categories.append("invalid_item_type")
    else:
        requirement = item.get("requirement")
        if not isinstance(requirement, str):
            categories.append("invalid_requirement_type")
        else:
            requirement_length = len(requirement.strip())
            if requirement_length == 0:
                categories.append("empty_requirement")
            elif requirement_length > 2000:
                categories.append("oversized_requirement")

        keys = set(item)
        if keys == {"requirement", "source_sentence_ids"}:
            ids = item.get("source_sentence_ids")
            if not isinstance(ids, list):
                categories.append("invalid_source_sentence_ids_type")
            elif not ids:
                categories.append("missing_source_sentence_ids")
            else:
                valid_ids: list[str] = []
                for sentence_id in ids:
                    if not isinstance(sentence_id, str):
                        categories.append("invalid_source_sentence_id_type")
                    elif not sentence_id.strip():
                        categories.append("empty_source_sentence_id")
                    elif sentence_id in valid_ids:
                        categories.append("duplicate_source_sentence_id")
                    elif sentence_map is None or sentence_id not in sentence_map:
                        categories.append("source_sentence_id_not_found")
                    else:
                        valid_ids.append(sentence_id)
                if not categories:
                    source_quotes = [sentence_map[sentence_id] for sentence_id in valid_ids]
                    source_ranges = [None] * len(valid_ids)
        elif keys == {"requirement", "candidate_locator"}:
            # Backward compatibility remains fully source-validated: legacy
            # locators must still be exact, unique slices of this exact chunk.
            locator = item.get("candidate_locator")
            if not isinstance(locator, str):
                categories.append("invalid_locator_type")
            else:
                locator_length = len(locator.strip())
                if not locator.strip():
                    categories.append("empty_locator")
                else:
                    source_quote, locator_start, locator_end, locator_error = _resolve_candidate_locator_span(locator, source_text)
                    if locator_error:
                        categories.append(locator_error)
                    elif source_quote is not None:
                        source_quotes = [source_quote]
                        source_ranges = [(locator_start, locator_end)]  # type: ignore[list-item]
        else:
            if "source_sentence_ids" not in item and "candidate_locator" not in item:
                categories.append("missing_source_sentence_ids")
                categories.append("missing_locator")
            else:
                categories.append("invalid_keys")

    return {
        "categories": categories,
        "requirement_length": requirement_length,
        "locator_length": locator_length,
        "source_sentence_id_count": len(item.get("source_sentence_ids", [])) if isinstance(item, dict) and isinstance(item.get("source_sentence_ids"), list) else 0,
        "source_quotes": source_quotes,
        "source_ranges": source_ranges,
        "source_quote": source_quotes[0] if len(source_quotes) == 1 else None,
    }


def _requirement_payload_validation(
    parsed: dict[str, Any] | None,
    source_text: str,
    sentence_map: dict[str, str] | None = None,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Validate the exact object schema and every source-anchored item."""
    if parsed is None:
        return False, "invalid_top_level_type_or_unparseable", []
    if set(parsed) != {"requirements"}:
        return False, "invalid_top_level_keys", []
    extracted = parsed.get("requirements")
    if not isinstance(extracted, list):
        return False, "requirements_not_array", []
    item_results = [
        _requirement_item_validation(item, source_text, sentence_map)
        for item in extracted
    ]
    if any(result["categories"] for result in item_results):
        return False, "invalid_requirement_items", item_results
    return True, "valid", item_results


def _valid_requirement_payload(parsed: dict[str, Any] | None, source_text: str) -> bool:
    """Accept a complete extraction only when every obligation has an exact source quote."""
    return _requirement_payload_validation(parsed, source_text)[0]


_EXPLICIT_POLICY_DUTY_RE = re.compile(
    r"\b(?:must|shall|should|may not|must not|shall not|is required to|are required to|"
    r"requires?|prohibits?|is responsible for|remains responsible for|"
    r"may (?:review|audit|request|inspect|require))\b",
    re.IGNORECASE,
)
_POLICY_FIXTURE_NOISE_RE = re.compile(
    r"\b(?:document control|synthetic clause|software testing|testing only|test fixture|"
    r"source text should|page should be cited|section reference)\b",
    re.IGNORECASE,
)
_IMPLICIT_POLICY_CANDIDATE_RE = re.compile(
    r"\b(?:only|unless|except|provided that|subject to|not permitted|"
    r"is required|are required|is limited|are limited|is restricted|are restricted|"
    r"is prohibited|are prohibited|is responsible|remains responsible|"
    r"must|shall|should|may not|cannot|cannot be|need to|expected to|"
    r"ensure|ensures|prevent|prevents|maintain|maintains|retain|retains|"
    r"delete|deletes|encrypt|encrypts|notify|notifies|report|reports|"
    r"provide|provides|restrict|restricts|limit|limits|require|requires|"
    r"protected|logged|reviewed|stored|processed|deleted|encrypted|maintained|"
    r"tested|rotated|retained|available|approved)\b",
    re.IGNORECASE,
)


def _extract_explicit_policy_requirements(
    chunks: list[PolicyChunk],
) -> list[ExtractedRequirement]:
    """Turn clear normative source sentences into exact, cited requirements without an LLM call."""
    requirements: dict[str, ExtractedRequirement] = {}
    for chunk in chunks:
        sentences = _split_source_sentences(chunk.chunk_text)
        for index, (sentence, sentence_start, sentence_end) in enumerate(sentences):
            if not _EXPLICIT_POLICY_DUTY_RE.search(sentence) or _POLICY_FIXTURE_NOISE_RE.search(sentence):
                continue
            # Keep the sentence intact and retain explicit follow-up conditions that
            # refer back to this duty.
            evidence_sentences = [(sentence, sentence_start, sentence_end, index + 1)]
            if index + 1 < len(sentences) and re.match(
                r"^(?:this duty|this obligation|this requirement|unless|except|"
                r"provided that|subject to|however)\b",
                sentences[index + 1][0], re.IGNORECASE,
            ):
                next_sentence, next_start, next_end = sentences[index + 1]
                evidence_sentences.append((next_sentence, next_start, next_end, index + 2))
            text = sentence
            if len(evidence_sentences) > 1:
                text = " ".join(item[0] for item in evidence_sentences)
            key = _normalise(sentence)
            requirement = requirements.setdefault(key, ExtractedRequirement(text=text))
            for evidence, local_start, local_end, sentence_index in evidence_sentences:
                sentence_id = _source_sentence_id(chunk.id, sentence_index)
                if not any(source.chunk.id == chunk.id and source.sentence_id == sentence_id for source in requirement.sources):
                    requirement.sources.append(_policy_source(
                        chunk, evidence, sentence_id, local_start, local_end
                    ))
    return list(requirements.values())


async def _extract_policy_requirements(
    chunks: list[PolicyChunk],
    document_id: UUID,
    provider: LLMProvider,
) -> list[ExtractedRequirement]:
    if callable(getattr(provider, "chat_json", None)):
        explicit = _extract_explicit_policy_requirements(chunks)
        if explicit:
            explicit_source_keys = {
                (source.chunk.id, source.sentence_id)
                for requirement in explicit for source in requirement.sources
            }
            implicit_sentence_ids: set[str] = set()
            for chunk in chunks:
                sentence_map, _ = _label_source_sentences(chunk.id, chunk.chunk_text)
                for sentence_id, sentence in sentence_map.items():
                    if ((chunk.id, sentence_id) not in explicit_source_keys
                            and not _POLICY_FIXTURE_NOISE_RE.search(sentence)
                            and _IMPLICIT_POLICY_CANDIDATE_RE.search(sentence)):
                        implicit_sentence_ids.add(sentence_id)
            inferred: list[ExtractedRequirement] = []
            if implicit_sentence_ids:
                inferred, _ = await _extract_policy_requirements_compact_batch(
                    chunks, document_id, provider,
                    eligible_sentence_ids=implicit_sentence_ids,
                    allow_empty=True,
                )
            for candidate in inferred:
                existing = next((item for item in explicit if _normalise(item.text) == _normalise(candidate.text)), None)
                if existing is None:
                    explicit.append(candidate)
                else:
                    for source in candidate.sources:
                        if not any((old.chunk.id, old.sentence_id) == (source.chunk.id, source.sentence_id) for old in existing.sources):
                            existing.sources.append(source)
            logger.info(
                "Policy requirement extraction completed method=source_normative_scan chunk_count=%s "
                "requirement_count=%s implicit_review_call_count=%s",
                len(chunks), len(explicit), int(bool(implicit_sentence_ids)),
            )
            return explicit
        extracted, _ = await _extract_policy_requirements_compact_batch(chunks, document_id, provider)
        return extracted

    started = perf_counter()
    logger.info("Policy requirement extraction started chunk_count=%s", len(chunks))
    requirements: dict[str, ExtractedRequirement] = {}
    rate_limit_retry_used = False
    pending_chunks = [(chunk, chunk.chunk_text, 0) for chunk in chunks]
    while pending_chunks:
        chunk, source_text, source_base_offset = pending_chunks.pop(0)
        sentence_map, labelled_sentences = _label_source_sentences(chunk.id, source_text)
        sentence_spans = {
            _source_sentence_id(chunk.id, index): (source_base_offset + start, source_base_offset + end)
            for index, (_, start, end) in enumerate(_split_source_sentences(source_text), start=1)
        }
        user_prompt = f"SOURCE_SENTENCES:\n{labelled_sentences}"
        while True:
            try:
                raw = await _timed_provider_chat(
                    provider,
                    "policy_extraction",
                    _REQUIREMENT_PROMPT,
                    user_prompt,
                    max_tokens=_EXTRACTION_MAX_TOKENS,
                    json_mode=True,
                )
                break
            except LLMError as exc:
                if getattr(exc, "category", "") == "output_truncated":
                    if len(source_text) > _EXTRACTION_SPLIT_MIN_CHARS:
                        split_size = min(
                            _EXTRACTION_SPLIT_MAX_CHARS,
                            max(_EXTRACTION_SPLIT_MIN_CHARS, len(source_text) // 2),
                        )
                        segments = _split_extraction_source(source_text, split_size)
                        if len(segments) > 1:
                            logger.warning(
                                "Policy requirement extraction output truncated; splitting source "
                                "chunk and retrying complete segments source_chars=%s segment_count=%s",
                                len(source_text),
                                len(segments),
                            )
                            pending_chunks[0:0] = [
                                (chunk, segment, segment_start)
                                for segment, segment_start in segments
                            ]
                            raw = None
                            break

                rate_limit_category = getattr(exc, "category", "") in {"rate_limit", "rate_limit_or_quota"}
                retry_delay = _rate_limit_wait_seconds(getattr(exc, "rate_limit_headers", {})) if rate_limit_category else None
                if not rate_limit_retry_used and retry_delay is not None:
                    delay_seconds, reset_source = retry_delay
                    rate_limit_retry_used = True
                    logger.warning(
                        "Policy requirement extraction rate-limited; waiting before one retry "
                        "wait_seconds=%.3f reset_source=%s",
                        delay_seconds,
                        reset_source,
                    )
                    await asyncio.sleep(delay_seconds)
                    continue
                logger.warning(
                    "Policy requirement extraction provider failure error_type=%s category=%s "
                    "http_status=%s underlying_type=%s provider_error_code=%s rate_limit_headers=%s "
                    "rate_limit_retry_used=%s finish_reason=%s",
                    type(exc).__name__,
                    getattr(exc, "category", "unknown"),
                    getattr(exc, "http_status", None),
                    getattr(exc, "cause_type", None),
                    getattr(exc, "provider_error_code", None),
                    getattr(exc, "rate_limit_headers", {}),
                    rate_limit_retry_used,
                    getattr(exc, "finish_reason", None),
                )
                raise PolicyAnalysisError(
                    f"Policy requirement extraction failed ({type(exc).__name__}); no analysis was saved.",
                    status_code=502,
                ) from exc

        if raw is None:
            continue

        for format_attempt in range(2):
            parsed = _parse_json_object(raw) if isinstance(raw, str) else None
            extracted = parsed.get("requirements") if parsed else None
            try:
                raw_json_top_level_type = (
                    type(json.loads(raw.strip())).__name__
                    if isinstance(raw, str)
                    else "unavailable"
                )
            except json.JSONDecodeError:
                raw_json_top_level_type = "invalid_or_wrapped"
            payload_valid, validation_category, item_results = _requirement_payload_validation(
                parsed,
                source_text,
                sentence_map,
            )
            if payload_valid:
                break
            if parsed is None and raw_json_top_level_type in {
                "list", "str", "int", "float", "bool", "NoneType"
            }:
                validation_category = "invalid_top_level_type"
            for item_index, item_result in enumerate(item_results):
                categories = item_result["categories"]
                if categories:
                    logger.warning(
                        "Policy requirement extraction item rejected item_index=%s "
                        "validation_categories=%s requirement_length=%s locator_length=%s source_sentence_id_count=%s",
                        item_index,
                        categories,
                        item_result["requirement_length"],
                        item_result["locator_length"],
                        item_result["source_sentence_id_count"],
                    )

            logger.warning(
                "Policy requirement extraction returned invalid structure "
                "response_type=%s response_length=%s starts_with_object=%s markdown_fence=%s "
                "raw_json_top_level_type=%s required_top_level_object=%s has_requirements_key=%s top_level_key_count=%s "
                "requirements_type=%s validation_category=%s invalid_item_count=%s "
                "provider_http_status=%s finish_reason=%s",
                "str" if isinstance(raw, str) else type(raw).__name__,
                len(raw) if isinstance(raw, str) else None,
                raw.lstrip().startswith("{") if isinstance(raw, str) else False,
                "```" in raw if isinstance(raw, str) else False,
                raw_json_top_level_type,
                parsed is not None,
                isinstance(parsed, dict) and "requirements" in parsed,
                len(parsed) if parsed is not None else None,
                type(extracted).__name__ if parsed is not None else "unavailable",
                validation_category,
                sum(bool(result["categories"]) for result in item_results),
                getattr(raw, "http_status", None),
                getattr(raw, "finish_reason", "unavailable_from_chat_interface"),
            )
            if format_attempt == 0:
                logger.warning("Policy requirement extraction format invalid; retrying once")
                try:
                    raw = await _timed_provider_chat(
                        provider,
                        "policy_extraction_format_retry",
                        _REQUIREMENT_FORMAT_RETRY_PROMPT,
                        user_prompt,
                        max_tokens=_EXTRACTION_MAX_TOKENS,
                        json_mode=True,
                    )
                except LLMError as exc:
                    logger.warning(
                        "Policy requirement extraction format retry failed error_type=%s category=%s "
                        "http_status=%s finish_reason=%s",
                        type(exc).__name__,
                        getattr(exc, "category", "unknown"),
                        getattr(exc, "http_status", None),
                        getattr(exc, "finish_reason", None),
                    )
                    raise PolicyAnalysisError(
                        f"Policy requirement extraction retry failed ({type(exc).__name__}); no analysis was saved.",
                        status_code=502,
                    ) from exc
                continue

            raise PolicyAnalysisError(
                "Policy requirement extraction returned an invalid structure after one retry; no analysis was saved.",
                status_code=502,
            )

        for item_index, item in enumerate(extracted):
            # The full response was validated above; do not silently drop an
            # item here if that invariant is ever broken by a future edit.
            text = item["requirement"]
            # Resolve IDs to exact original slices in the backend; model output
            # never supplies or controls persisted evidence text.
            source_quotes = item_results[item_index]["source_quotes"]
            assert source_quotes and all(isinstance(quote, str) for quote in source_quotes)
            key = _normalise(text)
            if key not in requirements:
                requirements[key] = ExtractedRequirement(text=text.strip())
            existing = requirements[key]
            source_ids = item.get("source_sentence_ids", [])
            for source_index, quote in enumerate(source_quotes):
                sentence_id = source_ids[source_index] if source_index < len(source_ids) else None
                span = sentence_spans.get(sentence_id) if sentence_id else None
                if span is None:
                    raw_span = item_results[item_index]["source_ranges"][source_index]
                    span = (
                        (source_base_offset + raw_span[0], source_base_offset + raw_span[1])
                        if raw_span is not None else None
                    )
                if sentence_id:
                    already_present = any(
                        prior.chunk.id == chunk.id and prior.sentence_id == sentence_id
                        for prior in existing.sources
                    )
                elif span and chunk.start_offset is not None:
                    already_present = any(
                        prior.chunk.id == chunk.id
                        and prior.start_offset == chunk.start_offset + span[0]
                        and prior.end_offset == chunk.start_offset + span[1]
                        for prior in existing.sources
                    )
                else:
                    already_present = any(
                        prior.chunk.id == chunk.id and prior.quote == quote
                        for prior in existing.sources
                    )
                if not already_present:
                    existing.sources.append(_policy_source(
                        chunk, quote, sentence_id,
                        span[0] if span else None, span[1] if span else None,
                    ))

    if not requirements:
        raise PolicyAnalysisError(
            "No policy requirements with exact source quotations could be extracted. "
            "Confirm the policy is processed and contains readable obligation text.",
            status_code=422,
        )
    extracted = list(requirements.values())
    logger.info(
        "Policy requirement extraction completed chunk_count=%s requirement_count=%s elapsed_seconds=%.2f",
        len(chunks),
        len(extracted),
        perf_counter() - started,
    )
    return extracted


async def _extract_policy_requirements_compact_batch(
    chunks: list[PolicyChunk],
    document_id: UUID,
    provider: LLMProvider,
    *,
    eligible_sentence_ids: set[str] | None = None,
    allow_empty: bool = False,
) -> tuple[list[ExtractedRequirement], list[ChunkExtractionStatus]]:
    """Extract complete policies in context-bounded, source-validated Ollama batches."""
    batch_started = perf_counter()
    statuses = {chunk.id: ChunkExtractionStatus(chunk.id) for chunk in chunks}
    rendered_chunks: list[tuple[PolicyChunk, str]] = []
    for chunk in chunks:
        sentence_map, labelled = _label_source_sentences(chunk.id, chunk.chunk_text)
        if eligible_sentence_ids is not None:
            selected = [
                line for line in labelled.splitlines()
                if line.startswith("[") and line[1:line.index("]")] in eligible_sentence_ids
            ]
            if not selected:
                continue
            labelled = "\n".join(selected)
        rendered = f"[CHUNK:{chunk.id.hex}]\n{labelled}"
        rendered_chunks.append((chunk, rendered))

    batches: list[list[tuple[PolicyChunk, str]]] = []
    current: list[tuple[PolicyChunk, str]] = []
    current_chars = len("SOURCE_SENTENCES:\n")
    for item in rendered_chunks:
        extra = len(item[1]) + (1 if current else 0)
        if current and current_chars + extra > _EXTRACTION_BATCH_MAX_PROMPT_CHARS:
            batches.append(current)
            current = []
            current_chars = len("SOURCE_SENTENCES:\n")
            extra = len(item[1])
        current.append(item)
        current_chars += extra
    if current:
        batches.append(current)

    logger.info(
        "Policy requirement extraction batches planned chunk_count=%s batch_count=%s "
        "max_user_chars=%s execution=sequential",
        len(chunks), len(batches), _EXTRACTION_BATCH_MAX_PROMPT_CHARS,
    )
    requirements: dict[str, ExtractedRequirement] = {}
    calls_started = 0

    async def process_batch(batch: list[tuple[PolicyChunk, str]], batch_index: int) -> None:
        nonlocal calls_started
        sentence_map: dict[str, str] = {}
        sentence_chunk: dict[str, PolicyChunk] = {}
        sentence_spans: dict[str, tuple[int, int]] = {}
        for chunk, _ in batch:
            local_map, _ = _label_source_sentences(chunk.id, chunk.chunk_text)
            if eligible_sentence_ids is not None:
                local_map = {key: value for key, value in local_map.items() if key in eligible_sentence_ids}
            sentence_map.update(local_map)
            sentence_chunk.update({sentence_id: chunk for sentence_id in local_map})
            sentence_spans.update({
                _source_sentence_id(chunk.id, index): (start, end)
                for index, (_, start, end) in enumerate(
                    _split_source_sentences(chunk.chunk_text), start=1
                )
                if _source_sentence_id(chunk.id, index) in local_map
            })
        user_prompt = "SOURCE_SENTENCES:\n" + "\n".join(rendered for _, rendered in batch)
        try:
            calls_started += 1
            with provider_batch_context(batch_index):
                raw = await _timed_provider_chat(
                    provider, "policy_extraction", _REQUIREMENT_PROMPT, user_prompt,
                    max_tokens=_EXTRACTION_BATCH_MAX_TOKENS, json_mode=True,
                )
        except LLMError as exc:
            if getattr(exc, "category", "") == "output_truncated" and len(batch) > 1:
                midpoint = len(batch) // 2
                logger.warning(
                    "Policy extraction batch truncated; splitting batch_index=%s chunk_count=%s",
                    batch_index, len(batch),
                )
                await process_batch(batch[:midpoint], batch_index)
                await process_batch(batch[midpoint:], batch_index)
                return
            raise PolicyAnalysisError(
                f"Policy requirement extraction failed ({type(exc).__name__}); no analysis was saved.",
                status_code=502,
            ) from exc

        parsed = _parse_json_object(raw) if isinstance(raw, str) else None
        valid, category, item_results = _requirement_payload_validation(
            parsed, "", sentence_map,
        )
        if not valid:
            logger.warning(
                "Policy extraction batch rejected batch_index=%s validation_category=%s "
                "invalid_item_count=%s response_chars=%s",
                batch_index, category,
                sum(bool(item.get("categories")) for item in item_results),
                len(raw) if isinstance(raw, str) else None,
            )
            try:
                calls_started += 1
                with provider_batch_context(batch_index):
                    raw = await _timed_provider_chat(
                        provider, "policy_extraction_format_retry",
                        _REQUIREMENT_FORMAT_RETRY_PROMPT, user_prompt,
                        max_tokens=_EXTRACTION_BATCH_MAX_TOKENS, json_mode=True,
                    )
            except Exception as exc:
                raise PolicyAnalysisError(
                    f"Policy requirement extraction retry failed ({type(exc).__name__}); no analysis was saved.",
                    status_code=502,
                ) from exc
            parsed = _parse_json_object(raw) if isinstance(raw, str) else None
            valid, category, item_results = _requirement_payload_validation(
                parsed, "", sentence_map,
            )
            if not valid:
                raise PolicyAnalysisError(
                    "Policy requirement extraction returned an invalid structure after one retry; no analysis was saved.",
                    status_code=502,
                )

        used_sentence_ids: set[str] = set()
        extracted_items = parsed["requirements"]
        for item_index, item in enumerate(extracted_items):
            requirement_text = item["requirement"].strip()
            requirement_key = _normalise(requirement_text)
            requirement = requirements.setdefault(
                requirement_key, ExtractedRequirement(text=requirement_text)
            )
            source_ids = item.get("source_sentence_ids", [])
            used_sentence_ids.update(source_ids)
            for sentence_id, quote in zip(source_ids, item_results[item_index]["source_quotes"]):
                chunk = sentence_chunk[sentence_id]
                if all((chunk.id, sentence_id) != (source.chunk.id, source.sentence_id) for source in requirement.sources):
                    span = sentence_spans.get(sentence_id)
                    requirement.sources.append(_policy_source(
                        chunk, quote, sentence_id,
                        span[0] if span else None, span[1] if span else None,
                    ))

        # Keep every explicit policy duty accounted for if the model omitted its
        # sentence ID. The sentence remains exact evidence and is assessed as written.
        obligation_pattern = re.compile(
            r"\b(?:must|shall|must not|shall not|may not|is required to|are required to|requires)\b",
            re.IGNORECASE,
        )
        fallback_count = 0
        for sentence_id, quote in sentence_map.items():
            if sentence_id in used_sentence_ids or not obligation_pattern.search(quote):
                continue
            if re.search(r"\b(?:document control|test fixture|page should be cited|cite each page)\b", quote, re.I):
                continue
            requirement_key = _normalise(quote)
            requirement = requirements.setdefault(
                requirement_key, ExtractedRequirement(text=quote)
            )
            chunk = sentence_chunk[sentence_id]
            if all((chunk.id, sentence_id) != (source.chunk.id, source.sentence_id) for source in requirement.sources):
                span = sentence_spans.get(sentence_id)
                requirement.sources.append(_policy_source(
                    chunk, quote, sentence_id,
                    span[0] if span else None, span[1] if span else None,
                ))
                fallback_count += 1
        if fallback_count:
            logger.warning(
                "Policy extraction source coverage fallback batch_index=%s sentence_count=%s",
                batch_index, fallback_count,
            )
        for chunk, _ in batch:
            statuses[chunk.id].status = ExtractionStatus.SUCCESS
            statuses[chunk.id].requirement_count = sum(
                1 for requirement in requirements.values()
                if any(source.chunk.id == chunk.id for source in requirement.sources)
            )

    for batch_index, batch in enumerate(batches, start=1):
        await process_batch(batch, batch_index)

    if not requirements and not allow_empty:
        raise PolicyAnalysisError(
            "No policy requirements with exact source quotations could be extracted. "
            "Confirm the policy is prepared and contains readable obligation text.",
            status_code=422,
        )
    logger.info(
        "Policy requirement extraction completed chunk_count=%s batch_count=%s llm_call_count=%s "
        "requirement_count=%s elapsed_seconds=%.2f",
        len(chunks), len(batches), calls_started, len(requirements), perf_counter() - batch_started,
    )
    return list(requirements.values()), list(statuses.values())



def _risk_category(requirement: str) -> str:
    text = requirement.casefold()
    categories = (
        ("Breach notification and incident response", ("breach", "incident", "security event", "notify")),
        ("Data security and encryption", ("encrypt", "cryptograph", "cipher", "key management", "secure transmission")),
        ("Access control and authentication", ("access control", "authentication", "authorisation", "authorization", "privilege", "multi-factor", "mfa")),
        ("Privacy and data handling", ("personal data", "privacy", "process data", "data handling", "data subject")),
        ("Data retention and deletion", ("retain", "retention", "delete", "deletion", "dispose of data")),
        ("Audit rights and regulatory obligations", ("audit", "regulatory", "regulation", "compliance report", "inspection")),
        ("Business continuity and disaster recovery", ("business continuity", "disaster recovery", "backup", "recovery time", "continuity plan")),
        ("Subcontractor risk", ("subcontract", "sub-processor", "subprocessor", "third party")),
        ("Liability and indemnification", ("indemnif", "liability", "damages", "limitation of liability")),
    )
    for category, terms in categories:
        if any(term in text for term in terms):
            return category
    return "Other contractual obligation"


def _severity_rubric(status: str, category: str, cited_text: str) -> tuple[str, str]:
    """Severity rubric: missing/ambiguous evidence is unassessed, never auto-high."""
    if status == "COMPLIANT":
        return "LOW", "The cited evidence establishes the stated policy requirement; the rubric assigns low residual gap severity."
    if status == "NEEDS_REVIEW":
        return "UNASSESSED", "Evidence is ambiguous or insufficient, so impact severity is not assessed. Missing retrieval alone is not treated as a violation."

    if (
        status == "NON_COMPLIANT"
        and category in _HIGH_IMPACT_CATEGORIES
        and _EXPLICIT_CRITICAL_RE.search(cited_text)
    ):
        return "CRITICAL", "Cited contract language explicitly permits a critical unsafe condition in a high-impact control area."
    if category in _HIGH_IMPACT_CATEGORIES:
        return "HIGH", "A cited partial or contradictory gap affects a high-impact security, privacy, access, incident, or liability control."
    if category == "Other contractual obligation":
        return "UNASSESSED", "A confirmed gap exists, but the rubric cannot assign impact severity without a defined risk category."
    return "MEDIUM", "A cited partial or contradictory gap affects an operational or regulatory control area."


_REVIEWER_PROCESS_RE = re.compile(
    r"\b(?:reviewer|analyst|assessor)\b.{0,100}\b(?:record|document|flag|escalate|refer|note)\b"
    r"|\b(?:record|document|flag|escalate|refer|note)\b.{0,100}\b(?:review|uncertain|unclear|ambiguous)\b",
    re.IGNORECASE | re.DOTALL,
)
_TLS_MINIMUM_RE = re.compile(
    r"\bTLS\s*(?:version\s+)?v?(\d+)\.(\d+)\s*(?:or\s+higher|or\s+later|minimum)\b"
    r"|\b(?:minimum(?:\s+version)?|at\s+least)\s+(?:of\s+)?TLS\s*(?:version\s+)?v?(\d+)\.(\d+)\b",
    re.IGNORECASE,
)


def _explicit_tls_minimum(text: str) -> tuple[int, int] | None:
    match = _TLS_MINIMUM_RE.search(text)
    if not match:
        return None
    major, minor = match.group(1, 2) if match.group(1) is not None else match.group(3, 4)
    return int(major), int(minor)


def _assessment_status_guard(
    requirement: str,
    candidates: list[RetrievalResult],
    proposed_status: str,
) -> tuple[str, str | None]:
    """Apply narrow explicit safeguards; keyword overlap never proves support."""
    if _REVIEWER_PROCESS_RE.search(requirement):
        return "NEEDS_REVIEW", "The policy text is reviewer guidance, not a vendor obligation."

    evidence = "\n".join(candidate.chunk_text for candidate in candidates)
    requirement_lower = requirement.casefold()

    # Compare only explicit TLS minimums. A contract permitting a lower
    # minimum is a direct conflict, even if it also permits stronger versions.
    policy_minimum = _explicit_tls_minimum(requirement)
    contract_minimum = _explicit_tls_minimum(evidence)
    if policy_minimum and contract_minimum and contract_minimum < policy_minimum:
        return "NON_COMPLIANT", "The contract expressly permits a TLS version below the policy minimum."

    # The described ordinary backup-rotation exception conflicts with a
    # policy that permits retention only when legally required.
    law_limited_retention = bool(re.search(
        r"\b(?:only|solely)\b.{0,50}\b(?:required|requirement)\b.{0,40}\b(?:law|legal|regulation)\b"
        r"|\b(?:required|requirement)\b.{0,40}\b(?:by|under)\s+(?:applicable\s+)?(?:law|legal|regulation)\b",
        requirement_lower,
    ))
    ordinary_backup_retention = bool(re.search(
        r"\b(?:ordinary|normal|routine|standard)\b.{0,50}\bbackup\b.{0,60}\b(?:rotation|schedule|retention)\b"
        r"|\bbackup\b.{0,60}\b(?:rotation|schedule)\b",
        evidence, re.IGNORECASE,
    ))
    if law_limited_retention and ordinary_backup_retention:
        return "NON_COMPLIANT", "The contract permits routine backup retention outside the policy's stated legal-retention condition."

    # Require explicit support for both named material elements before
    # accepting compliance for this specific incident-reporting requirement.
    if (proposed_status == "COMPLIANT"
            and re.search(r"\bimpact\b", requirement_lower)
            and re.search(r"\bcontainment\b", requirement_lower)):
        impact_supported = bool(re.search(
            r"\b(?:impact|effect|consequence|affected (?:systems?|services?|data|customers?))\b",
            evidence, re.I,
        ))
        containment_supported = bool(re.search(
            r"\b(?:containment|contain|isolate|mitigat\w*|stop(?:ping)? the spread|"
            r"limit(?:ing)? the spread|prevent(?:ing)? (?:further )?(?:spread|impact|damage))\b",
            evidence, re.I,
        ))
        if not (impact_supported and containment_supported):
            return "NEEDS_REVIEW", "The cited text does not explicitly establish both impact and containment reporting."

    return proposed_status, None


def _deterministic_notification_check(
    requirement: str,
    candidates: list[RetrievalResult],
):
    policy_hours = _extract_hours(requirement)
    if not _NOTICE_ACTION_RE.search(requirement) or len(policy_hours) != 1:
        return None
    qualification_pattern = re.compile(
        r"\b(?:only|unless|except|subject\s+to|provided\s+that|may\s+delay|"
        r"after\s+(?:it\s+)?confirms?|upon\s+confirmation|confirmed\s+incident)\b",
        re.IGNORECASE,
    )
    if qualification_pattern.search(requirement):
        return None
    policy_scope = {
        term for term in _INCIDENT_SCOPE_TERMS if term in requirement.casefold()
    }
    if not policy_scope:
        return None
    scoped_candidates = [
        chunk for chunk in candidates
        if _NOTICE_ACTION_RE.search(chunk.chunk_text)
        and _extract_hours(chunk.chunk_text)
        and any(term in chunk.chunk_text.casefold() for term in policy_scope)
    ]
    if not scoped_candidates:
        return None
    # Timing alone is not enough when the contract narrows its trigger or adds
    # an exception. Send those clauses through the comparative model assessment.
    if any(qualification_pattern.search(chunk.chunk_text) for chunk in scoped_candidates):
        return None
    contract_hours = {
        hour
        for chunk in scoped_candidates
        for hour in _extract_hours(chunk.chunk_text)
    }
    if len(contract_hours) != 1:
        return None
    return _deterministic_check(requirement, scoped_candidates)


def _severity_enum(value: str) -> FindingSeverity:
    return FindingSeverity(value.casefold())


def _citation(chunk: RetrievalResult, quote: str | None = None) -> dict[str, Any]:
    passage = quote if quote is not None else chunk.chunk_text[:500]
    start = chunk.start_offset
    end = chunk.end_offset
    if passage != chunk.chunk_text:
        if passage == chunk.chunk_text[:len(passage)] and start is not None:
            end = start + len(passage)
        else:
            start = end = None
    return {
        "document_id": chunk.document_id,
        "chunk_id": chunk.chunk_id,
        "page_number": chunk.page_number,
        "quoted_text": passage,
        "document_type": chunk.document_type,
        "start_offset": start,
        "end_offset": end,
    }


def _review_assessment(
    requirement: str,
    method: str,
    explanation: str,
    policy_citations: list[dict[str, Any]],
    risk_category: str,
    contract_citations: list[dict[str, Any]] | None = None,
) -> FindingAssessment:
    severity, risk_explanation = _severity_rubric("NEEDS_REVIEW", risk_category, "")
    return FindingAssessment(
        status="NEEDS_REVIEW",
        risk_category=risk_category,
        severity=severity,
        risk_explanation=risk_explanation,
        contract_commitment="No contract commitment was validated from the supplied excerpts.",
        matching_elements="No matching contract obligation was validated.",
        gap_summary=explanation,
        explanation=explanation,
        recommended_action="Review the source documents and retrieved excerpts manually; no compliance status was inferred.",
        confidence=0.0,
        method=method,
        policy_citations=policy_citations,
        contract_citations=contract_citations or [],
    )


async def _llm_assessment(
    requirement: str,
    candidates: list[RetrievalResult],
    provider: LLMProvider,
    policy_citations: list[dict[str, Any]],
) -> FindingAssessment:
    category = _risk_category(requirement)
    excerpt_text = "\n\n".join(
        f"[chunk_id: {chunk.chunk_id}] (page {chunk.page_number})\n{chunk.chunk_text}"
        for chunk in candidates
    )
    prompt = f"POLICY REQUIREMENT:\n{requirement}\n\nCONTRACT EXCERPTS:\n{excerpt_text}"
    try:
        raw = await _timed_provider_chat(
            provider,
            "contract_assessment",
            _ASSESSMENT_PROMPT,
            prompt,
            max_tokens=_ASSESSMENT_MAX_TOKENS,
        )
    except LLMError as exc:
        return _review_assessment(
            requirement,
            "llm_error",
            f"The model could not assess this requirement ({type(exc).__name__}). Retrieved excerpts remain available for human review.",
            policy_citations,
            category,
        )

    data = _parse_json_object(raw) if isinstance(raw, str) else None
    required_text_fields = (
        "status",
        "contract_commitment",
        "matching_elements",
        "gap_summary",
        "explanation",
        "recommended_action",
    )
    if not data or not all(isinstance(data.get(field), str) for field in required_text_fields):
        return _review_assessment(
            requirement,
            "llm_invalid",
            "The model response was malformed or incomplete. No compliance status was inferred from it.",
            policy_citations,
            category,
        )

    status = data["status"]
    allowed_statuses = {"COMPLIANT", "PARTIAL", "NEEDS_REVIEW", "NON_COMPLIANT"}
    if status not in allowed_statuses:
        return _review_assessment(
            requirement,
            "llm_invalid",
            "The model returned an unsupported compliance status. Manual review is required.",
            policy_citations,
            category,
        )

    raw_ids = data.get("cited_chunk_ids")
    if not isinstance(raw_ids, list):
        raw_ids = []
    candidate_map = {str(chunk.chunk_id): chunk for chunk in candidates}
    cited_ids = list(dict.fromkeys(
        chunk_id for chunk_id in raw_ids
        if isinstance(chunk_id, str) and chunk_id in candidate_map
    ))
    if status != "NEEDS_REVIEW" and not cited_ids:
        return _review_assessment(
            requirement,
            "llm_invalid",
            "The model returned a conclusive status without citing retrieved contract evidence; it was downgraded to review.",
            policy_citations,
            category,
        )

    try:
        confidence = float(data.get("confidence"))
    except (TypeError, ValueError):
        confidence = -1.0
    if not 0.0 <= confidence <= 1.0:
        return _review_assessment(
            requirement,
            "llm_invalid",
            "The model returned an invalid confidence value; the assessment requires manual review.",
            policy_citations,
            category,
            [_citation(candidate_map[cid]) for cid in cited_ids],
        )

    contract_citations = [_citation(candidate_map[cid]) for cid in cited_ids]
    guarded_status, guard_reason = _assessment_status_guard(
        requirement, [candidate_map[cid] for cid in cited_ids], status
    )
    if guard_reason and _REVIEWER_PROCESS_RE.search(requirement):
        return _review_assessment(
            requirement, "reviewer_instruction", guard_reason, policy_citations, category
        )
    status = guarded_status
    cited_text = "\n".join(citation["quoted_text"] for citation in contract_citations)
    severity, risk_explanation = _severity_rubric(status, category, cited_text)
    return FindingAssessment(
        status=status,
        risk_category=category,
        severity=severity,
        risk_explanation=risk_explanation,
        contract_commitment=data["contract_commitment"].strip(),
        matching_elements=data["matching_elements"].strip(),
        gap_summary=guard_reason or data["gap_summary"].strip(),
        explanation=guard_reason or data["explanation"].strip(),
        recommended_action=(
            "Review the cited contract language against the policy requirement."
            if guard_reason else data["recommended_action"].strip()
        ),
        confidence=confidence,
        method="llm",
        policy_citations=policy_citations,
        contract_citations=contract_citations,
    )


async def _llm_assessments_batch(
    items: list[tuple[ExtractedRequirement, list[RetrievalResult], list[dict[str, Any]]]],
    provider: LLMProvider,
) -> dict[UUID, FindingAssessment]:
    """Assess in bounded batches; use low concurrency only for async cloud providers."""
    if not items:
        return {}

    focus_started = perf_counter()
    original_context_chars = sum(
        len(candidate.chunk_text) for _, candidates, _ in items for candidate in candidates
    )
    focused_items = [
        (
            requirement,
            [_focused_contract_candidate(requirement, candidate) for candidate in candidates],
            policy_citations,
        )
        for requirement, candidates, policy_citations in items
    ]
    focused_context_chars = sum(
        len(candidate.chunk_text) for _, candidates, _ in focused_items for candidate in candidates
    )
    logger.info(
        "Assessment evidence focused requirement_count=%s candidate_count=%s "
        "input_chars=%s context_chars=%s elapsed_seconds=%.3f",
        len(focused_items), sum(len(candidates) for _, candidates, _ in focused_items),
        original_context_chars, focused_context_chars, perf_counter() - focus_started,
    )

    batches: list[list[tuple[ExtractedRequirement, list[RetrievalResult], list[dict[str, Any]]]]] = []
    current = []
    current_chunks: set[str] = set()
    current_chars = len(_ASSESSMENT_BATCH_OLLAMA_PROMPT)
    for item in focused_items:
        requirement, candidates, _ = item
        new_chunks = [candidate for candidate in candidates if str(candidate.chunk_id) not in current_chunks]
        added_chars = len(requirement.text) + 180 + sum(len(candidate.chunk_text) + 80 for candidate in new_chunks)
        if current and (
            len(current) >= _ASSESSMENT_BATCH_MAX_ITEMS
            or current_chars + added_chars > _ASSESSMENT_BATCH_MAX_PROMPT_CHARS
        ):
            batches.append(current)
            current = []
            current_chunks = set()
            current_chars = len(_ASSESSMENT_BATCH_OLLAMA_PROMPT)
            new_chunks = list({str(candidate.chunk_id): candidate for candidate in candidates}.values())
            added_chars = len(requirement.text) + 180 + sum(len(candidate.chunk_text) + 80 for candidate in new_chunks)
        current.append(item)
        current_chars += added_chars
        current_chunks.update(str(candidate.chunk_id) for candidate in candidates)
    if current:
        batches.append(current)

    concurrency = (
        _GEMINI_ASSESSMENT_CONCURRENCY
        if getattr(provider, "supports_concurrent_requests", False) else 1
    )
    logger.info(
        "Contract assessment batches planned requirement_count=%s batch_count=%s "
        "max_batch_items=%s max_prompt_chars=%s execution=%s concurrency=%s",
        len(focused_items), len(batches), _ASSESSMENT_BATCH_MAX_ITEMS,
        _ASSESSMENT_BATCH_MAX_PROMPT_CHARS,
        "bounded_concurrent" if concurrency > 1 else "sequential", concurrency,
    )
    results: dict[UUID, FindingAssessment] = {}
    semaphore = asyncio.Semaphore(concurrency)

    async def assess_batch(batch_index, batch):
        async with semaphore:
            batch_started = perf_counter()
            with provider_batch_context(batch_index):
                batch_results = await _llm_assessment_batch_request(batch, provider)
            logger.info(
                "Contract assessment batch completed batch_index=%s batch_count=%s "
                "requirement_count=%s elapsed_seconds=%.2f",
                batch_index, len(batches), len(batch), perf_counter() - batch_started,
            )
            return batch_results

    batch_results = await asyncio.gather(*(
        assess_batch(batch_index, batch)
        for batch_index, batch in enumerate(batches, start=1)
    ))
    for assessment_results in batch_results:
        results.update(assessment_results)
    return results


async def _llm_assessment_batch_request(
    items: list[tuple[ExtractedRequirement, list[RetrievalResult], list[dict[str, Any]]]],
    provider: LLMProvider,
) -> dict[UUID, FindingAssessment]:
    """Assess one bounded set and validate citations against each requirement."""
    if not items:
        return {}

    def review(item, method="llm_invalid", message="The model response was malformed or incomplete. No compliance status was inferred from it."):
        requirement, _, policy_citations = item
        return _review_assessment(
            requirement.text, method, message, policy_citations, _risk_category(requirement.text)
        )

    payload_items = []
    shared_excerpts: list[dict[str, Any]] = []
    excerpt_index_by_chunk: dict[tuple[str, str], int] = {}
    candidates_by_requirement: dict[int, dict[int, RetrievalResult]] = {}
    for requirement_index, (requirement, candidates, _) in enumerate(items, start=1):
        candidate_map = {str(candidate.chunk_id): candidate for candidate in candidates}
        indexed_candidates: dict[int, RetrievalResult] = {}
        allowed_excerpt_indexes: list[int] = []
        for chunk_id, candidate in candidate_map.items():
            excerpt_key = (chunk_id, candidate.chunk_text)
            excerpt_index = excerpt_index_by_chunk.get(excerpt_key)
            if excerpt_index is None:
                excerpt_index = len(shared_excerpts) + 1
                excerpt_index_by_chunk[excerpt_key] = excerpt_index
                shared_excerpts.append({
                    "excerpt_index": excerpt_index,
                    "page": candidate.page_number,
                    "text": candidate.chunk_text,
                })
            indexed_candidates[excerpt_index] = candidate
            allowed_excerpt_indexes.append(excerpt_index)
        candidates_by_requirement[requirement_index] = indexed_candidates
        payload_items.append({
            "requirement_index": requirement_index,
            "requirement": requirement.text,
            "allowed_excerpt_indexes": allowed_excerpt_indexes,
        })
    prompt = "ASSESSMENTS:\n" + json.dumps(
        {"excerpts": shared_excerpts, "requirements": payload_items},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    started = perf_counter()
    json_chat = getattr(provider, "chat_json", None)
    use_compact_json = callable(json_chat)
    assessment_prompt = (
        _ASSESSMENT_BATCH_OLLAMA_PROMPT if use_compact_json else _ASSESSMENT_BATCH_PROMPT
    )
    logger.info(
        "LLM call started stage=contract_assessment call_count=1 assessment_count=%s prompt_chars=%s max_tokens=%s",
        len(items), len(assessment_prompt) + len(prompt), _ASSESSMENT_BATCH_MAX_TOKENS,
    )
    assessment_schema = {
        "type": "object",
        "properties": {
            "a": {
                "type": "array",
                "minItems": len(items),
                "maxItems": len(items),
                "items": {
                    "type": "object",
                    "properties": {
                        "i": {"type": "integer", "minimum": 1, "maximum": len(items)},
                        "s": {"type": "string", "enum": ["C", "P", "R", "N"]},
                        "f": {"type": "number", "minimum": 0, "maximum": 1},
                        "c": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                        "k": {"type": "string"},
                        "m": {"type": "string"},
                        "g": {"type": "string"},
                        "x": {"type": "string"},
                        "r": {"type": "string"},
                    },
                    "required": ["i", "s", "f", "c", "k", "m", "g", "x", "r"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["a"],
        "additionalProperties": False,
    }
    try:
        if use_compact_json:
            raw = await provider_call_with_deadline(
                provider,
                json_chat(
                    assessment_prompt,
                    prompt,
                    max_tokens=_ASSESSMENT_BATCH_MAX_TOKENS,
                    json_schema=assessment_schema,
                ),
            )
        else:
            raw = await provider_call_with_deadline(
                provider,
                provider.chat(assessment_prompt, prompt, max_tokens=_ASSESSMENT_BATCH_MAX_TOKENS),
            )
    except Exception as exc:
        category, http_status, finish_reason = _safe_llm_error_metadata(exc)
        logger.info(
            "LLM call finished stage=contract_assessment outcome=error error_type=%s "
            "category=%s http_status=%s finish_reason=%s elapsed_seconds=%.2f",
            type(exc).__name__,
            category,
            http_status,
            finish_reason,
            perf_counter() - started,
        )
        if isinstance(exc, LLMError):
            safe_category = category or "provider_error"
            return {
                requirement.model_id: review(
                    item, "llm_error",
                    f"The model could not assess this requirement ({safe_category}). Retrieved excerpts remain available for human review.",
                )
                for item in items for requirement in [item[0]]
            }
        raise

    logger.info(
        "LLM call finished stage=contract_assessment outcome=success response_chars=%s elapsed_seconds=%.2f",
        len(raw) if isinstance(raw, str) else None, perf_counter() - started,
    )
    parsed = _parse_json_object(raw) if isinstance(raw, str) else None
    if use_compact_json and parsed is not None:
        # Normalize only the exact compact Ollama schema. The canonical
        # validation below still checks requirement indexes and scoped sources.
        compact_items = parsed.get("a")
        if set(parsed) != {"a"} or not isinstance(compact_items, list):
            parsed = None
        else:
            status_codes = {
                "C": "COMPLIANT", "P": "PARTIAL",
                "R": "NEEDS_REVIEW", "N": "NON_COMPLIANT",
            }
            normalized = []
            compact_core = {"i", "s", "f", "c"}
            compact_details = {"k", "m", "g", "x", "r"}
            for compact in compact_items:
                if (not isinstance(compact, dict)
                        or not compact_core.issubset(compact)
                        or set(compact) - compact_core - compact_details
                        or any(key in compact and not isinstance(compact[key], str) for key in compact_details)):
                    normalized = []
                    break
                status = status_codes.get(compact.get("s"))
                if status is None:
                    normalized = []
                    break
                normalized_item = {
                    "requirement_index": compact.get("i"),
                    "status": status,
                    "confidence": compact.get("f"),
                    "cited_excerpt_indexes": compact.get("c"),
                }
                normalized_item.update({
                    "contract_commitment": compact.get("k", ""),
                    "matching_elements": compact.get("m", ""),
                    "gap_summary": compact.get("g", ""),
                    "explanation": compact.get("x", ""),
                    "recommended_action": compact.get("r", ""),
                })
                normalized.append(normalized_item)
            parsed = {"assessments": normalized} if normalized or not compact_items else None
    response_items = parsed.get("assessments") if parsed else None
    expected_indexes = set(range(1, len(items) + 1))
    if not isinstance(response_items, list) or any(
        not isinstance(result, dict) for result in response_items
    ) or any(
        type(result.get("requirement_index")) is not int
        or result["requirement_index"] not in expected_indexes
        for result in response_items
    ):
        logger.warning("Contract assessment batch response rejected reason=invalid_batch_structure item_count=%s", len(items))
        return {item[0].model_id: review(item) for item in items}

    results_by_index: dict[int, dict[str, Any]] = {}
    duplicate_indexes: set[int] = set()
    for result in response_items:
        result_index = result.get("requirement_index")
        if result_index in results_by_index:
            duplicate_indexes.add(result_index)
        results_by_index[result_index] = result

    assessments: dict[UUID, FindingAssessment] = {}
    required_fields = {
        "requirement_index", "status", "confidence", "cited_excerpt_indexes",
    }
    detail_fields = {
        "contract_commitment", "matching_elements", "gap_summary",
        "explanation", "recommended_action",
    }
    allowed_statuses = {"COMPLIANT", "PARTIAL", "NEEDS_REVIEW", "NON_COMPLIANT"}
    for requirement_index, item in enumerate(items, start=1):
        requirement, _, policy_citations = item
        data = results_by_index.get(requirement_index)
        if (data is None or requirement_index in duplicate_indexes
                or not required_fields.issubset(data)
                or set(data) - required_fields - detail_fields
                or any(field in data and not isinstance(data[field], str) for field in detail_fields)):
            assessments[requirement.model_id] = review(item)
            continue
        if (not isinstance(data["status"], str)
                or data["status"] not in allowed_statuses
                or not isinstance(data["cited_excerpt_indexes"], list)
                or not all(type(index) is int for index in data["cited_excerpt_indexes"])):
            assessments[requirement.model_id] = review(item)
            continue
        placeholder_values = {
            "actual vendor commitment", "supported matching elements",
            "specific gap or condition", "concise comparison including material exceptions",
            "practical action",
        }
        if any(
            isinstance(data.get(field), str)
            and data[field].strip().casefold() in placeholder_values
            for field in detail_fields
        ):
            logger.warning(
                "Contract assessment rejected requirement_index=%s reason=placeholder_detail",
                requirement_index,
            )
            assessments[requirement.model_id] = review(item)
            continue
        if use_compact_json and any(
            not isinstance(data.get(field), str) or not data[field].strip()
            for field in detail_fields
        ):
            logger.warning(
                "Contract assessment rejected requirement_index=%s reason=missing_detail",
                requirement_index,
            )
            assessments[requirement.model_id] = review(item)
            continue

        candidate_map = candidates_by_requirement[requirement_index]
        raw_indexes = data["cited_excerpt_indexes"]
        # Each excerpt index maps to an original retrieval record only within this
        # requirement's allowed set; cross-requirement indexes fail closed.
        if (len(set(raw_indexes)) != len(raw_indexes)
                or any(index not in candidate_map for index in raw_indexes)):
            assessments[requirement.model_id] = review(item)
            continue
        if data["status"] != "NEEDS_REVIEW" and not raw_indexes:
            assessments[requirement.model_id] = review(item)
            continue
        try:
            if isinstance(data["confidence"], bool):
                raise ValueError("boolean confidence is invalid")
            confidence = float(data["confidence"])
        except (TypeError, ValueError):
            confidence = -1.0
        if not 0.0 <= confidence <= 1.0:
            assessments[requirement.model_id] = review(item)
            continue

        citations = [_citation(candidate_map[index]) for index in raw_indexes]
        cited_text = "\n".join(citation["quoted_text"] for citation in citations)
        cited_candidates = [candidate_map[index] for index in raw_indexes]
        guarded_status, guard_reason = _assessment_status_guard(
            requirement.text, cited_candidates, data["status"]
        )
        if guard_reason and _REVIEWER_PROCESS_RE.search(requirement.text):
            assessments[requirement.model_id] = _review_assessment(
                requirement.text, "reviewer_instruction", guard_reason,
                policy_citations, _risk_category(requirement.text),
            )
            continue
        status = guarded_status
        category = _risk_category(requirement.text)
        severity, risk_explanation = _severity_rubric(status, category, cited_text)
        status_explanations = {
            "COMPLIANT": "No gap identified in the cited evidence.",
            "PARTIAL": "Cited evidence supports only part of the requirement.",
            "NON_COMPLIANT": "Cited evidence indicates a compliance gap.",
            "NEEDS_REVIEW": "Cited evidence is insufficient for a reliable assessment.",
        }
        status_actions = {
            "COMPLIANT": "Maintain the documented control.",
            "PARTIAL": "Review the remaining requirement against the full contract.",
            "NON_COMPLIANT": "Review and remediate the cited contract gap.",
            "NEEDS_REVIEW": "Review the cited contract evidence manually.",
        }
        explanation = guard_reason or data.get("explanation", "").strip() or status_explanations[status]
        assessments[requirement.model_id] = FindingAssessment(
            status=status, risk_category=category, severity=severity,
            risk_explanation=risk_explanation,
            contract_commitment=data.get("contract_commitment", "").strip(),
            matching_elements=data.get("matching_elements", "").strip(),
            gap_summary=guard_reason or data.get("gap_summary", "").strip() or status_explanations[status],
            explanation=explanation,
            recommended_action=(
                "Review the cited contract language against the policy requirement."
                if guard_reason else data.get("recommended_action", "").strip() or status_actions[status]
            ),
            confidence=confidence, method="llm", policy_citations=policy_citations,
            contract_citations=citations,
        )
    logger.info(
        "Contract assessment response validated result_count=%s needs_review_count=%s "
        "cited_result_count=%s complete_detail_count=%s",
        len(assessments),
        sum(1 for item in assessments.values() if item.status == "NEEDS_REVIEW"),
        sum(1 for item in assessments.values() if item.contract_citations),
        sum(1 for item in assessments.values() if item.contract_commitment and item.matching_elements
            and item.gap_summary and item.explanation and item.recommended_action),
    )
    return assessments


def _focused_contract_candidate(
    requirement: ExtractedRequirement,
    candidate: RetrievalResult,
) -> RetrievalResult:
    """Send and cite a contiguous, exact relevant passage from a retrieved chunk."""
    source_quotes = [source.quote for source in requirement.sources[:2]]
    expanded = _expanded_fts_query(requirement.text, source_quotes)
    stopwords = {
        "the", "and", "for", "with", "from", "that", "this", "must", "shall", "should",
        "within", "after", "before", "into", "onto", "only", "any", "all", "each", "when",
        "where", "what", "which", "who", "their", "they", "them", "your", "our", "not",
        "data", "content", "information", "organizational", "organization", "vendor",
        "supplier", "customer", "sensitive", "public", "untrusted",
    }
    terms = {
        word for word in re.findall(r"[a-z0-9]+", expanded.casefold())
        if len(word) > 2 and word not in stopwords
    }
    text = candidate.chunk_text
    sentences = _split_source_sentences(text)
    scored: list[tuple[int, int, int]] = []
    for sentence, start, end in sentences:
        words = set(re.findall(r"[a-z0-9]+", sentence.casefold()))
        score = len(words & terms)
        if score:
            scored.append((score, start, end))
    if not scored:
        return candidate

    # Preserve exact source order and include adjacent condition/exception text.
    selected = sorted(scored, key=lambda item: item[1])
    condition_re = re.compile(
        r"\b(?:unless|except|provided that|subject to|only if|however|"
        r"even when|after|before|until|no later than|provided)\b",
        re.IGNORECASE,
    )
    for index, (sentence, start, end) in enumerate(sentences):
        if not condition_re.search(sentence):
            continue
        if any(not (end < chosen_start or start > chosen_end) for _, chosen_start, chosen_end in selected):
            selected.append((1, start, end))
    focused_start = min(item[1] for item in selected)
    focused_end = max(item[2] for item in selected)
    passage = text[focused_start:focused_end]
    if not passage.strip():
        return candidate
    page_start = page_end = None
    if (candidate.start_offset is not None and candidate.end_offset is not None
            and candidate.end_offset - candidate.start_offset == len(text)):
        page_start = candidate.start_offset + focused_start
        page_end = candidate.start_offset + focused_end
    return replace(candidate, chunk_text=passage, start_offset=page_start, end_offset=page_end)


def _deterministic_assessment(
    requirement: ExtractedRequirement,
    candidates: list[RetrievalResult],
    policy_citations: list[dict[str, Any]],
) -> FindingAssessment | None:
    deterministic = _deterministic_notification_check(requirement.text, candidates)
    if deterministic is None:
        return None
    category = _risk_category(requirement.text)
    status = deterministic.verdict
    severity, risk_explanation = _severity_rubric(
        status, category, "\n".join(item.quoted_text for item in deterministic.contract_citations)
    )


    citations = [
        {
            "document_id": item.document_id,
            "chunk_id": item.chunk_id,
            "page_number": item.page_number,
            "quoted_text": item.quoted_text,
            "document_type": item.document_type,
            "start_offset": item.start_offset,
            "end_offset": item.end_offset,
        }
        for item in deterministic.contract_citations
    ]
    return FindingAssessment(
        status=status, risk_category=category, severity=severity,
        risk_explanation=risk_explanation,
        contract_commitment="See the cited contract text for the stated notification period.",
        matching_elements=deterministic.explanation if status == "COMPLIANT" else "",
        gap_summary=(deterministic.explanation if status != "COMPLIANT" else "No numeric notification gap was found."),
        explanation=deterministic.explanation,
        recommended_action=(
            "Confirm the defined incident trigger and timing in the complete contract."
            if status == "COMPLIANT"
            else "Clarify or strengthen the notice period to meet the policy requirement."
        ),
        confidence=deterministic.confidence, method="deterministic",
        policy_citations=policy_citations, contract_citations=citations,
    )


_RETRIEVAL_SYNONYMS = (
    ("incident", ("breach", "security event", "unauthorized access", "compromise")),
    ("notify", ("inform", "report", "notification", "notice")),
    ("encrypt", ("cryptographic", "encrypted", "cipher", "AES", "TLS")),
    ("subcontractor", ("subprocessor", "service provider", "third party")),
    ("delete", ("erase", "destroy", "removal")),
    ("audit", ("assurance", "inspection", "assessment")),
    ("restore", ("recovery", "backup", "business continuity")),
    ("personal data", ("personal information", "PII")),
    ("multi-factor", ("MFA", "two-factor", "strong authentication")),
    ("vulnerability", ("security flaw", "patch", "remediation")),
)


def _expanded_fts_query(requirement: str, source_quotes: list[str]) -> str:
    """Expand lexical retrieval deterministically without another model request."""
    started = perf_counter()
    base = " ".join([requirement, *source_quotes[:2]])
    normalized = base.casefold()
    expansions: list[str] = []
    for trigger, synonyms in _RETRIEVAL_SYNONYMS:
        if trigger in normalized:
            expansions.extend(synonyms)
        if len(expansions) >= 12:
            break
    terms = list(dict.fromkeys([base, *expansions]))
    expanded = " ".join(terms)
    logger.info(
        "Retrieval query expansion completed source_quote_count=%s added_term_count=%s "
        "elapsed_seconds=%.4f method=deterministic",
        min(len(source_quotes), 2), len(terms) - 1, perf_counter() - started,
    )
    return expanded


async def _embed_unique_requirement_queries(
    requirements: list[ExtractedRequirement],
) -> dict[str, np.ndarray]:
    """Embed distinct requirement texts once for reuse across contract filters."""
    queries = list(dict.fromkeys(requirement.text for requirement in requirements))
    if not queries:
        return {}
    started = perf_counter()
    try:
        vectors = np.asarray(await embed_texts_async(queries))
        if (vectors.shape != (len(queries), EXPECTED_DIMS)
                or not np.issubdtype(vectors.dtype, np.number)
                or not np.isfinite(vectors).all()):
            raise RuntimeError(
                f"Requirement embeddings must have shape ({len(queries)}, {EXPECTED_DIMS}) "
                "and contain only finite numeric values."
            )
    except Exception as exc:
        logger.info(
            "Requirement query embedding batch failed unique_query_count=%s error_type=%s elapsed_seconds=%.2f",
            len(queries), type(exc).__name__, perf_counter() - started,
        )
        raise
    vectors = vectors.astype(np.float32, copy=False)
    logger.info(
        "Requirement query embedding batch completed unique_query_count=%s dimensions=%s elapsed_seconds=%.2f",
        len(queries), EXPECTED_DIMS, perf_counter() - started,
    )
    return {query: vectors[index] for index, query in enumerate(queries)}


async def _create_policy_analysis_impl(
    *,
    policy_document_id: UUID,
    contract_document_ids: list[UUID],
    top_k: int,
    session: AsyncSession,
    llm_provider: LLMProvider | None = None,
    batch_id: UUID | None = None,
    batch_is_precreated: bool = False,
) -> UUID:
    started = perf_counter()
    settings = get_settings()
    provider = llm_provider or get_llm_provider()
    contract_document_ids = list(dict.fromkeys(contract_document_ids))
    if not contract_document_ids:
        raise PolicyAnalysisError("Select at least one vendor contract.")

    documents = (await session.execute(
        select(Document).where(Document.id.in_([policy_document_id, *contract_document_ids]))
    )).scalars().all()
    document_map = {document.id: document for document in documents}
    policy_document = document_map.get(policy_document_id)
    if policy_document is None:
        raise PolicyAnalysisError("Policy document was not found.", status_code=404)
    if policy_document.doc_type != DocumentType.policy:
        raise PolicyAnalysisError("Selected policy document is not a policy.")
    if any(document_id not in document_map for document_id in contract_document_ids):
        raise PolicyAnalysisError("One or more selected vendor contracts were not found.", status_code=404)
    if any(document_map[document_id].doc_type != DocumentType.vendor_contract for document_id in contract_document_ids):
        raise PolicyAnalysisError("Every selected vendor document must be a vendor contract.")

    policy_chunks = (await session.execute(
        select(PolicyChunk)
        .where(PolicyChunk.document_id == policy_document_id)
        .order_by(PolicyChunk.page_number, PolicyChunk.chunk_index)
    )).scalars().all()
    if not policy_chunks:
        raise PolicyAnalysisError(
            "The selected policy has no processed chunks. Prepare the policy document before analyzing it.",
            status_code=409,
        )

    # The reads above opened an implicit transaction. End this read-only unit of
    # work before slow provider calls so the database connection is not left idle
    # while policy extraction runs. expire_on_commit=False keeps these ORM values
    # available; all analysis writes begin below in a fresh transaction.
    await session.commit()

    extraction_started = perf_counter()
    try:
        requirements = await _extract_policy_requirements(policy_chunks, policy_document_id, provider)
    except Exception as exc:
        logger.info(
            "Policy extraction stage finished outcome=error error_type=%s elapsed_seconds=%.2f",
            type(exc).__name__, perf_counter() - extraction_started,
        )
        raise
    logger.info(
        "Policy extraction stage finished outcome=success requirement_count=%s elapsed_seconds=%.2f",
        len(requirements), perf_counter() - extraction_started,
    )
    logger.info(
        "Policy analysis evidence assessment started requirement_count=%s contract_count=%s elapsed_seconds=%.2f",
        len(requirements),
        len(contract_document_ids),
        perf_counter() - started,
    )
    query_embeddings: dict[str, np.ndarray] = {}
    query_embedding_error: Exception | None = None
    try:
        query_embeddings = await _embed_unique_requirement_queries(requirements)
    except Exception as exc:
        # Keep the established per-vendor failure and persistence behavior.
        query_embedding_error = exc
    if not batch_is_precreated:
        batch = AnalysisBatch(
            id=batch_id or uuid4(),
            policy_document_id=policy_document_id,
            status="running",
            created_at=datetime.now(timezone.utc),
        )
        session.add(batch)
        await session.flush()
    else:
        batch = await session.get(AnalysisBatch, batch_id)
        if batch is None or batch.policy_document_id != policy_document_id or batch.status != "running":
            raise PolicyAnalysisError("The queued analysis batch is unavailable.", status_code=409)

    for requirement in requirements:
        record = PolicyRequirement(
            id=requirement.model_id,
            document_id=policy_document_id,
            title=requirement.text[:300],
            description=requirement.text,
            source_chunk_id=requirement.sources[0].chunk.id,
        )
        session.add(record)
    await session.flush()

    failed_runs = 0
    llm_failed_assessments = 0
    total_assessments = 0
    for vendor_index, contract_id in enumerate(contract_document_ids, start=1):
        vendor_started = perf_counter()
        run = AnalysisRun(
            id=uuid4(),
            batch_id=batch.id,
            contract_document_id=contract_id,
            policy_document_id=policy_document_id,
            status=AnalysisStatus.running,
            llm_model=getattr(provider, "model_name", settings.llm_model),
            started_at=datetime.now(timezone.utc),
        )
        session.add(run)
        await session.flush()
        vendor_transaction = session.begin_nested()
        vendor_transaction_started = False
        try:
            # AsyncSession.begin_nested() returns an unstarted transaction
            # wrapper. Start the savepoint before any vendor work uses it.
            await vendor_transaction.start()
            vendor_transaction_started = True
            if query_embedding_error is not None:
                raise query_embedding_error
            assessment_inputs: list[tuple[ExtractedRequirement, list[RetrievalResult], list[dict[str, Any]]]] = []
            assessments: dict[UUID, FindingAssessment] = {}
            assessment_started = perf_counter()
            retrieval_started = perf_counter()
            coverage_checked = False
            for requirement_index, requirement in enumerate(requirements, start=1):
                requirement_started = perf_counter()
                policy_citations = [
                    {
                        "document_id": policy_document_id,
                        "chunk_id": source.chunk.id,
                        "page_number": source.chunk.page_number,
                        "quoted_text": source.quote,
                        "document_type": DocumentType.policy.value,
                        "start_offset": source.start_offset,
                        "end_offset": source.end_offset,
                    }
                    for source in requirement.sources
                ]
                candidates = await hybrid_search(
                    query=requirement.text,
                    session=session,
                    top_k=top_k,
                    doc_type_filter=DocumentType.vendor_contract.value,
                    embedder=None,
                    document_id_filter=contract_id,
                    query_embedding=query_embeddings[requirement.text],
                    validate_document_coverage=not coverage_checked,
                    fts_query=_expanded_fts_query(
                        requirement.text, [source.quote for source in requirement.sources]
                    ),
                )
                coverage_checked = True
                candidates = [item for item in candidates if item.document_id == contract_id]
                logger.info(
                    "Evidence retrieval completed vendor_index=%s requirement_index=%s "
                    "candidate_count=%s candidate_pages=%s candidate_chars=%s elapsed_seconds=%.2f",
                    vendor_index,
                    requirement_index,
                    len(candidates),
                    [item.page_number for item in candidates],
                    sum(len(item.chunk_text) for item in candidates),
                    perf_counter() - requirement_started,
                )

                if not candidates:
                    assessments[requirement.model_id] = _review_assessment(
                        requirement.text,
                        "retrieval_no_evidence",
                        "No relevant contract excerpts were retrieved. This does not establish that the full contract lacks the clause.",
                        policy_citations,
                        _risk_category(requirement.text),
                    )
                else:
                    deterministic_assessment = _deterministic_assessment(
                        requirement, candidates, policy_citations
                    )
                    if deterministic_assessment is not None:
                        assessments[requirement.model_id] = deterministic_assessment
                    else:
                        assessment_inputs.append((requirement, candidates, policy_citations))

            logger.info(
                "Contract evidence retrieval completed vendor_index=%s query_count=%s "
                "execution=sequential elapsed_seconds=%.2f",
                vendor_index, len(requirements), perf_counter() - retrieval_started,
            )

            contract_assessment_started = perf_counter()
            llm_assessments = await _llm_assessments_batch(assessment_inputs, provider)
            assessments.update(llm_assessments)
            if len(assessments) != len(requirements):
                raise PolicyAnalysisError(
                    "The assessment stage did not return a result for every policy requirement.",
                    status_code=502,
                )
            status_counts = {
                status: sum(1 for assessment in assessments.values() if assessment.status == status)
                for status in ("COMPLIANT", "PARTIAL", "NON_COMPLIANT", "NEEDS_REVIEW")
            }
            logger.info(
                "Contract assessment completed vendor_index=%s requirement_count=%s llm_assessment_count=%s elapsed_seconds=%.2f",
                vendor_index, len(requirements), len(assessment_inputs),
                perf_counter() - contract_assessment_started,
            )
            logger.info(
                "Assessment coverage validated vendor_index=%s requirement_count=%s status_counts=%s",
                vendor_index, len(assessments), status_counts,
            )
            failed_assessment_count = sum(
                assessment.method in {"llm_error", "llm_invalid"}
                for assessment in assessments.values()
            )
            llm_failed_assessments += failed_assessment_count
            total_assessments += len(assessments)

            persistence_started = perf_counter()
            findings_to_save: list[Finding] = []
            evidence_to_save: list[dict[str, Any]] = []
            for requirement in requirements:
                assessment = assessments[requirement.model_id]

                finding = Finding(
                    id=uuid4(),
                    analysis_run_id=run.id,
                    policy_requirement_id=requirement.model_id,
                    severity=_severity_enum(assessment.severity),
                    requirement_text=requirement.text,
                    compliance_status=assessment.status,
                    risk_category=assessment.risk_category,
                    risk_explanation=assessment.risk_explanation,
                    contract_commitment=assessment.contract_commitment,
                    matching_elements=assessment.matching_elements,
                    gap_summary=assessment.gap_summary,
                    recommended_action=assessment.recommended_action,
                    confidence=assessment.confidence,
                    evaluation_method=assessment.method,
                    summary=f"{assessment.status}: {requirement.text[:180]}",
                    explanation=assessment.explanation,
                )
                findings_to_save.append(finding)

                for citation in assessment.policy_citations + assessment.contract_citations:
                    evidence_to_save.append({
                        "finding_id": finding.id,
                        "document_id": citation["document_id"],
                        "chunk_id": citation["chunk_id"],
                        "page_number": citation["page_number"],
                        "passage_text": citation["quoted_text"],
                        "start_offset": citation.get("start_offset"),
                        "end_offset": citation.get("end_offset"),
                    })
            validated_evidence = await validate_evidence_mappings(session, evidence_to_save)
            session.add_all(findings_to_save)
            session.add_all([EvidenceLink(**item) for item in validated_evidence])
            await session.flush()
            logger.info(
                "Analysis report persistence completed finding_count=%s evidence_link_count=%s "
                "elapsed_seconds=%.2f",
                len(findings_to_save), len(evidence_to_save), perf_counter() - persistence_started,
            )
            if failed_assessment_count == len(assessments) and assessments:
                run.status = AnalysisStatus.failed
                run.error_message = (
                    f"All {failed_assessment_count} requirement assessments failed or returned invalid responses. "
                    "Saved findings remain available for review."
                )
                failed_runs += 1
            else:
                run.status = AnalysisStatus.completed
                if failed_assessment_count:
                    run.error_message = (
                        f"{failed_assessment_count} of {len(assessments)} requirement assessments failed or returned invalid responses."
                    )
            if not vendor_transaction.is_active:
                raise RuntimeError("Vendor savepoint became inactive before commit.")
            await vendor_transaction.commit()
            vendor_transaction_started = False
        except Exception as exc:
            if vendor_transaction_started:
                await _rollback_vendor_savepoint(vendor_transaction, exc)
                vendor_transaction_started = False
            failed_runs += 1
            run.status = AnalysisStatus.failed
            run.error_message = f"Vendor analysis failed ({type(exc).__name__})."
            logger.warning(
                "Policy analysis vendor failed vendor_index=%s error_type=%s",
                vendor_index,
                type(exc).__name__,
            )
        run.completed_at = datetime.now(timezone.utc)
        await session.flush()
        logger.info(
            "Policy analysis vendor finished vendor_index=%s status=%s elapsed_seconds=%.2f",
            vendor_index,
            run.status.value,
            perf_counter() - vendor_started,
        )

    if failed_runs == len(contract_document_ids):
        batch.status = "failed"
    elif failed_runs or llm_failed_assessments:
        batch.status = "partial"
    else:
        batch.status = "completed"
    if llm_failed_assessments:
        batch.error_message = (
            f"{llm_failed_assessments} of {total_assessments} requirement assessments failed or returned invalid responses. "
            "Successful and deterministic findings were retained; failed assessments are marked for review."
        )
    elif batch.status == "failed" and not batch.error_message:
        batch.error_message = "All selected vendor runs failed. Any persisted findings remain available for review."
    elif batch.status == "partial" and failed_runs and not batch.error_message:
        batch.error_message = (
            f"{failed_runs} of {len(contract_document_ids)} vendor runs failed. "
            "Findings from successful runs remain available."
        )
    batch.completed_at = datetime.now(timezone.utc)
    await session.flush()
    logger.info(
        "Policy analysis batch processing finished status=%s vendor_count=%s requirement_count=%s elapsed_seconds=%.2f",
        batch.status,
        len(contract_document_ids),
        len(requirements),
        perf_counter() - started,
    )
    return batch.id


async def create_policy_analysis(
    *,
    policy_document_id: UUID,
    contract_document_ids: list[UUID],
    top_k: int,
    session: AsyncSession,
    llm_provider: LLMProvider | None = None,
    batch_id: UUID | None = None,
) -> UUID:
    """Run analysis with one shared provider deadline and correlation ID."""
    settings = get_settings()
    correlation_id = batch_id or uuid4()
    with provider_analysis_context(
        correlation_id, settings.llm_provider_stage_deadline_seconds
    ):
        return await _create_policy_analysis_impl(
            policy_document_id=policy_document_id,
            contract_document_ids=contract_document_ids,
            top_k=top_k,
            session=session,
            llm_provider=llm_provider,
            batch_id=correlation_id,
            batch_is_precreated=batch_id is not None,
        )


def _batch_counts(runs: list[AnalysisRun]) -> dict[str, int]:
    findings = [finding for run in runs for finding in run.findings]
    return {
        "compliant": sum(item.compliance_status == "COMPLIANT" for item in findings),
        "partial": sum(item.compliance_status == "PARTIAL" for item in findings),
        "needs_review": sum(item.compliance_status == "NEEDS_REVIEW" for item in findings),
        "non_compliant": sum(item.compliance_status == "NON_COMPLIANT" for item in findings),
        "critical": sum(item.severity == FindingSeverity.critical for item in findings),
        "high": sum(item.severity == FindingSeverity.high for item in findings),
        "medium": sum(item.severity == FindingSeverity.medium for item in findings),
        "low": sum(item.severity == FindingSeverity.low for item in findings),
        "unassessed": sum(item.severity == FindingSeverity.unassessed for item in findings),
    }


def _compute_batch_summary(runs: list[AnalysisRun]) -> dict[str, Any]:
    findings = [finding for run in runs for finding in run.findings]
    total_findings = len(findings)

    if total_findings == 0:
        return {
            "overall_policy_coverage_percent": 0.0,
            "vendor_compliance_matrix": {},
            "risk_severity_distribution": {"critical": 0, "high": 0, "medium": 0, "low": 0, "unassessed": 0},
            "total_requirements": 0,
            "requirements_with_findings": 0,
        }

    requirement_ids = set(finding.policy_requirement_id for finding in findings)
    total_requirements = len(requirement_ids)
    requirements_with_findings = len([f for f in findings if f.compliance_status in {"COMPLIANT", "PARTIAL", "NON_COMPLIANT", "NEEDS_REVIEW"}])

    overall_policy_coverage_percent = round(
        (requirements_with_findings / total_requirements * 100) if total_requirements > 0 else 0.0,
        2
    )

    vendor_compliance_matrix = {}
    for run in runs:
        vendor_findings = run.findings
        if not vendor_findings:
            vendor_compliance_matrix[str(run.contract_document_id)] = {
                "vendor_document_id": str(run.contract_document_id),
                "compliant_count": 0,
                "partial_count": 0,
                "needs_review_count": 0,
                "non_compliant_count": 0,
                "total_findings": 0,
                "coverage_percent": 0.0,
            }
            continue
        compliant_count = sum(f.compliance_status == "COMPLIANT" for f in vendor_findings)
        partial_count = sum(f.compliance_status == "PARTIAL" for f in vendor_findings)
        needs_review_count = sum(f.compliance_status == "NEEDS_REVIEW" for f in vendor_findings)
        non_compliant_count = sum(f.compliance_status == "NON_COMPLIANT" for f in vendor_findings)
        total_vendor_findings = len(vendor_findings)
        coverage_percent = round(
            (compliant_count + partial_count + non_compliant_count + needs_review_count) / total_vendor_findings * 100 if total_vendor_findings > 0 else 0.0,
            2
        )
        vendor_compliance_matrix[str(run.contract_document_id)] = {
            "vendor_document_id": str(run.contract_document_id),
            "compliant_count": compliant_count,
            "partial_count": partial_count,
            "needs_review_count": needs_review_count,
            "non_compliant_count": non_compliant_count,
            "total_findings": total_vendor_findings,
            "coverage_percent": coverage_percent,
        }

    risk_severity_distribution = {
        "critical": sum(f.severity == FindingSeverity.critical for f in findings),
        "high": sum(f.severity == FindingSeverity.high for f in findings),
        "medium": sum(f.severity == FindingSeverity.medium for f in findings),
        "low": sum(f.severity == FindingSeverity.low for f in findings),
        "unassessed": sum(f.severity == FindingSeverity.unassessed for f in findings),
    }

    return {
        "overall_policy_coverage_percent": overall_policy_coverage_percent,
        "vendor_compliance_matrix": vendor_compliance_matrix,
        "risk_severity_distribution": risk_severity_distribution,
        "total_requirements": total_requirements,
        "requirements_with_findings": requirements_with_findings,
    }


def _batch_status(batch: AnalysisBatch) -> str:
    if batch.status in {"running", "completed", "partial", "failed"}:
        return batch.status
    return "failed"


async def _load_batch(session: AsyncSession, analysis_id: UUID) -> AnalysisBatch | None:
    return (await session.execute(
        select(AnalysisBatch)
        .options(
            selectinload(AnalysisBatch.runs)
            .selectinload(AnalysisRun.findings)
            .selectinload(Finding.evidence_links)
        )
        .where(AnalysisBatch.id == analysis_id)
    )).scalar_one_or_none()


def _serialize_finding(finding: Finding, documents: dict[UUID, Document]) -> dict[str, Any]:
    evidence = sorted(
        finding.evidence_links,
        key=lambda item: (item.document_id.hex, item.page_number, item.chunk_id.hex if item.chunk_id else ""),
    )
    policy_citations: list[dict[str, Any]] = []
    contract_citations: list[dict[str, Any]] = []
    seen: set[tuple[UUID, UUID | None, int, str]] = set()
    for item in evidence:
        citation_key = (item.document_id, item.chunk_id, item.page_number, item.passage_text)
        if citation_key in seen:
            continue
        seen.add(citation_key)
        document = documents.get(item.document_id)
        citation = {
            "document_id": item.document_id,
            "chunk_id": item.chunk_id,
            "page_number": item.page_number,
            "quoted_text": item.passage_text,
            "start_offset": item.start_offset,
            "end_offset": item.end_offset,
            "mapping_status": item.mapping_status or "UNAVAILABLE",
            "document_type": document.doc_type.value if document else "unknown",
            "document_name": document.name if document else None,
        }
        if document and document.doc_type == DocumentType.policy:
            policy_citations.append(citation)
        elif document and document.doc_type == DocumentType.vendor_contract:
            contract_citations.append(citation)

    return {
        "finding_id": finding.id,
        "policy_requirement_id": finding.policy_requirement_id,
        "requirement_text": finding.requirement_text,
        "compliance_status": finding.compliance_status,
        "risk_category": finding.risk_category,
        "severity": finding.severity.value.upper(),
        "risk_explanation": finding.risk_explanation,
        "contract_commitment": finding.contract_commitment,
        "matching_elements": finding.matching_elements,
        "gap_summary": finding.gap_summary,
        "explanation": finding.explanation,
        "recommended_action": finding.recommended_action,
        "confidence": finding.confidence,
        "method": finding.evaluation_method,
        "policy_citations": policy_citations,
        "contract_citations": contract_citations,
    }


async def get_policy_analysis_detail(
    session: AsyncSession,
    analysis_id: UUID,
) -> dict[str, Any] | None:
    batch = await _load_batch(session, analysis_id)
    if batch is None:
        return None

    related_ids = {batch.policy_document_id}
    related_ids.update(run.contract_document_id for run in batch.runs)
    documents = (await session.execute(
        select(Document).where(Document.id.in_(related_ids))
    )).scalars().all()
    document_map = {document.id: document for document in documents}
    policy = document_map.get(batch.policy_document_id)

    vendors: list[dict[str, Any]] = []
    for run in sorted(batch.runs, key=lambda item: document_map.get(item.contract_document_id).name.casefold() if document_map.get(item.contract_document_id) else str(item.contract_document_id)):
        contract = document_map.get(run.contract_document_id)
        vendors.append({
            "analysis_run_id": run.id,
            "contract_document_id": run.contract_document_id,
            "contract_name": contract.name if contract else "Document unavailable",
            "status": "completed" if run.status == AnalysisStatus.completed else "failed",
            "error_message": run.error_message,
            "findings": [
                _serialize_finding(finding, document_map)
                for finding in sorted(run.findings, key=lambda item: (item.requirement_text.casefold(), str(item.id)))
            ],
        })

    counts = _batch_counts(batch.runs)
    summary = _compute_batch_summary(batch.runs)
    return {
        "analysis_id": batch.id,
        "policy_document_id": batch.policy_document_id,
        "policy_name": policy.name if policy else "Document unavailable",
        "created_at": batch.created_at,
        "status": _batch_status(batch),
        "error_message": batch.error_message,
        "vendor_count": len(batch.runs),
        "finding_count": sum(len(vendor["findings"]) for vendor in vendors),
        "counts": counts,
        "summary": summary,
        "vendors": vendors,
    }


async def list_policy_analyses(
    session: AsyncSession,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    batches = (await session.execute(
        select(AnalysisBatch)
        .options(selectinload(AnalysisBatch.runs).selectinload(AnalysisRun.findings))
        .order_by(AnalysisBatch.created_at.desc())
        .limit(limit)
    )).scalars().all()
    if not batches:
        return []

    related_ids = {batch.policy_document_id for batch in batches}
    related_ids.update(run.contract_document_id for batch in batches for run in batch.runs)
    documents = (await session.execute(
        select(Document).where(Document.id.in_(related_ids))
    )).scalars().all()
    document_map = {document.id: document for document in documents}
    return [
        {
            "analysis_id": batch.id,
            "policy_document_id": batch.policy_document_id,
            "policy_name": document_map[batch.policy_document_id].name if batch.policy_document_id in document_map else "Document unavailable",
            "created_at": batch.created_at,
            "status": _batch_status(batch),
            "error_message": batch.error_message,
            "vendor_count": len(batch.runs),
            "finding_count": sum(len(run.findings) for run in batch.runs),
            "counts": _batch_counts(batch.runs),
            "summary": _compute_batch_summary(batch.runs),
        }
        for batch in batches
    ]
