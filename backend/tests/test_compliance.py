"""
Tests for Phase 5: Compliance Evaluation.

Parts:
  1  — _extract_hours: numeric duration parsing
  2  — _deterministic_check: 24h vs 72h and compliant cases
  3  — _llm_evaluate: structured LLM output parsing, citation validation
  4  — evaluate_compliance: end-to-end orchestration with mocked DB + LLM
  5  — POST /api/analyses route: HTTP-level tests

No live database or LLM API calls are made.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import httpx
from httpx import ASGITransport, AsyncClient

import os
os.environ.pop("DATABASE_URL", None)
os.environ.pop("LLM_API_KEY", None)

from app.core.config import get_settings
get_settings.cache_clear()

from app.main import app
from app.db.session import get_session
from app.services.compliance import (
    ComplianceResult, Verdict, Citation, evaluate_compliance,
    _extract_hours, _deterministic_check, _llm_evaluate,
)
from app.services.llm_provider import LLMError, OpenAICompatibleProvider
from app.services.retrieval import RetrievalResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    chunk_id=None,
    document_id=None,
    doc_type="vendor_contract",
    page=2,
    chunk_index=0,
    text="sample clause text",
    rrf_score=0.02,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        document_name="contract.pdf",
        document_type=doc_type,
        page_number=page,
        chunk_index=chunk_index,
        chunk_text=text,
        rrf_score=rrf_score,
        semantic_rank=1,
        fts_rank=1,
        cosine_distance=0.15,
    )


def _configure_evidence_validation(session, hits):
    """Mock the canonical page/chunk reads performed before evidence persistence."""
    from app.db.models import DocumentPage, PolicyChunk

    pages_by_source = {}
    chunks = []
    for hit in hits:
        key = (hit.document_id, hit.page_number)
        if key not in pages_by_source:
            page = MagicMock(spec=DocumentPage)
            page.id = uuid.uuid4()
            page.document_id = hit.document_id
            page.page_number = hit.page_number
            page.raw_text = hit.chunk_text
            pages_by_source[key] = page

        chunk = MagicMock(spec=PolicyChunk)
        chunk.id = hit.chunk_id
        chunk.document_id = hit.document_id
        chunk.page_number = hit.page_number
        chunk.chunk_text = hit.chunk_text
        chunk.start_offset = 0
        chunk.end_offset = len(hit.chunk_text)
        chunks.append(chunk)

    def query_result(rows):
        result = MagicMock()
        result.scalars.return_value.all.return_value = rows
        return result

    session.execute = AsyncMock(side_effect=[
        query_result(list(pages_by_source.values())),
        query_result(chunks),
    ])
    # AsyncSession.add_all is synchronous; using AsyncMock creates unawaited coroutines.
    session.add_all = MagicMock()


# ===========================================================================
# Part 1 — _extract_hours
# ===========================================================================

def test_extract_hours_digit():
    assert _extract_hours("notify within 24 hours") == [24.0]

def test_extract_hours_digit_plural():
    assert _extract_hours("within 72 hours of confirmation") == [72.0]

def test_extract_hours_word_seventy_two():
    result = _extract_hours("seventy-two (72) hours of the incident")
    assert 72.0 in result

def test_extract_hours_word_twenty_four():
    result = _extract_hours("twenty-four hours after detection")
    assert 24.0 in result

def test_extract_hours_multiple():
    result = _extract_hours("24 hours for initial report, 72 hours for full report")
    assert 24.0 in result
    assert 72.0 in result

def test_extract_hours_no_match():
    assert _extract_hours("the vendor shall notify the customer") == []

def test_extract_hours_hr_abbreviation():
    result = _extract_hours("within 48 hrs of the event")
    assert 48.0 in result


# ===========================================================================
# Part 2 — _deterministic_check
# ===========================================================================

POLICY_24H = "The vendor must notify the customer within 24 hours of a security incident."
POLICY_72H = "Notify within 72 hours."
CONTRACT_72H_TEXT = (
    "Vendor shall notify Customer within seventy-two (72) hours of "
    "confirmation of the incident."
)
CONTRACT_24H_TEXT = "Vendor shall notify within 24 hours of detection."


def test_deterministic_non_compliant_72h_vs_24h():
    chunks = [_make_result(text=CONTRACT_72H_TEXT)]
    result = _deterministic_check(POLICY_24H, chunks)
    assert result is not None
    assert result.verdict == Verdict.NON_COMPLIANT
    assert result.method == "deterministic"
    assert result.confidence >= 0.9
    assert len(result.contract_citations) >= 1


def test_deterministic_compliant_24h_contract_vs_24h_policy():
    chunks = [_make_result(text=CONTRACT_24H_TEXT)]
    result = _deterministic_check(POLICY_24H, chunks)
    assert result is not None
    assert result.verdict == Verdict.COMPLIANT
    assert result.method == "deterministic"


def test_deterministic_compliant_stricter_contract():
    """Contract requires 12h, policy requires 24h → COMPLIANT."""
    chunks = [_make_result(text="Vendor must notify within 12 hours.")]
    result = _deterministic_check(POLICY_24H, chunks)
    assert result is not None
    assert result.verdict == Verdict.COMPLIANT


def test_deterministic_returns_none_no_policy_hours():
    """No numeric hours in policy → deterministic path skipped."""
    result = _deterministic_check(
        "Vendor must notify the customer promptly.",
        [_make_result(text=CONTRACT_72H_TEXT)],
    )
    assert result is None


def test_deterministic_returns_none_no_contract_hours():
    """Policy has hours but contract text has no hours → skip to LLM."""
    result = _deterministic_check(
        POLICY_24H,
        [_make_result(text="Vendor shall provide timely notification.")],
    )
    assert result is None


def test_deterministic_returns_none_empty_evidence():
    result = _deterministic_check(POLICY_24H, [])
    assert result is None


def test_deterministic_72h_policy_vs_48h_contract_compliant():
    """Policy limit is 72h, contract says 48h → COMPLIANT (stricter)."""
    chunks = [_make_result(text="Vendor shall notify within 48 hours.")]
    result = _deterministic_check(POLICY_72H, chunks)
    assert result is not None
    assert result.verdict == Verdict.COMPLIANT


def test_deterministic_summary_contains_hours():
    """Summary must mention the hour values for clarity."""
    chunks = [_make_result(text=CONTRACT_72H_TEXT)]
    result = _deterministic_check(POLICY_24H, chunks)
    assert result is not None
    assert "72" in result.summary or "24" in result.summary


# ===========================================================================
# Part 3 — _llm_evaluate (mocked LLM)
# ===========================================================================

def _fake_provider(response: str):
    from app.services.llm_provider import LLMProvider

    class _Fake(LLMProvider):
        async def chat(self, system_prompt, user_message):
            return response

    return _Fake()


def _fake_error_provider():
    from app.services.llm_provider import LLMProvider, LLMError

    class _Err(LLMProvider):
        async def chat(self, system_prompt, user_message):
            raise LLMError("API timeout")

    return _Err()


async def _provider_response(payload, status_code=200, headers=None, raw_text=None):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    response.headers = headers or {}
    if raw_text is not None:
        response.json.side_effect = ValueError("not JSON")
        response.text = raw_text

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            return response

    provider = OpenAICompatibleProvider(
        base_url="https://llm.example.test/v1",
        api_key="test-key",
        model="test-model",
        temperature=0,
        max_tokens=100,
    )
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_FakeClient()):
        return await provider.chat("system", "user")


def _run_immediate(coroutine):
    """Run mocked async code that completes without waiting on a real event loop."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("The mocked provider coroutine unexpectedly suspended.")


def test_legacy_compliance_scopes_retrieval_before_top_k(monkeypatch):
    """Both retrieval calls constrain SQL ranking to their selected document."""
    import app.services.compliance as compliance

    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    calls = []

    async def fake_search(**kwargs):
        calls.append(kwargs)
        return []

    async def fake_persist(*args, **kwargs):
        return MagicMock()

    monkeypatch.setattr(compliance, "hybrid_search", fake_search)
    monkeypatch.setattr(compliance, "_persist_finding", fake_persist)
    monkeypatch.setattr(
        compliance,
        "_deterministic_check",
        lambda *_: ComplianceResult(
            verdict=Verdict.NEEDS_REVIEW,
            summary="No evidence.",
            explanation="No evidence was retrieved.",
            confidence=0.0,
            policy_citations=[],
            contract_citations=[],
            method="no_evidence",
        ),
    )
    session = MagicMock()
    session.flush = AsyncMock()

    _run_immediate(evaluate_compliance(
        policy_document_id=policy_id,
        contract_document_id=contract_id,
        requirement_text="A sample policy requirement",
        session=session,
        top_k=3,
    ))

    assert [call["document_id_filter"] for call in calls] == [policy_id, contract_id]
    assert [call["top_k"] for call in calls] == [3, 3]


GOOD_CHUNK_ID = str(uuid.uuid4())
GOOD_CONTRACT_CHUNK = _make_result(chunk_id=uuid.UUID(GOOD_CHUNK_ID), text=CONTRACT_72H_TEXT)


@pytest.mark.asyncio
async def test_openai_compatible_provider_reads_assistant_content():
    assert await _provider_response({
        "choices": [{"message": {"content": "valid response"}}],
    }) == "valid response"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {},
    {"choices": []},
    {"choices": [{"message": None}]},
    {"choices": [{"message": {"content": None}}]},
])
async def test_openai_compatible_provider_rejects_missing_response_fields(payload):
    with pytest.raises(LLMError):
        await _provider_response(payload)


def test_openai_compatible_provider_reports_reasoning_only_truncation(caplog):
    payload = {
        "model": "liquid/lfm-2.5-2.6b:free",
        "provider": "Liquid",
        "choices": [{
            "finish_reason": "length",
            "message": {
                "content": None,
                "reasoning": "private reasoning text",
                "reasoning_details": [],
            },
        }],
    }

    caplog.set_level("INFO", logger="app.services.llm_provider")
    with pytest.raises(LLMError, match="finish_reason=length.*request output budget") as error:
        _run_immediate(_provider_response(payload))

    assert error.value.category == "output_truncated"
    assert error.value.http_status == 200
    assert error.value.finish_reason == "length"
    assert "http_status=200" in caplog.text
    assert "finish_reason=length" in caplog.text
    assert "content_present=True" in caplog.text
    assert "content_type=NoneType" in caplog.text
    assert "reasoning_present=True" in caplog.text
    assert "private reasoning text" not in caplog.text


def test_openai_compatible_provider_returns_string_compatible_completion_metadata():
    response = _run_immediate(_provider_response({
        "model": "test-model",
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": "safe result"},
        }],
    }))

    assert isinstance(response, str)
    assert response == "safe result"
    assert response.http_status == 200
    assert response.finish_reason == "stop"


def test_openai_compatible_provider_sanitizes_unrecognized_finish_reason(caplog):
    caplog.set_level("INFO", logger="app.services.llm_provider")
    response = _run_immediate(_provider_response({
        "choices": [{
            "finish_reason": {"private": "response contents"},
            "message": {"content": "safe result"},
        }],
    }))

    assert response.finish_reason == "present_unrecognized"
    assert "finish_reason=present_unrecognized" in caplog.text
    assert "response contents" not in caplog.text


def test_openai_compatible_provider_logs_error_metadata_and_body(caplog):
    caplog.set_level("INFO", logger="app.services.llm_provider")

    with pytest.raises(LLMError, match="HTTP 429") as error:
        _run_immediate(_provider_response(
            {"error": {"message": "sensitive provider detail"}},
            status_code=429,
        ))

    assert "http_status=429" in caplog.text
    assert "error_object_exists=True" in caplog.text
    assert "category=rate_limit_or_quota" in caplog.text
    assert error.value.category == "rate_limit_or_quota"
    assert error.value.http_status == 429
    assert 'body={"error":{"message":"[REDACTED]"}}' in caplog.text
    assert "sensitive provider detail" not in caplog.text


def test_provider_logs_only_allowlisted_rate_limit_headers(caplog):
    caplog.set_level("INFO", logger="app.services.llm_provider")
    with pytest.raises(LLMError):
        _run_immediate(_provider_response(
            {"error": {"message": "private provider response"}},
            status_code=429,
            headers={
                "retry-after": "7",
                "x-ratelimit-limit-requests": "30",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "12s",
                "x-ratelimit-remaining-output-tokens": "849",
                "set-cookie": "private-cookie-value",
                "x-internal-debug": "private-header-value",
            },
        ))

    assert "LLM rate-limit response headers http_status=429" in caplog.text
    assert "retry_after': '7'" in caplog.text
    assert "remaining_requests': '0'" in caplog.text
    assert "reset_requests': '12s'" in caplog.text
    assert "x_ratelimit_remaining_output_tokens': '849'" in caplog.text
    assert 'body={"error":{"message":"[REDACTED]"}}' in caplog.text
    assert "private provider response" not in caplog.text
    assert "private-cookie-value" not in caplog.text
    assert "private-header-value" not in caplog.text


def test_provider_logs_sanitized_json_http_error_body_and_rate_headers(caplog):
    caplog.set_level("WARNING", logger="app.services.llm_provider")
    with pytest.raises(LLMError):
        _run_immediate(_provider_response(
            {
                "error": {"message": "quota unavailable"},
                "prompt": "user",
                "api_key": "test-key",
            },
            status_code=429,
            headers={
                "Retry-After": "8",
                "X-RateLimit-Remaining-Tokens": "849",
            },
        ))

    assert 'body={"error":{"message":"[REDACTED]"},"prompt":"[REDACTED]","api_key":"[REDACTED]"}' in caplog.text
    assert "retry_after': '8'" in caplog.text
    assert "remaining_tokens': '849'" in caplog.text
    assert "test-key" not in caplog.text
    assert '"user"' not in caplog.text


def test_provider_omits_plain_text_http_error_body(caplog):
    caplog.set_level("WARNING", logger="app.services.llm_provider")
    with pytest.raises(LLMError):
        _run_immediate(_provider_response(
            {}, status_code=502, raw_text="x" * 2000,
        ))

    body_message = next(
        record.message for record in caplog.records
        if "LLM HTTP error response" in record.message
    )
    assert "body=[plain text omitted; length=2000]" in body_message
    assert "x" * 100 not in body_message


def test_provider_retries_one_gemini_503_after_retry_after(caplog):
    first = MagicMock()
    first.status_code = 503
    first.headers = {"Retry-After": "2"}
    first.json.return_value = {"error": {"message": "high demand"}}
    second = MagicMock()
    second.status_code = 200
    second.headers = {}
    second.json.return_value = {
        "choices": [{"message": {"content": "complete response"}}],
    }
    responses = [first, second]
    calls = []

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            calls.append(kwargs)
            return responses.pop(0)

    sleep = AsyncMock()
    provider = OpenAICompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key="test-key",
        model="gemini-3.8-flash",
        temperature=0,
        max_tokens=100,
    )
    caplog.set_level("WARNING", logger="app.services.llm_provider")
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_FakeClient()), \
            patch("app.services.llm_provider.asyncio.sleep", sleep):
        result = _run_immediate(provider.chat("system", "user"))

    assert result == "complete response"
    assert len(calls) == 2
    sleep.assert_awaited_once_with(2.0)
    assert "retrying once http_status=503" in caplog.text


def test_provider_stops_after_one_unsuccessful_503_retry():
    responses = []
    for _ in range(2):
        response = MagicMock()
        response.status_code = 503
        response.headers = {"Retry-After": "1"}
        response.json.return_value = {"error": {"message": "high demand"}}
        responses.append(response)
    calls = []

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            calls.append(kwargs)
            return responses.pop(0)

    sleep = AsyncMock()
    provider = OpenAICompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key="test-key",
        model="gemini-3.8-flash",
        temperature=0,
        max_tokens=100,
    )
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_FakeClient()), \
            patch("app.services.llm_provider.asyncio.sleep", sleep):
        with pytest.raises(LLMError) as error:
            _run_immediate(provider.chat("system", "user"))

    assert error.value.http_status == 503
    assert error.value.category == "provider_unavailable"
    assert len(calls) == 2
    sleep.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("status_code", "category"), [
    (400, "invalid_request_or_model"),
    (401, "authentication_or_permission"),
    (404, "endpoint_or_model_not_found"),
    (429, "rate_limit_or_quota"),
    (503, "provider_unavailable"),
])
async def test_openai_compatible_provider_classifies_http_failures(status_code, category):
    with pytest.raises(LLMError) as error:
        await _provider_response({"error": {"message": "private body"}}, status_code=status_code)

    assert error.value.category == category
    assert error.value.http_status == status_code
    assert "private body" not in str(error.value)


@pytest.mark.asyncio
async def test_openai_compatible_provider_safely_identifies_invalid_model_code(caplog):
    caplog.set_level("WARNING", logger="app.services.llm_provider")
    with pytest.raises(LLMError) as error:
        await _provider_response({
            "error": {
                "code": "model_not_found",
                "message": "private account and request details",
            },
        }, status_code=400)

    assert error.value.category == "invalid_model"
    assert error.value.provider_error_code == "model_not_found"
    assert "provider_error_code=model_not_found" in caplog.text
    assert "private account and request details" not in caplog.text
    assert 'body={"error":{"code":"model_not_found","message":"[REDACTED]"}}' in caplog.text


@pytest.mark.asyncio
async def test_openai_compatible_provider_preserves_safe_network_failure_diagnostics(caplog):
    class _BrokenClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            raise httpx.ConnectTimeout("secret-bearing request details")

    provider = OpenAICompatibleProvider(
        base_url="https://llm.example.test/v1",
        api_key="test-key",
        model="test-model",
        temperature=0,
        max_tokens=100,
    )
    caplog.set_level("WARNING", logger="app.services.llm_provider")
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_BrokenClient()):
        with pytest.raises(LLMError) as error:
            await provider.chat("private prompt", "private document text")

    assert error.value.category == "network_timeout"
    assert error.value.cause_type == "ConnectTimeout"
    assert "network_timeout" in caplog.text
    assert "ConnectTimeout" in caplog.text
    assert "secret-bearing" not in caplog.text
    assert "private document text" not in caplog.text


@pytest.mark.asyncio
async def test_openai_compatible_provider_rejects_empty_text():
    with pytest.raises(LLMError, match="no usable assistant content"):
        await _provider_response({
            "choices": [{"message": {"content": ""}}],
        })


@pytest.mark.asyncio
async def test_llm_evaluate_non_compliant():
    response = (
        f'{{"verdict":"NON_COMPLIANT","summary":"72h > 24h limit",'
        f'"explanation":"The contract allows 72h but policy requires 24h.",'
        f'"confidence":0.92,"cited_chunk_ids":["{GOOD_CHUNK_ID}"]}}'
    )
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider(response)
    )
    assert result.verdict == Verdict.NON_COMPLIANT
    assert result.confidence == pytest.approx(0.92)
    assert len(result.contract_citations) == 1
    assert result.method == "llm"


@pytest.mark.asyncio
async def test_llm_evaluate_none_content_returns_needs_review():
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider(None)
    )
    assert result.verdict == Verdict.NEEDS_REVIEW
    assert "missing or was not text" in result.explanation


@pytest.mark.asyncio
async def test_llm_evaluate_empty_content_returns_needs_review():
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider("  \n ")
    )
    assert result.verdict == Verdict.NEEDS_REVIEW
    assert "no content" in result.explanation


@pytest.mark.asyncio
async def test_llm_evaluate_malformed_json_structure_returns_needs_review():
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider("[]")
    )
    assert result.verdict == Verdict.NEEDS_REVIEW
    assert "JSON object" in result.explanation


@pytest.mark.asyncio
async def test_llm_evaluate_incomplete_json_returns_needs_review():
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider('{"verdict":"COMPLIANT"}')
    )
    assert result.verdict == Verdict.NEEDS_REVIEW
    assert "missing a non-empty" in result.explanation


@pytest.mark.asyncio
async def test_llm_evaluate_compliant():
    response = (
        f'{{"verdict":"COMPLIANT","summary":"24h <= 24h",'
        f'"explanation":"Contract matches policy.",'
        f'"confidence":0.95,"cited_chunk_ids":["{GOOD_CHUNK_ID}"]}}'
    )
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider(response)
    )
    assert result.verdict == Verdict.COMPLIANT
    assert result.method == "llm"


@pytest.mark.asyncio
async def test_llm_evaluate_invalid_citation_downgraded():
    """LLM cites a chunk ID that was not in the retrieved evidence → NEEDS_REVIEW."""
    fake_id = str(uuid.uuid4())
    response = (
        f'{{"verdict":"COMPLIANT","summary":"ok",'
        f'"explanation":"Looks good.",'
        f'"confidence":0.9,"cited_chunk_ids":["{fake_id}"]}}'
    )
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider(response)
    )
    assert result.verdict == Verdict.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_llm_evaluate_no_evidence():
    result = await _llm_evaluate(POLICY_24H, [], _fake_provider("{}"))
    assert result.verdict == Verdict.NEEDS_REVIEW
    assert result.method == "no_evidence"


@pytest.mark.asyncio
async def test_llm_evaluate_api_error_returns_needs_review():
    result = await _llm_evaluate(POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_error_provider())
    assert result.verdict == Verdict.NEEDS_REVIEW
    assert "timeout" in result.explanation.lower() or "LLM" in result.explanation


@pytest.mark.asyncio
async def test_llm_evaluate_non_json_returns_needs_review():
    result = await _llm_evaluate(POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider("sorry I can't help"))
    assert result.verdict == Verdict.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_llm_evaluate_markdown_fenced_json_parsed():
    """LLM sometimes wraps JSON in markdown code fences."""
    response = (
        f'```json\n{{"verdict":"NON_COMPLIANT","summary":"gap",'
        f'"explanation":"72h gap","confidence":0.88,'
        f'"cited_chunk_ids":["{GOOD_CHUNK_ID}"]}}\n```'
    )
    result = await _llm_evaluate(
        POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider(response)
    )
    assert result.verdict == Verdict.NON_COMPLIANT


@pytest.mark.asyncio
async def test_llm_evaluate_confidence_clamped():
    """Confidence outside [0,1] must be clamped."""
    response = (
        f'{{"verdict":"NEEDS_REVIEW","summary":"unclear",'
        f'"explanation":"unclear","confidence":99.0,'
        f'"cited_chunk_ids":[]}}'
    )
    result = await _llm_evaluate(POLICY_24H, [GOOD_CONTRACT_CHUNK], _fake_provider(response))
    assert result.confidence <= 1.0


# ===========================================================================
# Part 4 — evaluate_compliance end-to-end (mocked DB + retrieval)
# ===========================================================================

def _make_analysis_mock(run_id, finding_id, policy_doc_id, contract_doc_id):
    """Build a mock session for evaluate_compliance."""
    from app.db.models import AnalysisRun, Finding, AnalysisStatus, FindingSeverity

    mock_run = MagicMock(spec=AnalysisRun)
    mock_run.id = run_id
    mock_run.status = AnalysisStatus.running

    mock_finding = MagicMock(spec=Finding)
    mock_finding.id = finding_id

    mock = AsyncMock()
    mock.add = MagicMock()

    flush_count = 0
    async def _flush():
        nonlocal flush_count
        flush_count += 1
        if flush_count == 1:
            mock_run.id = run_id
        elif flush_count == 2:
            mock_finding.id = finding_id

    mock.flush = _flush
    mock.commit = AsyncMock()
    return mock, mock_run, mock_finding


@pytest.mark.asyncio
async def test_evaluate_compliance_deterministic_non_compliant():
    """End-to-end: 24h policy vs 72h contract → NON_COMPLIANT, no LLM call."""
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    policy_hit = _make_result(
        document_id=policy_doc_id, doc_type="policy", text=POLICY_24H
    )
    contract_hit = _make_result(
        document_id=contract_doc_id, doc_type="vendor_contract", text=CONTRACT_72H_TEXT
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    _configure_evidence_validation(session, [policy_hit, contract_hit])

    # Patch hybrid_search to return our canned evidence
    with patch(
        "app.services.compliance.hybrid_search",
        side_effect=[
            [policy_hit],     # policy retrieval
            [contract_hit],   # contract retrieval
        ],
    ):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text=POLICY_24H,
            session=session,
            llm_provider=_fake_provider("{}"),   # won't be called — deterministic path
        )

    assert result.verdict == Verdict.NON_COMPLIANT
    assert result.method == "deterministic"


@pytest.mark.asyncio
async def test_evaluate_compliance_missing_evidence_needs_review():
    """No contract evidence found → NEEDS_REVIEW without LLM call."""
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()

    session = AsyncMock()
    session.add = MagicMock()
    session.add_all = MagicMock()
    session.flush = AsyncMock()

    with patch("app.services.compliance.hybrid_search", side_effect=[[], []]):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text=POLICY_24H,
            session=session,
            llm_provider=_fake_provider("{}"),
        )

    assert result.verdict == Verdict.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_evaluate_compliance_llm_path_used_when_no_hours_in_policy(caplog):
    """Non-numeric policy → deterministic skipped → LLM invoked."""
    caplog.set_level("INFO", logger="app.services.compliance")
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()

    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text="Vendor shall notify promptly after any data breach.",
    )

    llm_response = (
        f'{{"verdict":"NEEDS_REVIEW","summary":"ambiguous",'
        f'"explanation":"No clear timeline.","confidence":0.4,'
        f'"cited_chunk_ids":["{contract_hit.chunk_id}"]}}'
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    _configure_evidence_validation(session, [contract_hit])

    with patch(
        "app.services.compliance.hybrid_search",
        side_effect=[[], [contract_hit]],
    ):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text="Vendor must notify promptly of any incident.",
            session=session,
            llm_provider=_fake_provider(llm_response),
        )

    assert result.method == "llm"
    assert "policy_chunks=0 contract_chunks=1" in caplog.text


# ===========================================================================
# Part 5 — HTTP route tests
# ===========================================================================

@pytest_asyncio.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as c:
        yield c


def _make_route_session(run_id, finding_id, evidence_hits=()):
    """Mock session for the route tests."""
    from app.db.models import AnalysisRun, AnalysisStatus

    mock_run = MagicMock()
    mock_run.id = run_id
    mock_run.status = AnalysisStatus.completed
    mock_run.completed_at = None

    mock_finding = MagicMock()
    mock_finding.id = finding_id

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    _configure_evidence_validation(mock_session, evidence_hits)

    flush_calls = []
    async def _flush():
        flush_calls.append(1)

    mock_session.flush = _flush
    return mock_session, mock_run, mock_finding


@pytest.mark.asyncio
async def test_route_evaluate_non_compliant(client):
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text=CONTRACT_72H_TEXT,
    )

    session, mock_run, mock_finding = _make_route_session(run_id, finding_id, [contract_hit])

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch(
        "app.services.compliance.hybrid_search",
        side_effect=[[], [contract_hit]],
    ), patch(
        "app.services.compliance.get_llm_provider",
        return_value=_fake_provider("{}"),
    ):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    assert body["verdict"] == Verdict.NON_COMPLIANT
    assert body["method"] == "deterministic"
    assert "72" in body["summary"] or "24" in body["summary"]


@pytest.mark.asyncio
async def test_route_evaluate_missing_evidence(client):
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    session, _, _ = _make_route_session(run_id, finding_id)

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[], []]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_provider("{}")):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["verdict"] == Verdict.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_route_evaluate_llm_error_returns_needs_review(client):
    """LLM failure must produce NEEDS_REVIEW (not 500) when evidence exists."""
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    no_hours_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text="Vendor shall notify promptly.",  # no hours → deterministic skipped
    )

    session, _, _ = _make_route_session(run_id, finding_id, [no_hours_hit])

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[], [no_hours_hit]]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_error_provider()):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["verdict"] == Verdict.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_route_evaluate_compliant(client):
    """24h contract vs 24h policy → COMPLIANT."""
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text=CONTRACT_24H_TEXT,
    )

    session, _, _ = _make_route_session(run_id, finding_id, [contract_hit])

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[], [contract_hit]]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_provider("{}")):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["verdict"] == Verdict.COMPLIANT


@pytest.mark.asyncio
async def test_route_evaluate_invalid_citations_downgraded(client):
    """LLM returns a fake chunk ID → verdict downgraded to NEEDS_REVIEW."""
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    no_hours_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text="Vendor shall notify promptly.",
    )
    fake_id = str(uuid.uuid4())
    llm_response = (
        f'{{"verdict":"COMPLIANT","summary":"ok",'
        f'"explanation":"Looks fine.","confidence":0.9,'
        f'"cited_chunk_ids":["{fake_id}"]}}'
    )

    session, _, _ = _make_route_session(run_id, finding_id)

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[], [no_hours_hit]]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_provider(llm_response)):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["verdict"] == Verdict.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_route_evaluate_short_requirement_rejected(client):
    """requirement_text under 10 chars → 422."""
    async def _session_override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _session_override
    response = await client.post(
        "/api/analyses",
        json={
            "policy_document_id": str(uuid.uuid4()),
            "contract_document_id": str(uuid.uuid4()),
            "requirement_text": "short",
        },
    )
    app.dependency_overrides.clear()
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_route_evaluate_response_schema(client):
    """Response must include all required fields."""
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text=CONTRACT_72H_TEXT,
    )

    session, _, _ = _make_route_session(run_id, finding_id, [contract_hit])

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[], [contract_hit]]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_provider("{}")):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    required_fields = {
        "analysis_run_id", "finding_id", "verdict", "summary",
        "explanation", "confidence", "method",
        "policy_citations", "contract_citations",
    }
    assert required_fields.issubset(body.keys())
    assert isinstance(body["contract_citations"], list)
    assert isinstance(body["confidence"], float)

# ===========================================================================
# Part 6 — Policy citation regression tests
#
# Root cause that prompted these tests:
#   _deterministic_check() and _llm_evaluate() both returned policy_citations=[]
#   because they have no access to retrieved policy evidence.
#   evaluate_compliance() retrieved policy_evidence but never converted it into
#   Citation objects on the result.  The fix attaches policy citations in
#   evaluate_compliance() after the evaluation path returns.
# ===========================================================================

# ---------------------------------------------------------------------------
# Unit: _deterministic_check still returns empty policy_citations
# (policy citations are injected by evaluate_compliance, not by the check itself)
# ---------------------------------------------------------------------------

def test_deterministic_check_policy_citations_empty():
    """
    _deterministic_check has no access to policy evidence so its return value
    must always have policy_citations=[].  evaluate_compliance injects them.
    """
    chunks = [_make_result(text=CONTRACT_72H_TEXT)]
    result = _deterministic_check(POLICY_24H, chunks)
    assert result is not None
    assert result.policy_citations == []


def test_llm_evaluate_policy_citations_empty():
    """
    _llm_evaluate also has no access to policy evidence; its return value
    must always have policy_citations=[].
    """
    import asyncio
    cid = str(uuid.uuid4())
    chunk = _make_result(chunk_id=uuid.UUID(cid), text=CONTRACT_72H_TEXT)
    response = (
        f'{{"verdict":"NON_COMPLIANT","summary":"gap",'
        f'"explanation":"72h > 24h","confidence":0.9,'
        f'"cited_chunk_ids":["{cid}"]}}'
    )
    result = asyncio.get_event_loop().run_until_complete(
        _llm_evaluate(POLICY_24H, [chunk], _fake_provider(response))
    )
    assert result.policy_citations == []


# ---------------------------------------------------------------------------
# Integration: evaluate_compliance attaches policy citations
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_evaluate_compliance_policy_citations_populated():
    """
    When policy evidence is retrieved, evaluate_compliance must attach real
    Citation objects to result.policy_citations — not leave it empty.
    """
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()

    policy_hit = _make_result(
        document_id=policy_doc_id,
        doc_type="policy",
        page=1,
        text=POLICY_24H,
    )
    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        page=2,
        text=CONTRACT_72H_TEXT,
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    _configure_evidence_validation(session, [policy_hit, contract_hit])

    with patch("app.services.compliance.hybrid_search", side_effect=[[policy_hit], [contract_hit]]):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text=POLICY_24H,
            session=session,
            llm_provider=_fake_provider("{}"),
        )

    # The core assertion: policy citations must be populated
    assert len(result.policy_citations) == 1, (
        f"Expected 1 policy citation, got {len(result.policy_citations)}. "
        "evaluate_compliance must attach policy_evidence as citations."
    )
    cit = result.policy_citations[0]
    assert cit.document_id == policy_doc_id
    assert cit.page_number == 1
    assert cit.document_type == "policy"
    assert POLICY_24H[:50] in cit.quoted_text   # real text, not fabricated

    # Contract citations must still be populated
    assert len(result.contract_citations) >= 1
    assert result.verdict == Verdict.NON_COMPLIANT


@pytest.mark.asyncio
async def test_evaluate_compliance_empty_policy_evidence_gives_empty_citations():
    """
    When policy retrieval returns nothing, policy_citations must be [] —
    not an error, just an empty list.
    """
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()

    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text=CONTRACT_72H_TEXT,
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    _configure_evidence_validation(session, [contract_hit])

    with patch("app.services.compliance.hybrid_search", side_effect=[[], [contract_hit]]):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text=POLICY_24H,
            session=session,
            llm_provider=_fake_provider("{}"),
        )

    assert result.policy_citations == []
    assert result.verdict == Verdict.NON_COMPLIANT


@pytest.mark.asyncio
async def test_evaluate_compliance_policy_citations_on_llm_path():
    """
    Policy citations must be attached even when the LLM path is used
    (i.e., when the requirement has no numeric hours to parse).
    """
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()

    policy_hit = _make_result(
        document_id=policy_doc_id,
        doc_type="policy",
        page=3,
        text="The vendor must maintain adequate data security controls.",
    )
    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text="Vendor agrees to implement industry-standard security measures.",
    )
    cid = str(contract_hit.chunk_id)
    llm_response = (
        f'{{"verdict":"COMPLIANT","summary":"controls present",'
        f'"explanation":"Contract includes security controls.","confidence":0.8,'
        f'"cited_chunk_ids":["{cid}"]}}'
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    _configure_evidence_validation(session, [policy_hit, contract_hit])

    with patch("app.services.compliance.hybrid_search", side_effect=[[policy_hit], [contract_hit]]):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text="The vendor must maintain adequate data security controls.",
            session=session,
            llm_provider=_fake_provider(llm_response),
        )

    assert result.method == "llm"
    assert len(result.policy_citations) == 1
    assert result.policy_citations[0].document_id == policy_doc_id
    assert result.policy_citations[0].document_type == "policy"
    assert len(result.contract_citations) == 1


@pytest.mark.asyncio
async def test_evaluate_compliance_policy_citations_capped_at_five():
    """
    If more than 5 policy chunks are retrieved, only the top 5 are cited.
    """
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()

    policy_hits = [
        _make_result(document_id=policy_doc_id, doc_type="policy",
                     page=i, text=f"Policy clause {i} about notification.")
        for i in range(1, 8)  # 7 chunks
    ]
    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text=CONTRACT_72H_TEXT,
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    _configure_evidence_validation(session, [*policy_hits, contract_hit])

    with patch("app.services.compliance.hybrid_search", side_effect=[policy_hits, [contract_hit]]):
        from app.services.compliance import evaluate_compliance
        run, finding, result = await evaluate_compliance(
            policy_document_id=policy_doc_id,
            contract_document_id=contract_doc_id,
            requirement_text=POLICY_24H,
            session=session,
            llm_provider=_fake_provider("{}"),
        )

    assert len(result.policy_citations) == 5, (
        f"Expected 5 policy citations (cap), got {len(result.policy_citations)}"
    )


# ---------------------------------------------------------------------------
# Persistence: policy EvidenceLinks are still written (existing behavior)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_policy_evidence_links_written_to_db():
    """
    _persist_finding must write EvidenceLink rows for policy evidence.
    This was already working; test ensures the fix did not break it.
    """
    from app.services.compliance import _persist_finding
    from app.db.models import EvidenceLink

    policy_doc_id = uuid.uuid4()
    policy_hit = _make_result(
        document_id=policy_doc_id,
        doc_type="policy",
        page=1,
        text=POLICY_24H,
    )

    result = ComplianceResult(
        verdict=Verdict.NON_COMPLIANT,
        summary="72h > 24h",
        explanation="Gap.",
        confidence=0.95,
        policy_citations=[],        # citations on result are separate from DB links
        contract_citations=[Citation(
            document_id=uuid.uuid4(), chunk_id=uuid.uuid4(), page_number=2,
            quoted_text="Vendor will notify Customer.", document_type="vendor_contract",
        )],
        method="deterministic",
    )

    added_objects = []
    session = AsyncMock()
    session.add = lambda obj: added_objects.append(obj)
    session.flush = AsyncMock()
    _configure_evidence_validation(session, [policy_hit])
    session.add_all = lambda rows: added_objects.extend(rows)

    run_id = uuid.uuid4()
    finding = await _persist_finding(session, run_id, result, [policy_hit])

    # One EvidenceLink per policy hit must be added
    evidence_links = [o for o in added_objects if isinstance(o, EvidenceLink)]
    assert len(evidence_links) >= 1
    policy_links = [e for e in evidence_links if e.document_id == policy_doc_id]
    assert len(policy_links) == 1
    assert policy_links[0].page_number == 1
    assert policy_links[0].chunk_id == policy_hit.chunk_id
    assert POLICY_24H[:50] in policy_links[0].passage_text
    contract_links = [e for e in evidence_links if e.document_id != policy_doc_id]
    assert len(contract_links) == 1
    assert contract_links[0].chunk_id == result.contract_citations[0].chunk_id


# ---------------------------------------------------------------------------
# Route: policy_citations serialized in HTTP response
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_route_policy_citations_in_response(client):
    """
    The HTTP response body must include policy_citations with real citation
    data when policy evidence is retrieved.
    """
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    policy_hit = _make_result(
        document_id=policy_doc_id,
        doc_type="policy",
        page=1,
        text=POLICY_24H,
    )
    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        page=2,
        text=CONTRACT_72H_TEXT,
    )

    session, _, _ = _make_route_session(run_id, finding_id, [policy_hit, contract_hit])

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[policy_hit], [contract_hit]]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_provider("{}")):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()

    # The regression assertion
    assert len(body["policy_citations"]) == 1, (
        f"Expected 1 policy citation in response, got {len(body['policy_citations'])}. "
        "policy_citations was empty before the fix."
    )
    cit = body["policy_citations"][0]
    assert cit["document_id"] == str(policy_doc_id)
    assert cit["document_type"] == "policy"
    assert cit["page_number"] == 1
    assert isinstance(cit["chunk_id"], str)
    assert len(cit["quoted_text"]) > 0


@pytest.mark.asyncio
async def test_route_policy_citations_empty_when_no_policy_evidence(client):
    """
    When no policy evidence is retrieved, policy_citations must be [] in
    the response — not an error.
    """
    policy_doc_id = uuid.uuid4()
    contract_doc_id = uuid.uuid4()
    run_id = uuid.uuid4()
    finding_id = uuid.uuid4()

    contract_hit = _make_result(
        document_id=contract_doc_id,
        doc_type="vendor_contract",
        text=CONTRACT_72H_TEXT,
    )

    session, _, _ = _make_route_session(run_id, finding_id, [contract_hit])

    async def _session_override():
        yield session

    app.dependency_overrides[get_session] = _session_override

    with patch("app.services.compliance.hybrid_search", side_effect=[[], [contract_hit]]), \
         patch("app.services.compliance.get_llm_provider", return_value=_fake_provider("{}")):
        response = await client.post(
            "/api/analyses",
            json={
                "policy_document_id": str(policy_doc_id),
                "contract_document_id": str(contract_doc_id),
                "requirement_text": POLICY_24H,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["policy_citations"] == []
