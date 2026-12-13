from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from unittest.mock import patch

from app.core.config import get_settings
from app.db.models import DocumentType
from app.services.llm_provider import (
    GeminiProvider,
    LLMError,
    get_llm_provider,
    provider_analysis_context,
    provider_batch_context,
)
from app.services.policy_analysis import ExtractedRequirement, _llm_assessments_batch
from app.services.retrieval import RetrievalResult


def _provider(response=None, error=None):
    generate_content = AsyncMock(
        side_effect=error,
        return_value=response if error is None else None,
    )
    client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content),
            aclose=AsyncMock(),
        )
    )
    provider = GeminiProvider(
        api_key="unit-test-secret",
        model="gemini-test-model",
        temperature=0,
        timeout=5,
        client=client,
    )
    return provider, client, generate_content


@pytest.mark.asyncio
async def test_gemini_chat_json_uses_async_genai_and_existing_response_schema():
    provider, _, generate = _provider(SimpleNamespace(text='{"result":"ok"}'))
    schema = {"type": "object", "properties": {"result": {"type": "string"}}}

    response = await provider.chat_json(
        "assessment instructions", "contract excerpts", max_tokens=384, json_schema=schema
    )

    assert response == '{"result":"ok"}'
    generate.assert_awaited_once()
    kwargs = generate.await_args.kwargs
    assert kwargs["model"] == "gemini-test-model"
    assert kwargs["contents"] == "contract excerpts"
    assert kwargs["config"]["system_instruction"] == "assessment instructions"
    assert kwargs["config"]["max_output_tokens"] == 384
    assert kwargs["config"]["response_mime_type"] == "application/json"
    assert kwargs["config"]["response_json_schema"] == schema


@pytest.mark.asyncio
async def test_gemini_chat_does_not_force_json_for_plain_text_requests():
    provider, _, generate = _provider(SimpleNamespace(text="plain response"))

    response = await provider.chat("system", "user", max_tokens=64)

    assert response == "plain response"
    assert "response_json_schema" not in generate.await_args.kwargs["config"]
    assert "response_mime_type" not in generate.await_args.kwargs["config"]


@pytest.mark.asyncio
async def test_gemini_empty_or_malformed_sdk_content_fails_closed():
    provider, _, _ = _provider(SimpleNamespace(text="  "))

    with pytest.raises(LLMError) as exc_info:
        await provider.chat_json("system", "user", json_schema={"type": "object"})

    assert exc_info.value.category == "empty_assistant_content"


@pytest.mark.asyncio
async def test_gemini_malformed_assessment_json_never_marks_requirement_compliant():
    provider, _, _ = _provider(SimpleNamespace(text="not valid json"))
    requirement = ExtractedRequirement("Encrypt confidential files.")
    candidate = RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_name="Test contract",
        document_type=DocumentType.vendor_contract.value,
        page_number=4,
        chunk_index=0,
        chunk_text="Supplier will encrypt confidential files at rest.",
        rrf_score=0.03,
        semantic_rank=1,
        fts_rank=1,
        cosine_distance=0.1,
    )

    results = await _llm_assessments_batch([(requirement, [candidate], [])], provider)

    assert results[requirement.model_id].status == "NEEDS_REVIEW"
    assert results[requirement.model_id].contract_citations == []
    assert results[requirement.model_id].contract_commitment
    assert results[requirement.model_id].matching_elements
    assert results[requirement.model_id].gap_summary
    assert results[requirement.model_id].explanation
    assert results[requirement.model_id].recommended_action
    assert results[requirement.model_id].confidence == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected_category"),
    [(429, "rate_limit_or_quota"), (503, "provider_unavailable"), (403, "authentication_or_permission")],
)
async def test_gemini_api_failures_are_sanitized_and_categorized(status, expected_category, caplog):
    error = RuntimeError("upstream response includes unit-test-secret and private request text")
    error.code = status
    error.status = "RESOURCE_EXHAUSTED" if status == 429 else "INTERNAL"
    provider, _, generate = _provider(error=error)

    with patch("app.services.llm_provider.asyncio.sleep", new=AsyncMock()) as sleep_mock:
        with pytest.raises(LLMError) as exc_info:
            await provider.chat("system", "user")

    assert exc_info.value.category == expected_category
    assert exc_info.value.http_status == status
    assert "unit-test-secret" not in caplog.text
    assert "private request text" not in caplog.text
    assert generate.await_count == (2 if status in {429, 503} else 1)
    assert sleep_mock.await_count == (1 if status in {429, 503} else 0)


@pytest.mark.asyncio
async def test_gemini_retries_rate_limit_once_then_returns_success():
    rate_error = RuntimeError("rate limited")
    rate_error.code = 429
    rate_error.status = "RESOURCE_EXHAUSTED"
    provider, _, generate = _provider()
    generate.side_effect = [rate_error, SimpleNamespace(text='{"ok":true}')]

    with patch("app.services.llm_provider.asyncio.sleep", new=AsyncMock()) as sleep_mock:
        response = await provider.chat_json("system", "user", json_schema={"type": "object"})

    assert response == '{"ok":true}'
    assert generate.await_count == 2
    sleep_mock.assert_awaited_once_with(0.5)


def _rate_limit_error(retry_after=None, retry_after_ms=None):
    error = RuntimeError("provider response body must not be logged")
    error.code = 429
    error.status = "RESOURCE_EXHAUSTED"
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    if retry_after_ms is not None:
        headers["Retry-After-Ms"] = str(retry_after_ms)
    error.response = SimpleNamespace(headers=headers)
    return error


@pytest.mark.asyncio
async def test_gemini_honors_retry_after_when_it_fits_shared_deadline(caplog):
    provider, _, generate = _provider()
    generate.side_effect = [_rate_limit_error(retry_after="5.5"), SimpleNamespace(text="ok")]
    caplog.set_level("INFO", logger="app.services.llm_provider")

    with provider_analysis_context("analysis-safe-id", 20):
        with provider_batch_context(7):
            with patch("app.services.llm_provider.asyncio.sleep", new=AsyncMock()) as sleep_mock:
                assert await provider.chat("system", "user") == "ok"

    assert generate.await_count == 2
    sleep_mock.assert_awaited_once_with(5.5)
    assert "analysis_id=analysis-safe-id" in caplog.text
    assert "batch_index=7" in caplog.text
    assert "wait_seconds=5.500" in caplog.text


@pytest.mark.asyncio
async def test_gemini_does_not_retry_after_delay_exceeds_shared_deadline():
    provider, _, generate = _provider(error=_rate_limit_error(retry_after="12"))

    with provider_analysis_context("analysis-safe-id", 6):
        with patch("app.services.llm_provider.asyncio.sleep", new=AsyncMock()) as sleep_mock:
            with pytest.raises(LLMError) as exc_info:
                await provider.chat("system", "user")

    assert exc_info.value.category == "provider_stage_deadline_exceeded"
    assert generate.await_count == 1
    sleep_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_gemini_does_not_retry_when_remaining_time_cannot_fit_an_attempt():
    provider, _, generate = _provider(error=_rate_limit_error())

    with provider_analysis_context("analysis-safe-id", 4):
        with patch("app.services.llm_provider.asyncio.sleep", new=AsyncMock()) as sleep_mock:
            with pytest.raises(LLMError) as exc_info:
                await provider.chat("system", "user")

    assert exc_info.value.category == "provider_stage_deadline_exceeded"
    assert generate.await_count == 1
    sleep_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_gemini_deadline_exhausted_during_attempt_prevents_retry():
    provider, _, generate = _provider(error=_rate_limit_error())

    async def slow_request(**_kwargs):
        await asyncio.sleep(1)
        return SimpleNamespace(text="too late")

    generate.side_effect = slow_request

    with provider_analysis_context("analysis-safe-id", 0.05):
        with pytest.raises(LLMError) as exc_info:
            await provider.chat("system", "user")

    assert exc_info.value.category == "provider_stage_deadline_exceeded"
    assert generate.await_count == 1


@pytest.mark.asyncio
async def test_gemini_propagates_cancellation_without_retry_or_leaked_task():
    provider, _, generate = _provider()
    started = asyncio.Event()

    async def never_finishes(**_kwargs):
        started.set()
        await asyncio.Event().wait()

    generate.side_effect = never_finishes
    request = asyncio.create_task(provider.chat("system", "user"))
    await started.wait()
    request.cancel()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert generate.await_count == 1


@pytest.mark.asyncio
async def test_gemini_propagates_cancellation_during_retry_wait(caplog):
    provider, _, generate = _provider(error=_rate_limit_error())
    sleep_started = asyncio.Event()

    async def wait_for_cancel(_delay):
        sleep_started.set()
        await asyncio.Event().wait()

    caplog.set_level("INFO", logger="app.services.llm_provider")
    with patch("app.services.llm_provider.asyncio.sleep", new=AsyncMock(side_effect=wait_for_cancel)):
        request = asyncio.create_task(provider.chat("system", "user"))
        await sleep_started.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    assert generate.await_count == 1
    assert "outcome=cancelled retry_delay_seconds=0.500" in caplog.text


@pytest.mark.asyncio
async def test_gemini_timeouts_are_reported_as_retryable_provider_timeouts():
    provider, _, _ = _provider(error=TimeoutError("timed out"))

    with pytest.raises(LLMError) as exc_info:
        await provider.chat("system", "user")

    assert exc_info.value.category == "network_timeout"


def test_provider_factory_accepts_llm_provider_gemini_alias(monkeypatch):
    get_settings.cache_clear()
    get_llm_provider.cache_clear()
    try:
        monkeypatch.delenv("LLM_PROVIDER_TYPE", raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "unit-test-secret")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
        get_settings.cache_clear()
        get_llm_provider.cache_clear()
        provider = get_llm_provider()
    finally:
        get_settings.cache_clear()
        get_llm_provider.cache_clear()

    assert isinstance(provider, GeminiProvider)
    assert provider._model == "gemini-test-model"


@pytest.mark.asyncio
async def test_gemini_provider_closes_async_client():
    provider, client, _ = _provider(SimpleNamespace(text="ok"))
    await provider.chat("system", "user")

    await provider.aclose()

    client.aio.aclose.assert_awaited_once()
