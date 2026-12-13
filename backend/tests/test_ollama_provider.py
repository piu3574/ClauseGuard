"""
Unit tests for OllamaProvider.

All tests mock the httpx transport — no live Ollama instance is required.
Coverage:
  - Successful response returns assistant content as LLMResponse string
  - LLMResponse carries http_status and finish_reason metadata
  - done_reason=length raises LLMError(category="output_truncated")
  - Empty content raises LLMError(category="empty_assistant_content")
  - Non-200 HTTP status raises LLMError with category from _http_failure_category
  - Connection refused raises LLMError(category="ollama_unavailable")
  - Timeout raises LLMError(category="network_timeout")
  - Non-JSON response raises LLMError(category="invalid_json_response")
  - Error key in 200 response raises LLMError(category="provider_error_object")
  - Missing message field raises LLMError(category="missing_assistant_message")
  - max_tokens kwarg is forwarded as options.num_predict
  - get_llm_provider() returns OllamaProvider when LLM_PROVIDER_TYPE=ollama
  - get_llm_provider() returns OpenAICompatibleProvider when type=openai_compatible
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.services.llm_provider import LLMError, LLMResponse, OllamaProvider


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(body: dict | str, status_code: int = 200) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.content = json.dumps(body).encode() if isinstance(body, dict) else body.encode()
    if isinstance(body, dict):
        resp.json.return_value = body
    else:
        resp.json.side_effect = json.JSONDecodeError("bad json", "", 0)
    return resp


def _make_client(response: MagicMock) -> MagicMock:
    """Fake async context-manager httpx.AsyncClient."""
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(return_value=response)
    return client


def _provider(timeout: float = 10.0) -> OllamaProvider:
    return OllamaProvider(
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
        temperature=0.0,
        timeout=timeout,
    )


def _good_body(content: str = "test reply", done_reason: str = "stop") -> dict:
    return {
        "model": "qwen2.5:3b",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
    }


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ollama_returns_assistant_content():
    resp = _make_response(_good_body("The vendor complies."))
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        result = await _provider().chat("system", "user")
    assert result == "The vendor complies."


@pytest.mark.asyncio
async def test_ollama_response_carries_metadata():
    resp = _make_response(_good_body("ok", done_reason="stop"))
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        result = await _provider().chat("system", "user")
    assert isinstance(result, LLMResponse)
    assert result.http_status == 200
    assert result.finish_reason == "stop"


@pytest.mark.asyncio
async def test_ollama_logs_token_and_generation_timing_metrics(caplog):
    body = _good_body("reply")
    body.update({
        "prompt_eval_count": 120,
        "eval_count": 40,
        "total_duration": 2_000_000_000,
        "load_duration": 200_000_000,
        "prompt_eval_duration": 800_000_000,
        "eval_duration": 1_000_000_000,
    })
    caplog.set_level("INFO", logger="app.services.llm_provider")
    with patch(
        "app.services.llm_provider.httpx.AsyncClient",
        return_value=_make_client(_make_response(body)),
    ):
        await _provider().chat("system", "user")

    assert "prompt_tokens=120 output_tokens=40" in caplog.text
    assert "total_seconds=2.000" in caplog.text
    assert "generation_seconds=1.000" in caplog.text


@pytest.mark.asyncio
async def test_ollama_forwards_max_tokens_as_num_predict():
    resp = _make_response(_good_body("reply"))
    client = _make_client(resp)
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        await _provider().chat("sys", "usr", max_tokens=512)
    call_kwargs = client.post.call_args
    payload = call_kwargs.kwargs.get("json") or call_kwargs.args[1]
    assert payload["options"].get("num_predict") == 512


@pytest.mark.asyncio
async def test_ollama_chat_json_requests_json_format_and_keeps_token_limit():
    resp = _make_response(_good_body('{"ok":true}'))
    client = _make_client(resp)
    schema = {"type": "object", "required": ["ok"]}
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        result = await _provider().chat_json("sys", "usr", max_tokens=128, json_schema=schema)
    payload = client.post.call_args.kwargs.get("json") or client.post.call_args.args[1]
    assert result == '{"ok":true}'
    assert payload["format"] == schema
    assert payload["options"]["num_predict"] == 128


@pytest.mark.asyncio
async def test_ollama_chat_does_not_enable_json_format_by_default():
    resp = _make_response(_good_body("reply"))
    client = _make_client(resp)
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        await _provider().chat("sys", "usr")
    payload = client.post.call_args.kwargs.get("json") or client.post.call_args.args[1]
    assert "format" not in payload


@pytest.mark.asyncio
async def test_ollama_omits_num_predict_when_max_tokens_is_none():
    resp = _make_response(_good_body("reply"))
    client = _make_client(resp)
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        await _provider().chat("sys", "usr")  # no max_tokens
    call_kwargs = client.post.call_args
    payload = call_kwargs.kwargs.get("json") or call_kwargs.args[1]
    assert "num_predict" not in payload["options"]


# ---------------------------------------------------------------------------
# Truncation and empty content
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ollama_raises_on_length_done_reason():
    resp = _make_response(_good_body("partial", done_reason="length"))
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "output_truncated"
    assert exc_info.value.finish_reason == "length"


@pytest.mark.asyncio
async def test_ollama_raises_on_empty_content():
    resp = _make_response(_good_body("   "))
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "empty_assistant_content"


@pytest.mark.asyncio
async def test_ollama_raises_on_none_content():
    body = {"model": "qwen2.5:3b", "message": {"role": "assistant", "content": None}, "done": True}
    resp = _make_response(body)
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "empty_assistant_content"


# ---------------------------------------------------------------------------
# HTTP errors
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(("status_code", "expected_category"), [
    (404, "endpoint_or_model_not_found"),
    (500, "provider_unavailable"),
    (503, "provider_unavailable"),
])
async def test_ollama_raises_on_non_200(status_code, expected_category):
    resp = _make_response({"error": "unavailable"}, status_code=status_code)
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.http_status == status_code
    assert exc_info.value.category == expected_category


# ---------------------------------------------------------------------------
# Connection and timeout errors
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ollama_raises_on_connect_error():
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "ollama_unavailable"
    assert "ollama serve" in str(exc_info.value).lower() or "ollama" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_ollama_raises_on_timeout():
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        with pytest.raises(LLMError) as exc_info:
            await _provider(timeout=5.0).chat("sys", "usr")
    assert exc_info.value.category == "network_timeout"


# ---------------------------------------------------------------------------
# Malformed responses
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ollama_raises_on_non_json_response():
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 200
    resp.content = b"not json"
    resp.json.side_effect = json.JSONDecodeError("bad", "", 0)
    client = _make_client(resp)
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=client):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "invalid_json_response"


@pytest.mark.asyncio
async def test_ollama_raises_on_error_key_in_200_response():
    resp = _make_response({"error": "model 'bad-model' not found"})
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "provider_error_object"


@pytest.mark.asyncio
async def test_ollama_raises_on_missing_message_field():
    resp = _make_response({"model": "qwen2.5:3b", "done": True})  # no "message"
    with patch("app.services.llm_provider.httpx.AsyncClient", return_value=_make_client(resp)):
        with pytest.raises(LLMError) as exc_info:
            await _provider().chat("sys", "usr")
    assert exc_info.value.category == "missing_assistant_message"


# ---------------------------------------------------------------------------
# get_llm_provider factory
# ---------------------------------------------------------------------------

def test_get_llm_provider_returns_ollama_when_configured():
    from app.services.llm_provider import get_llm_provider
    from app.core.config import get_settings

    get_settings.cache_clear()
    get_llm_provider.cache_clear()

    # This exercises the legacy alias; the preferred LLM_PROVIDER variable
    # must be absent so ambient developer settings cannot override the test.
    with patch.dict("os.environ", {
        "LLM_PROVIDER_TYPE": "ollama",
        "OLLAMA_MODEL": "qwen2.5:3b",
        "OLLAMA_BASE_URL": "http://localhost:11434",
    }, clear=True):
        get_settings.cache_clear()
        get_llm_provider.cache_clear()
        provider = get_llm_provider()

    get_settings.cache_clear()
    get_llm_provider.cache_clear()

    assert isinstance(provider, OllamaProvider)


def test_get_llm_provider_returns_openai_compatible_by_default():
    from app.services.llm_provider import get_llm_provider, OpenAICompatibleProvider
    from app.core.config import get_settings

    get_settings.cache_clear()
    get_llm_provider.cache_clear()

    # Keep the preferred alias unset to verify LLM_PROVIDER_TYPE compatibility.
    with patch.dict("os.environ", {
        "LLM_PROVIDER_TYPE": "openai_compatible",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "gpt-4o-mini",
    }, clear=True):
        get_settings.cache_clear()
        get_llm_provider.cache_clear()
        provider = get_llm_provider()

    get_settings.cache_clear()
    get_llm_provider.cache_clear()

    assert isinstance(provider, OpenAICompatibleProvider)
