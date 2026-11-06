"""
LLM provider interface and default OpenAI-compatible implementation.

Design:
  - LLMProvider is an abstract base class so any compatible API can be swapped
    in by replacing get_llm_provider() without touching compliance logic.
  - The default implementation calls an OpenAI-compatible /chat/completions
    endpoint over HTTPS using httpx (already in requirements).
  - The API key is read from settings — never hardcoded.
  - If LLM_API_KEY is not configured the provider raises a clear error rather
    than silently returning empty results.
"""

from __future__ import annotations

import abc
import asyncio
import json
import logging
import re
import socket
import ssl
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from time import perf_counter
from functools import lru_cache

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_RATE_LIMIT_HEADERS = {
    "retry-after": "retry_after",
    "x-ratelimit-limit-requests": "limit_requests",
    "x-ratelimit-limit-tokens": "limit_tokens",
    "x-ratelimit-remaining-requests": "remaining_requests",
    "x-ratelimit-remaining-tokens": "remaining_tokens",
    "x-ratelimit-reset-requests": "reset_requests",
    "x-ratelimit-reset-tokens": "reset_tokens",
}
_MAX_503_RETRIES = 1
_MAX_503_RETRY_AFTER_SECONDS = 30.0
_DEFAULT_503_RETRY_DELAY_SECONDS = 1.0


def _log_response_metadata(
    *,
    status_code: int,
    model: str,
    finish_reason: object = None,
    message: dict | None = None,
    error_object_exists: bool = False,
) -> None:
    content_present = isinstance(message, dict) and "content" in message
    content_type = type(message["content"]).__name__ if content_present else "missing"
    logger.info(
        "LLM response metadata http_status=%s model_present=%s finish_reason=%s "
        "content_present=%s content_type=%s reasoning_present=%s "
        "error_object_exists=%s",
        status_code,
        bool(model),
        _safe_finish_reason(finish_reason),
        content_present,
        content_type,
        isinstance(message, dict) and "reasoning" in message,
        error_object_exists,
    )


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class LLMProvider(abc.ABC):
    @abc.abstractmethod
    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> str:
        """
        Send a chat message and return the assistant's reply as a string.
        Raises LLMError on API failure or bad response.
        """


class LLMError(Exception):
    """Raised when the LLM call fails or returns an unexpected response."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "provider_error",
        http_status: int | None = None,
        cause_type: str | None = None,
        provider_error_code: str | None = None,
        rate_limit_headers: dict[str, str] | None = None,
        finish_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.http_status = http_status
        self.cause_type = cause_type
        self.provider_error_code = provider_error_code
        self.rate_limit_headers = rate_limit_headers or {}
        self.finish_reason = finish_reason


class LLMResponse(str):
    """String-compatible response carrying safe provider completion metadata."""

    http_status: int
    finish_reason: str | None

    def __new__(
        cls,
        content: str,
        *,
        http_status: int,
        finish_reason: str | None,
    ) -> "LLMResponse":
        response = super().__new__(cls, content)
        response.http_status = http_status
        response.finish_reason = finish_reason
        return response


def _http_failure_category(status_code: int) -> str:
    if status_code == 400:
        return "invalid_request_or_model"
    if status_code in {401, 403}:
        return "authentication_or_permission"
    if status_code == 404:
        return "endpoint_or_model_not_found"
    if status_code == 408 or status_code == 504:
        return "provider_timeout"
    if status_code == 429:
        return "rate_limit_or_quota"
    if status_code >= 500:
        return "provider_unavailable"
    return "provider_http_error"


def _transient_503_retry_delay(headers: httpx.Headers) -> float | None:
    """Return a bounded delay for one 503 retry; None means honor a longer wait."""
    retry_after = next(
        (value for name, value in headers.items() if str(name).lower() == "retry-after"),
        None,
    )
    if not isinstance(retry_after, str) or not retry_after.strip():
        return _DEFAULT_503_RETRY_DELAY_SECONDS

    value = retry_after.strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m|h)?", value, re.IGNORECASE)
    if match:
        delay = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            delay /= 1000
        elif unit == "m":
            delay *= 60
        elif unit == "h":
            delay *= 3600
    else:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return _DEFAULT_503_RETRY_DELAY_SECONDS

    if delay > _MAX_503_RETRY_AFTER_SECONDS:
        return None
    return max(0.25, delay)


def _safe_provider_error_code(data: object) -> str | None:
    """Keep only short machine codes from an error object, never its message/body."""
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return None
    for field in ("code", "type"):
        value = error.get(field)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
            return value
    return None


def _safe_finish_reason(value: object) -> str | None:
    """Keep only bounded machine-like completion reasons for logs/metadata."""
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
        return value
    return "present_unrecognized"


def _redact_error_body(value: object) -> object:
    """Keep only safe provider error codes/status; arbitrary text may contain private data."""
    if isinstance(value, dict):
        sanitized: dict[str, object] = {}
        for item_key, item in value.items():
            name = str(item_key)
            normalized_name = name.casefold().replace("-", "_")
            if normalized_name in {"code", "type"} and isinstance(item, str) and re.fullmatch(
                r"[A-Za-z0-9_.-]{1,64}", item
            ):
                sanitized[name] = item
            elif normalized_name == "status" and isinstance(item, (str, int)):
                sanitized[name] = item if isinstance(item, int) or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", item) else "[REDACTED]"
            else:
                sanitized[name] = _redact_error_body(item)
        return sanitized
    if isinstance(value, list):
        return [_redact_error_body(item) for item in value]
    if isinstance(value, str):
        return "[REDACTED]"
    return value


def _safe_http_error_body(
    response: httpx.Response,
) -> str:
    """Return a bounded response body without prompts or credentials."""
    try:
        parsed = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        # A plain-text upstream body has no structure we can safely inspect.
        # Keep only its length rather than risking request or document content.
        body = f"[plain text omitted; length={len(response.text.encode('utf-8'))}]"
    else:
        parsed = _redact_error_body(parsed)
        body = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), default=str)
    # Keep each diagnostic on one line to avoid log injection from provider text.
    return re.sub(r"[\r\n\t]+", " ", body)[:1500]


def _request_failure_category(exc: httpx.RequestError) -> tuple[str, str | None]:
    cause = exc
    while cause.__cause__ is not None:
        cause = cause.__cause__
    if isinstance(exc, httpx.TimeoutException):
        return "network_timeout", type(cause).__name__ if cause is not exc else None
    if isinstance(cause, socket.gaierror):
        return "dns_resolution", type(cause).__name__
    if isinstance(cause, ssl.SSLError):
        return "tls_handshake", type(cause).__name__
    return "network_error", type(cause).__name__ if cause is not exc else None


def _log_provider_failure(
    *,
    category: str,
    http_status: int | None = None,
    cause_type: str | None = None,
    provider_error_code: str | None = None,
    finish_reason: str | None = None,
) -> None:
    logger.warning(
        "LLM provider failure category=%s http_status=%s cause_type=%s "
        "provider_error_code=%s finish_reason=%s",
        category,
        http_status,
        cause_type,
        provider_error_code,
        finish_reason,
    )


def _rate_limit_header_metadata(headers: httpx.Headers) -> dict[str, str]:
    """Extract only allowlisted, bounded rate-limit header values for diagnostics."""
    metadata: dict[str, str] = {}
    normalized_headers = {str(name).lower(): value for name, value in headers.items()}
    for header_name, field_name in _RATE_LIMIT_HEADERS.items():
        value = normalized_headers.get(header_name)
        if not isinstance(value, str) or not value:
            continue
        value = value.strip()
        if re.fullmatch(r"\d+(?:\.\d+)?(?:ms|s|m|h)?", value, flags=re.IGNORECASE):
            metadata[field_name] = value[:32]
        elif header_name == "retry-after":
            try:
                metadata[field_name] = parsedate_to_datetime(value).isoformat()
            except (TypeError, ValueError, OverflowError):
                metadata[field_name] = "present_unrecognized"
        else:
            metadata[field_name] = "present_unrecognized"
    for normalized_name, value in normalized_headers.items():
        if not normalized_name.startswith("x-ratelimit-") or normalized_name in _RATE_LIMIT_HEADERS:
            continue
        if not isinstance(value, str) or not value:
            continue
        value = value.strip()
        field_name = normalized_name.replace("-", "_")
        metadata[field_name] = (
            value[:128]
            if re.fullmatch(r"[A-Za-z0-9_.:+/-]{1,128}", value)
            else "present_unrecognized"
        )
    return metadata


# ---------------------------------------------------------------------------
# Default: OpenAI-compatible HTTP client
# ---------------------------------------------------------------------------

class OpenAICompatibleProvider(LLMProvider):
    """
    Calls any OpenAI-compatible /chat/completions endpoint.
    Works with OpenAI, Azure OpenAI, Anthropic (via compatibility layer),
    or any local proxy that speaks the same protocol.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        if not api_key:
            raise LLMError(
                "LLM_API_KEY is not configured. "
                "Set it in backend/.env to enable compliance evaluation.",
                category="missing_api_key_configuration",
            )
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> str:
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens if max_tokens is None else max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"

        started = perf_counter()
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                for attempt in range(_MAX_503_RETRIES + 1):
                    resp = await client.post(url, json=payload, headers=headers)
                    if resp.status_code != 503 or attempt >= _MAX_503_RETRIES:
                        break
                    retry_delay = _transient_503_retry_delay(resp.headers)
                    if retry_delay is None:
                        logger.warning(
                            "LLM provider returned HTTP 503 with retry-after beyond the bounded wait; "
                            "not retrying http_status=503 retry_count=%s",
                            attempt + 1,
                        )
                        break
                    logger.warning(
                        "LLM provider returned transient HTTP 503; retrying once "
                        "http_status=503 retry_count=%s wait_seconds=%.3f",
                        attempt + 1,
                        retry_delay,
                    )
                    await asyncio.sleep(retry_delay)
        except httpx.RequestError as exc:
            category, cause_type = _request_failure_category(exc)
            logger.warning(
                "LLM request failed elapsed_seconds=%.2f category=%s error_type=%s cause_type=%s",
                perf_counter() - started,
                category,
                type(exc).__name__,
                cause_type,
            )
            raise LLMError(
                f"LLM request failed ({category}).",
                category=category,
                cause_type=type(exc).__name__,
            ) from exc

        logger.info(
            "LLM request completed elapsed_seconds=%.2f http_status=%s",
            perf_counter() - started,
            resp.status_code,
        )
        rate_limit_headers = _rate_limit_header_metadata(resp.headers)
        header_log = logger.warning if resp.status_code >= 400 else logger.info
        header_log(
            "LLM rate-limit response headers http_status=%s metadata=%s",
            resp.status_code,
            rate_limit_headers,
        )
        if resp.status_code != 200:
            logger.warning(
                "LLM HTTP error response http_status=%s body=%s",
                resp.status_code,
                _safe_http_error_body(resp),
            )

        try:
            data = resp.json()
        except (json.JSONDecodeError, ValueError) as exc:
            _log_response_metadata(
                status_code=resp.status_code,
                model=self._model,
            )
            if resp.status_code != 200:
                category = _http_failure_category(resp.status_code)
                _log_provider_failure(
                    category=category,
                    http_status=resp.status_code,
                    cause_type=type(exc).__name__,
                )
                raise LLMError(
                    f"LLM provider returned HTTP {resp.status_code} ({category}) with a non-JSON response.",
                    category=category,
                    http_status=resp.status_code,
                    cause_type=type(exc).__name__,
                    rate_limit_headers=rate_limit_headers,
                ) from exc
            _log_provider_failure(category="invalid_json_response", cause_type=type(exc).__name__)
            raise LLMError(
                "LLM provider returned an invalid JSON response.",
                category="invalid_json_response",
                cause_type=type(exc).__name__,
            ) from exc

        error_object_exists = (
            isinstance(data, dict) and isinstance(data.get("error"), dict)
        )
        if resp.status_code != 200:
            category = _http_failure_category(resp.status_code)
            provider_error_code = _safe_provider_error_code(data)
            if provider_error_code == "model_not_found":
                category = "invalid_model"
            elif provider_error_code == "insufficient_quota":
                category = "quota_exhausted"
            elif provider_error_code == "rate_limit_exceeded":
                category = "rate_limit"
            _log_response_metadata(
                status_code=resp.status_code,
                model=self._model,
                error_object_exists=error_object_exists,
            )
            _log_provider_failure(
                category=category,
                http_status=resp.status_code,
                provider_error_code=provider_error_code,
            )
            raise LLMError(
                f"LLM provider returned HTTP {resp.status_code} ({category}).",
                category=category,
                http_status=resp.status_code,
                provider_error_code=provider_error_code,
                rate_limit_headers=rate_limit_headers,
            )

        if not isinstance(data, dict):
            _log_response_metadata(
                status_code=resp.status_code,
                model=self._model,
            )
            _log_provider_failure(category="invalid_response_object")
            raise LLMError(
                "LLM provider returned an invalid response object.",
                category="invalid_response_object",
            )

        if error_object_exists:
            _log_response_metadata(
                status_code=resp.status_code,
                model=str(data.get("model", self._model)),
                error_object_exists=True,
            )
            _log_provider_failure(category="provider_error_object")
            raise LLMError(
                "LLM provider returned an error object.",
                category="provider_error_object",
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            _log_response_metadata(
                status_code=resp.status_code,
                model=str(data.get("model", self._model)),
            )
            _log_provider_failure(category="missing_assistant_choice")
            raise LLMError(
                "LLM provider returned no assistant choice.",
                category="missing_assistant_choice",
            )

        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            _log_response_metadata(
                status_code=resp.status_code,
                model=str(data.get("model", self._model)),
                finish_reason=choice.get("finish_reason"),
            )
            _log_provider_failure(category="missing_assistant_message")
            raise LLMError(
                "LLM provider returned no assistant message.",
                category="missing_assistant_message",
            )

        content = message.get("content")
        finish_reason = choice.get("finish_reason")
        returned_model = data.get("model", self._model)
        _log_response_metadata(
            status_code=resp.status_code,
            model=str(returned_model),
            finish_reason=finish_reason,
            message=message,
            error_object_exists=error_object_exists,
        )

        if finish_reason == "length":
            _log_provider_failure(
                category="output_truncated",
                http_status=resp.status_code,
                finish_reason=str(finish_reason),
            )
            raise LLMError(
                "LLM provider exhausted its output token limit (finish_reason=length). Increase the request output budget.",
                category="output_truncated",
                http_status=resp.status_code,
                finish_reason=str(finish_reason),
            )
        if not isinstance(content, str) or not content.strip():
            _log_provider_failure(category="empty_assistant_content")
            raise LLMError(
                "LLM provider returned no usable assistant content.",
                category="empty_assistant_content",
            )
        return LLMResponse(
            content,
            http_status=resp.status_code,
            finish_reason=_safe_finish_reason(finish_reason),
        )


# ---------------------------------------------------------------------------
# Ollama provider (local inference — no API key required)
# ---------------------------------------------------------------------------

class OllamaProvider(LLMProvider):
    """
    Calls a locally running Ollama instance via POST /api/chat.

    Ollama's /api/chat accepts system+user messages in the same format as
    OpenAI but is a distinct endpoint with a different response schema.
    It does not require an API key.

    Docs: https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-chat-completion
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._timeout = timeout

    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> str:
        return await self._chat(
            system_prompt, user_message, max_tokens=max_tokens, json_schema=None
        )

    async def chat_json(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
        json_schema: dict | None = None,
    ) -> str:
        """Request Ollama's constrained JSON output mode for structured stages."""
        return await self._chat(
            system_prompt,
            user_message,
            max_tokens=max_tokens,
            json_schema=json_schema or "json",
        )

    async def _chat(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None,
        json_schema: dict | str | None,
    ) -> str:
        """
        Send a chat completion request to Ollama and return the reply text.

        Ollama /api/chat request body:
          {
            "model": "<model>",
            "messages": [{"role": "system", "content": "..."}, ...],
            "stream": false,
            "options": {"temperature": 0.0, "num_predict": <max_tokens>}
          }

        Ollama /api/chat response body (stream=false):
          {
            "model": "...",
            "message": {"role": "assistant", "content": "..."},
            "done": true,
            "done_reason": "stop" | "length" | ...
          }
        """
        payload: dict = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {"temperature": self._temperature},
        }
        if json_schema is not None:
            payload["format"] = json_schema
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens

        url = f"{self._base_url}/api/chat"
        started = perf_counter()

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, json=payload)
        except httpx.ConnectError as exc:
            logger.warning(
                "Ollama connection failed elapsed_seconds=%.2f url=%s error_type=%s",
                perf_counter() - started,
                url,
                type(exc).__name__,
            )
            raise LLMError(
                f"Cannot connect to Ollama at {self._base_url}. "
                "Ensure Ollama is running: `ollama serve`.",
                category="ollama_unavailable",
                cause_type=type(exc).__name__,
            ) from exc
        except httpx.TimeoutException as exc:
            logger.warning(
                "Ollama request timed out elapsed_seconds=%.2f timeout=%.1f",
                perf_counter() - started,
                self._timeout,
            )
            raise LLMError(
                f"Ollama request timed out after {self._timeout:.0f}s. "
                "The model may still be loading — try again in a moment.",
                category="network_timeout",
                cause_type=type(exc).__name__,
            ) from exc
        except httpx.RequestError as exc:
            category, cause_type = _request_failure_category(exc)
            logger.warning(
                "Ollama request failed elapsed_seconds=%.2f category=%s error_type=%s",
                perf_counter() - started,
                category,
                type(exc).__name__,
            )
            raise LLMError(
                f"Ollama request failed ({category}).",
                category=category,
                cause_type=type(exc).__name__,
            ) from exc

        elapsed = perf_counter() - started
        logger.info(
            "Ollama request completed elapsed_seconds=%.2f http_status=%s",
            elapsed,
            resp.status_code,
        )

        if resp.status_code != 200:
            logger.warning(
                "Ollama HTTP error http_status=%s body_length=%s",
                resp.status_code,
                len(resp.content),
            )
            raise LLMError(
                f"Ollama returned HTTP {resp.status_code}. "
                "Check that the model is available: `ollama list`.",
                category=_http_failure_category(resp.status_code),
                http_status=resp.status_code,
            )

        try:
            data = resp.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise LLMError(
                "Ollama returned a non-JSON response.",
                category="invalid_json_response",
                cause_type=type(exc).__name__,
            ) from exc

        if not isinstance(data, dict):
            raise LLMError(
                "Ollama returned an unexpected response structure.",
                category="invalid_response_object",
            )

        # Ollama surfaces errors as {"error": "..."} with a non-200 status,
        # but some versions send 200 with an error key on model-load failures.
        if "error" in data:
            raise LLMError(
                f"Ollama reported an error. Check `ollama list` for available models.",
                category="provider_error_object",
                http_status=resp.status_code,
            )

        message = data.get("message")
        if not isinstance(message, dict):
            raise LLMError(
                "Ollama response missing 'message' field.",
                category="missing_assistant_message",
            )

        content = message.get("content")
        done_reason = data.get("done_reason")
        finish_reason = _safe_finish_reason(done_reason)

        logger.info(
            "Ollama response metadata model=%s done=%s done_reason=%s "
            "content_present=%s content_type=%s",
            data.get("model", self._model),
            data.get("done"),
            finish_reason,
            content is not None,
            type(content).__name__,
        )

        if done_reason == "length":
            _log_provider_failure(
                category="output_truncated",
                http_status=resp.status_code,
                finish_reason=finish_reason,
            )
            raise LLMError(
                "Ollama exhausted the output token limit (done_reason=length). "
                "Increase num_predict or use a model with a larger context.",
                category="output_truncated",
                http_status=resp.status_code,
                finish_reason=finish_reason,
            )

        if not isinstance(content, str) or not content.strip():
            _log_provider_failure(category="empty_assistant_content")
            raise LLMError(
                "Ollama returned no usable assistant content.",
                category="empty_assistant_content",
            )

        return LLMResponse(
            content,
            http_status=resp.status_code,
            finish_reason=finish_reason,
        )


# ---------------------------------------------------------------------------
# Singleton factory
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Return the shared LLM provider (created on first call).

    Selects the provider based on LLM_PROVIDER_TYPE in settings:
      "ollama"             — local Ollama instance (no API key required)
      "openai_compatible"  — any OpenAI-compatible cloud or proxy endpoint
    """
    s = get_settings()
    provider_type = s.llm_provider_type.strip().lower()

    if provider_type == "ollama":
        logger.info(
            "LLM provider initialized implementation=OllamaProvider "
            "model=%s base_url=%s",
            s.ollama_model,
            s.ollama_base_url,
        )
        return OllamaProvider(
            base_url=s.ollama_base_url,
            model=s.ollama_model,
            temperature=s.llm_temperature,
            timeout=s.ollama_timeout,
        )

    logger.info(
        "LLM provider initialized implementation=OpenAICompatibleProvider "
        "model_configured=%s api_key_configured=%s",
        bool(s.llm_model),
        bool(s.llm_api_key),
    )
    return OpenAICompatibleProvider(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        model=s.llm_model,
        temperature=s.llm_temperature,
        max_tokens=s.llm_max_tokens,
    )
