"""Resilient OpenAI-compatible HTTP gateway for eval harness LLM calls."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import os
import random
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from agent_eval_workbench.gateway.stream import StreamAccumulator, StreamProtocolError
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

DEFAULT_BASE_URL = "https://api.openai.com/v1"
_REASONING_CONTROL_FIELDS = frozenset(
    "reasoning reasoning_budget reasoning_effort reasoning_summary "
    "include_reasoning thinking".split()
)


class GatewayConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    model: str = "gpt-4o-mini"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    request_timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    backoff_base_s: float = Field(default=0.5, ge=0)
    backoff_max_s: float = Field(default=8.0, ge=0)
    allow_reasoning_effort: bool = False
    reasoning_effort: str | None = None
    offline: bool = False
    cassette_responder: Callable[[dict[str, Any]], Any] | None = None


class GatewayResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, Any] | None = None
    cost_usd: float | None = Field(default=None, ge=0)
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    attempts: int = 1
    retry_usage: tuple[dict[str, Any] | None, ...] = ()
    raw: dict[str, Any] | None = None


class InfraGatewayError(RuntimeError):
    def __init__(self, message, *, attempts=1, retry_usage=(), status_code=None, redactor=None):
        active = redactor or SecretRedactor()
        safe_message = active.redact_text(message)
        super().__init__(safe_message)
        self.message = safe_message
        self.attempts = attempts
        self.retry_count = max(attempts - 1, 0)
        self.status_code = status_code
        self.retry_usage = tuple(
            None if item is None else dict(active.redact_obj(dict(item))) for item in retry_usage
        )


class ContentPolicyError(InfraGatewayError):
    """HTTP 400/502 upstream content-policy / moderation refusal for a single request."""


class ProviderTimeoutError(InfraGatewayError):
    """Exhausted upstream read/request timeout for a single request."""


def is_content_policy_error(status_code: int | None, message: str) -> bool:
    if status_code not in (400, 502):
        return False
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in (
            "content_policy_violation",
            "safety filter: moderation",
            "moderation",
            "flagged as potentially violating",
            "usage policy",
        )
    )


def is_timeout_error(status_code: int | None, message: str) -> bool:
    if status_code is not None and status_code not in (408, 504):
        return False
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in ("readtimeout", "timeoutexception", "timed out", "gateway timeout")
    )


class CassetteMismatchError(RuntimeError):
    """Raised when offline replay cannot match an outgoing gateway request."""


class _AttemptFailure(Exception):
    def __init__(self, message, retryable, status_code=None, usage=None):
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        self.usage = usage


def _valid_tool_call(call: Any) -> bool:
    if not isinstance(call, Mapping) or not call:
        return False
    for key in ("id", "type", "name"):
        value = call.get(key)
        if isinstance(value, str) and value.strip():
            return True
    function = call.get("function")
    return isinstance(function, Mapping) and any(
        isinstance(value, str) and value.strip() for value in function.values()
    )


def _parse_nonstream_body(data):
    if not isinstance(data, Mapping):
        raise ValueError("response body is not an object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("response body has no choices")
    message = choices[0].get("message")
    if not isinstance(message, Mapping) or not message:
        raise ValueError("response message is missing or empty")
    reasoning = message.get("reasoning_content")
    if reasoning is None:
        reasoning = message.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("response reasoning content is not a string")
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        calls = []
    elif not isinstance(raw_calls, list):
        raise ValueError("response message tool_calls is not a list")
    else:
        calls = raw_calls
    tool_calls: list[dict[str, Any]] = []
    for call in calls:
        if not _valid_tool_call(call):
            raise ValueError("response tool call is empty or invalid")
        tool_calls.append(dict(call))
    usage = data.get("usage")
    if usage is not None and not isinstance(usage, Mapping):
        raise ValueError("response usage is not an object")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("response content is not a string")
    content_value = content if content else None
    reasoning_value = reasoning if reasoning else None
    if not content_value and not reasoning_value and not tool_calls:
        raise ValueError("response message has no valid output")
    return {
        "content": content_value,
        "reasoning_content": reasoning_value,
        "tool_calls": tuple(tool_calls),
        "usage": dict(usage) if isinstance(usage, Mapping) else None,
        "raw": dict(data),
    }


def _response_has_output(response: GatewayResponse) -> bool:
    if any(not _valid_tool_call(call) for call in response.tool_calls):
        return False
    return bool(
        (isinstance(response.content, str) and response.content)
        or (isinstance(response.reasoning_content, str) and response.reasoning_content)
        or response.tool_calls
    )


def _materialize_cassette_response(outcome: Mapping[str, Any]) -> GatewayResponse | None:
    """Validate one cassette mapping without leaking parser or Pydantic exception chains."""
    if "choices" in outcome:
        try:
            parsed = _parse_nonstream_body(outcome)
            return GatewayResponse(**parsed, ttft_ms=None, tpot_ms=None)
        except Exception:
            return None
    try:
        return GatewayResponse.model_validate(dict(outcome))
    except Exception:
        return None


def _payload_digest(payload):
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:16]


class GatewayLLMClient:
    def __init__(self, config: GatewayConfig, *, http_client=None, transport=None) -> None:
        if http_client is not None and transport is not None:
            raise ValueError("pass either http_client or transport, not both")
        self.config = config
        key = config.api_key if config.api_key is not None else os.getenv("OPENAI_API_KEY")
        base_url = config.base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = key
        self._redactor = SecretRedactor(extra_literals=[key] if key else [])
        self._owns_http = http_client is None
        self._http_client = http_client or httpx.AsyncClient(
            transport=transport, timeout=config.request_timeout_s, follow_redirects=False
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()

    async def aclose(self):
        if self._owns_http and not self._http_client.is_closed:
            await self._http_client.aclose()

    def build_payload(self, messages, *, stream=False, **overrides):
        payload = {
            "model": self.config.model,
            "messages": [copy.deepcopy(dict(message)) for message in messages],
            "stream": bool(stream),
        }
        allow_reasoning = self.config.allow_reasoning_effort
        if allow_reasoning and self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
        for key, value in overrides.items():
            if value is None:
                continue
            if key == "extra_body":
                if not isinstance(value, Mapping):
                    raise TypeError("extra_body must be a mapping")
                items = value.items()
            else:
                items = ((key, value),)
            for item_key, item_value in items:
                if item_value is None:
                    continue
                if not allow_reasoning and item_key in _REASONING_CONTROL_FIELDS:
                    continue
                payload[item_key] = copy.deepcopy(item_value)
        return payload

    async def complete(self, messages, *, stream=False, **overrides):
        payload = self.build_payload(messages, stream=stream, **overrides)
        if self.config.offline:
            replayed = await self._replay_offline(payload)
            if replayed is None:
                raise CassetteMismatchError(
                    f"offline cassette mismatch: {_payload_digest(payload)}"
                )
            return replayed
        return await self._complete_with_retries(payload, stream=stream)

    async def _replay_offline(self, payload):
        responder = self.config.cassette_responder
        if responder is None:
            return None
        outcome = responder(copy.deepcopy(payload))
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if outcome is None:
            return None
        if isinstance(outcome, GatewayResponse):
            if not _response_has_output(outcome):
                raise CassetteMismatchError("invalid cassette response: no valid output")
            return outcome
        if isinstance(outcome, Mapping):
            if not outcome:
                raise CassetteMismatchError("empty cassette response")
            response = _materialize_cassette_response(outcome)
            if response is None:
                reason = "malformed" if "choices" in outcome else "invalid"
                raise CassetteMismatchError(f"{reason} cassette response")
            if not _response_has_output(response):
                raise CassetteMismatchError("invalid cassette response: no valid output")
            return response
        raise CassetteMismatchError(f"unsupported cassette response: {type(outcome).__name__}")

    async def _complete_with_retries(self, payload, *, stream):
        total_attempts = self.config.max_retries + 1
        retry_usage: list[dict[str, Any] | None] = []
        for attempt_number in range(1, total_attempts + 1):
            try:
                if stream:
                    return await self._stream_once(payload, attempt_number, retry_usage)
                return await self._nonstream_once(payload, attempt_number, retry_usage)
            except _AttemptFailure as failure:
                retry_usage.append(failure.usage)
                if failure.retryable and attempt_number < total_attempts:
                    delay = self._backoff_delay(attempt_number)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                message = f"gateway failed after {attempt_number} attempt(s): {failure.message}"
                if is_content_policy_error(failure.status_code, failure.message):
                    err_cls = ContentPolicyError
                elif is_timeout_error(failure.status_code, failure.message):
                    err_cls = ProviderTimeoutError
                else:
                    err_cls = InfraGatewayError
                raise err_cls(
                    message,
                    attempts=attempt_number,
                    retry_usage=retry_usage,
                    status_code=failure.status_code,
                    redactor=self._redactor,
                ) from None

    def _safe_retry_usage(self, retry_usage):
        return tuple(
            None if item is None else dict(self._redactor.redact_obj(dict(item)))
            for item in retry_usage
        )

    def _backoff_delay(self, failed_attempt):
        base = self.config.backoff_base_s
        if base <= 0:
            return 0.0
        raw = min(self.config.backoff_max_s, base * (2 ** (failed_attempt - 1)))
        return raw * random.uniform(0.5, 1.0)

    def _headers(self, stream):
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def _nonstream_once(self, payload, attempt_number, retry_usage):
        try:
            response = await self._http_client.post(
                self._url,
                json=payload,
                headers=self._headers(False),
                timeout=self.config.request_timeout_s,
            )
        except httpx.RequestError as exc:
            raise _AttemptFailure(f"network error: {type(exc).__name__}: {exc}", True) from exc
        if not 200 <= response.status_code < 300:
            raise self._status_failure(response)
        try:
            data = response.json()
            if not isinstance(data, Mapping):
                raise ValueError("response body is not an object")
            parsed = _parse_nonstream_body(data)
        except ValueError as exc:
            raise _AttemptFailure(
                f"malformed response body: {exc}", False, response.status_code
            ) from exc
        return GatewayResponse(
            **parsed,
            ttft_ms=None,
            tpot_ms=None,
            attempts=attempt_number,
            retry_usage=self._safe_retry_usage(retry_usage),
        )

    async def _stream_once(self, payload, attempt_number, retry_usage):
        accumulator = StreamAccumulator(time.perf_counter())
        try:
            async with self._http_client.stream(
                "POST",
                self._url,
                json=payload,
                headers=self._headers(True),
                timeout=self.config.request_timeout_s,
            ) as response:
                if not 200 <= response.status_code < 300:
                    await response.aread()
                    raise self._status_failure(response)
                event_kind: str | None = None
                async for line in response.aiter_lines():
                    observed_at = time.perf_counter()
                    text = line.strip()
                    if not text:
                        event_kind = None
                        continue
                    if text.startswith("event:"):
                        event_kind = text[6:].strip().lower()
                        continue
                    if not text.startswith("data:"):
                        continue
                    data_text = text[5:].strip()
                    if not data_text and event_kind != "error":
                        continue
                    try:
                        done = accumulator.consume_data(
                            data_text, observed_at, event_kind=event_kind
                        )
                    except StreamProtocolError as exc:
                        raise _AttemptFailure(exc.message, exc.retryable, exc.status_code) from None
                    event_kind = None
                    if done:
                        break
                if not accumulator.has_output():
                    detail = (
                        f"stream ended without valid output ({accumulator.malformed_events} "
                        "malformed event(s))"
                    )
                    raise _AttemptFailure(detail, False, 200)
        except httpx.RequestError as exc:
            raise _AttemptFailure(f"network error: {type(exc).__name__}: {exc}", True) from exc
        return accumulator.build_result(
            attempt_number, self._safe_retry_usage(retry_usage), GatewayResponse
        )

    def _status_failure(self, response):
        status = response.status_code
        try:
            body = response.text
        except (UnicodeDecodeError, httpx.ResponseNotRead):
            body = ""
        usage = None
        try:
            parsed = json.loads(body)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("usage"), Mapping):
                usage = dict(parsed["usage"])
        except (TypeError, ValueError):
            pass
        retryable = status == 429 or 500 <= status <= 599
        safe_body = self._redactor.redact_text(body)
        return _AttemptFailure(f"HTTP {status}: {safe_body[:500]}", retryable, status, usage)
