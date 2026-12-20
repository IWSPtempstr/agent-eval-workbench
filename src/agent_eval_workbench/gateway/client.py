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
    api_key: str | None = None
    request_timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    backoff_base_s: float = Field(default=0.5, ge=0)
    backoff_max_s: float = Field(default=8.0, ge=0)
    allow_reasoning_effort: bool = False
    offline: bool = False
    cassette_responder: Callable[[dict[str, Any]], Any] | None = None


class GatewayResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, Any] | None = None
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


class CassetteMismatchError(RuntimeError):
    """Raised when offline replay cannot match an outgoing gateway request."""


class _AttemptFailure(Exception):
    def __init__(self, message, retryable, status_code=None, usage=None):
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        self.usage = usage


def _extract_output_tokens(usage):
    for key in ("completion_tokens", "output_tokens"):
        value = (usage or {}).get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _parse_nonstream_body(data):
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("response body has no choices")
    message = choices[0].get("message")
    if not isinstance(message, Mapping):
        raise ValueError("response message is not an object")
    reasoning = message.get("reasoning_content")
    if reasoning is None:
        reasoning = message.get("reasoning")
    calls = message.get("tool_calls") or []
    usage = data.get("usage")
    content = message.get("content")
    return {
        "content": content if isinstance(content, str) else None,
        "reasoning_content": reasoning if isinstance(reasoning, str) else None,
        "tool_calls": tuple(dict(call) for call in calls if isinstance(call, Mapping)),
        "usage": dict(usage) if isinstance(usage, Mapping) else None,
        "raw": dict(data),
    }


def _payload_digest(payload):
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:16]


class _StreamAccumulator:
    def __init__(self, start_time):
        self.start_time = start_time
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.token_times: list[float] = []

    def consume(self, event, observed_at):
        usage = event.get("usage")
        if isinstance(usage, Mapping):
            self.usage = dict(usage)
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            return
        delta = choices[0].get("delta")
        if not isinstance(delta, Mapping):
            return
        got_token = False
        content = delta.get("content")
        if isinstance(content, str) and content:
            self.content_parts.append(content)
            got_token = True
        reasoning = delta.get("reasoning_content")
        if reasoning is None:
            reasoning = delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            self.reasoning_parts.append(reasoning)
            got_token = True
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            self._merge_tool_calls(tool_calls)
            got_token = True
        if got_token:
            self.token_times.append(observed_at)

    def _merge_tool_calls(self, fragments):
        for fragment in fragments:
            if not isinstance(fragment, Mapping):
                continue
            index = fragment.get("index")
            if not isinstance(index, int):
                index = len(self.tool_calls)
            entry = self.tool_calls.setdefault(
                index, {"id": None, "type": None, "function": {"name": "", "arguments": ""}}
            )
            if isinstance(fragment.get("id"), str):
                entry["id"] = fragment["id"]
            if isinstance(fragment.get("type"), str):
                entry["type"] = fragment["type"]
            function = fragment.get("function")
            if isinstance(function, Mapping):
                for key in ("name", "arguments"):
                    if isinstance(function.get(key), str):
                        entry["function"][key] += function[key]

    def build_result(self, attempts, retry_usage):
        ttft_ms: float | None = None
        tpot_ms: float | None = None
        if self.token_times:
            first_token, last_token = self.token_times[0], self.token_times[-1]
            ttft_ms = max(0.0, (first_token - self.start_time) * 1000.0)
            output_tokens = _extract_output_tokens(self.usage)
            if output_tokens is None:
                output_tokens = len(self.token_times)
            if output_tokens >= 2:
                tpot_ms = max(0.0, (last_token - first_token) * 1000.0 / (output_tokens - 1))
        ordered_calls = tuple(self.tool_calls[i] for i in sorted(self.tool_calls))
        return GatewayResponse(
            content="".join(self.content_parts) or None,
            reasoning_content="".join(self.reasoning_parts) or None,
            tool_calls=ordered_calls,
            usage=self.usage,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            attempts=attempts,
            retry_usage=tuple(retry_usage),
        )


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
            return outcome
        if isinstance(outcome, Mapping):
            if "choices" in outcome:
                try:
                    parsed = _parse_nonstream_body(outcome)
                except ValueError as exc:
                    raise CassetteMismatchError(f"malformed cassette response: {exc}") from exc
                return GatewayResponse(**parsed, ttft_ms=None, tpot_ms=None)
            return GatewayResponse.model_validate(dict(outcome))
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
                raise InfraGatewayError(
                    message,
                    attempts=attempt_number,
                    retry_usage=retry_usage,
                    status_code=failure.status_code,
                    redactor=self._redactor,
                ) from None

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
            retry_usage=tuple(retry_usage),
        )

    async def _stream_once(self, payload, attempt_number, retry_usage):
        accumulator = _StreamAccumulator(time.perf_counter())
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
                async for line in response.aiter_lines():
                    observed_at = time.perf_counter()
                    text = line.strip()
                    if not text.startswith("data:"):
                        continue
                    data_text = text[5:].strip()
                    if data_text == "[DONE]":
                        break
                    if not data_text:
                        continue
                    try:
                        event = json.loads(data_text)
                    except ValueError:
                        continue
                    if isinstance(event, Mapping):
                        accumulator.consume(event, observed_at)
        except httpx.RequestError as exc:
            raise _AttemptFailure(f"network error: {type(exc).__name__}: {exc}", True) from exc
        return accumulator.build_result(attempt_number, retry_usage)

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
        return _AttemptFailure(f"HTTP {status}: {body[:500]}", retryable, status, usage)
