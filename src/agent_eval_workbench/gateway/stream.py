"""SSE stream accumulation and protocol error detection for the gateway client."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


class StreamProtocolError(RuntimeError):
    """Raised when an HTTP 200 SSE stream reports an error or yields no output."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.status_code = status_code


def extract_output_tokens(usage: Mapping[str, Any] | None) -> int | None:
    for key in ("completion_tokens", "output_tokens"):
        value = (usage or {}).get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _int_status(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
        return value
    if isinstance(value, str) and value.isdigit() and 100 <= int(value) <= 599:
        return int(value)
    return None


def _error_event_status(event: Mapping[str, Any]) -> int | None:
    for source in (event.get("error"), event):
        if not isinstance(source, Mapping):
            continue
        for key in ("status", "status_code", "code"):
            status = _int_status(source.get(key))
            if status is not None:
                return status
    return None


def _error_event_detail(event: Mapping[str, Any]) -> str:
    error = event.get("error")
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str) and message:
            return message
        return json.dumps(dict(error), sort_keys=True, default=str)
    if error is not None:
        return str(error)
    message = event.get("message")
    if isinstance(message, str) and message:
        return message
    return json.dumps(dict(event), sort_keys=True, default=str)


def _is_error_event(event: Mapping[str, Any]) -> bool:
    if event.get("error") is not None:
        return True
    return event.get("type") == "error" or event.get("object") == "error"


class StreamAccumulator:
    def __init__(self, start_time: float) -> None:
        self.start_time = start_time
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.token_times: list[float] = []
        self.malformed_events = 0

    def record_malformed(self) -> None:
        self.malformed_events += 1

    def _decode_event(self, data_text: str, *, prefix: str) -> Mapping[str, Any]:
        try:
            event = json.loads(data_text)
        except ValueError:
            self.record_malformed()
            raise StreamProtocolError(f"{prefix}: {data_text}") from None
        if not isinstance(event, Mapping):
            self.record_malformed()
            raise StreamProtocolError(f"{prefix}: {event!r}") from None
        return event

    @staticmethod
    def _raise_error_event(event: Mapping[str, Any]) -> None:
        status = _error_event_status(event)
        retryable = status == 429 or (status is not None and 500 <= status <= 599)
        raise StreamProtocolError(
            f"stream error event: {_error_event_detail(event)}",
            retryable=retryable,
            status_code=status,
        )

    def consume_data(
        self,
        data_text: str,
        observed_at: float,
        *,
        event_kind: str | None = None,
    ) -> bool:
        """Consume one SSE data payload, returning True when [DONE] is seen."""
        if event_kind == "error":
            if not data_text or data_text == "[DONE]":
                raise StreamProtocolError(
                    f"stream error event: {data_text or 'empty error payload'}"
                )
            event = self._decode_event(data_text, prefix="stream error event")
            self._raise_error_event(event)
        if data_text == "[DONE]":
            return True
        if not data_text:
            return False
        event = self._decode_event(data_text, prefix="malformed stream event")
        if _is_error_event(event):
            self._raise_error_event(event)
        self.consume(event, observed_at)
        return False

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

    def has_output(self) -> bool:
        return bool(self.content_parts or self.reasoning_parts or self.tool_calls)

    def build_result(self, attempts, retry_usage, response_cls):
        ttft_ms: float | None = None
        tpot_ms: float | None = None
        if self.token_times:
            first_token, last_token = self.token_times[0], self.token_times[-1]
            ttft_ms = max(0.0, (first_token - self.start_time) * 1000.0)
            output_tokens = extract_output_tokens(self.usage)
            if output_tokens is not None and output_tokens >= 2:
                tpot_ms = max(0.0, (last_token - first_token) * 1000.0 / (output_tokens - 1))
        ordered_calls = tuple(self.tool_calls[i] for i in sorted(self.tool_calls))
        return response_cls(
            content="".join(self.content_parts) or None,
            reasoning_content="".join(self.reasoning_parts) or None,
            tool_calls=ordered_calls,
            usage=self.usage,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            attempts=attempts,
            retry_usage=tuple(retry_usage),
        )
