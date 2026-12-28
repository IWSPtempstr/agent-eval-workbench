"""Streaming SSE chunk accumulator for zero-blocking `agenteval proxy` passthrough."""

from __future__ import annotations

import codecs
import json
import time
from collections.abc import Mapping
from typing import Any


def _to_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_usage(raw_usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize OpenAI-compatible usage payload into TokenBreakdown fields (None preserved)."""
    if not isinstance(raw_usage, Mapping):
        return None
    inp = _to_int_or_none(raw_usage.get("prompt_tokens", raw_usage.get("input_tokens")))
    out = _to_int_or_none(raw_usage.get("completion_tokens", raw_usage.get("output_tokens")))
    if inp is None and out is None:
        return None
    pd = raw_usage.get("prompt_tokens_details") or {}
    cd = raw_usage.get("completion_tokens_details") or {}
    cached = _to_int_or_none(
        pd.get("cached_tokens", raw_usage.get("cached_input_tokens"))
        if isinstance(pd, Mapping)
        else raw_usage.get("cached_input_tokens")
    )
    reasoning = _to_int_or_none(
        cd.get("reasoning_tokens", raw_usage.get("reasoning_tokens"))
        if isinstance(cd, Mapping)
        else raw_usage.get("reasoning_tokens")
    )
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cached_input_tokens": cached,
        "reasoning_tokens": reasoning,
        "cached_included_in_input": True,
        "reasoning_included_in_output": True,
    }


class SSECollector:
    """Incrementally parses OpenAI-compatible SSE chunks without buffering forwarding."""

    def __init__(self, start_ns: int) -> None:
        self._start_ns = start_ns
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self.ttft_ms: float | None = None
        self._last_token_ns: int | None = None
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.error_message: str | None = None
        self.completed = False
        self.chunk_count = 0

    def feed(self, raw_bytes: bytes) -> None:
        self._buf += self._decoder.decode(raw_bytes)
        self._drain()

    def _drain(self) -> None:
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == "[DONE]":
                self.completed = True
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                self.error_message = self.error_message or "malformed SSE JSON"
                continue
            if not isinstance(obj, Mapping):
                continue
            if obj.get("error"):
                err = obj["error"]
                self.error_message = (
                    str(err.get("message") or err) if isinstance(err, Mapping) else str(err)
                )
                continue
            if isinstance(obj.get("usage"), Mapping):
                self.usage = extract_usage(obj["usage"])
            choices = obj.get("choices") or []
            if not choices:
                continue
            if choices and (choices[0] or {}).get("finish_reason") is not None:
                self.completed = True
            delta = (choices[0] or {}).get("delta") or {}
            if not isinstance(delta, Mapping):
                continue
            now_ns = time.perf_counter_ns()
            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(content, str) and content:
                if self.ttft_ms is None:
                    self.ttft_ms = round((now_ns - self._start_ns) / 1_000_000.0, 2)
                self._last_token_ns = now_ns
                self.content_parts.append(content)
                self.chunk_count += 1
            if isinstance(reasoning, str) and reasoning:
                if self.ttft_ms is None:
                    self.ttft_ms = round((now_ns - self._start_ns) / 1_000_000.0, 2)
                self._last_token_ns = now_ns
                self.reasoning_parts.append(reasoning)
                self.chunk_count += 1
            for tc_delta in delta.get("tool_calls") or []:
                if not isinstance(tc_delta, Mapping):
                    continue
                if self.ttft_ms is None:
                    self.ttft_ms = round((now_ns - self._start_ns) / 1_000_000.0, 2)
                self._last_token_ns = now_ns
                idx = int(tc_delta.get("index", 0))
                slot = self._tool_calls.setdefault(
                    idx, {"id": None, "name": "", "arguments_parts": []}
                )
                if tc_delta.get("id"):
                    slot["id"] = str(tc_delta["id"])
                fn = tc_delta.get("function") or {}
                if isinstance(fn, Mapping):
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments_parts"].append(str(fn["arguments"]))
                self.chunk_count += 1

    def finalize(self, total_ms: float) -> dict[str, Any]:
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf.strip():
            self._buf += "\n"
            self._drain()
        tool_calls = []
        for idx in sorted(self._tool_calls):
            slot = self._tool_calls[idx]
            raw_args = "".join(slot["arguments_parts"])
            tool_calls.append(
                {
                    "id": slot["id"] or f"stream_call_{idx}",
                    "type": "function",
                    "function": {"name": slot["name"], "arguments": raw_args},
                }
            )
        tpot_ms = None
        out_tok = self.usage.get("output_tokens") if self.usage else None
        if self.ttft_ms is not None and out_tok is not None and out_tok > 1:
            decode_ms = max(0.0, total_ms - self.ttft_ms)
            tpot_ms = round(decode_ms / (out_tok - 1), 3)
        elif self.ttft_ms is not None and self.chunk_count > 1 and self._last_token_ns is not None:
            decode_ms = max(0.0, total_ms - self.ttft_ms)
            tpot_ms = round(decode_ms / (self.chunk_count - 1), 3)
        err = self.error_message
        if err is None and not self.completed:
            err = "incomplete SSE stream (missing [DONE]/finish_reason)"
        return {
            "content": "".join(self.content_parts) or None,
            "reasoning_summary": "".join(self.reasoning_parts) or None,
            "tool_calls": tool_calls,
            "usage": self.usage,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": tpot_ms,
            "error_message": err,
        }


__all__ = ["SSECollector", "extract_usage"]
