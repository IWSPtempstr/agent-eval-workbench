"""Multi-protocol URL resolution, normalization, and SSE collectors for `agenteval proxy`.

Supports:
- OpenAI Chat Completions (`/v1/chat/completions`)
- Anthropic Messages API (`/v1/messages`)
- OpenAI Responses API (`/v1/responses`)

Preserves frozen TrajectoryIR v1.2.0 invariants and strict `None` propagation.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import secrets
import time
from collections.abc import Mapping
from typing import Any

from agent_eval_workbench.metrics.pricing import PricingTable
from agent_eval_workbench.schemas.primitives import canonical_json

_PROTOCOL_SUFFIXES: dict[str, str] = {
    "/chat/completions": "chat",
    "/messages": "messages",
    "/responses": "responses",
}
_CANONICAL_PATHS: dict[str, str] = {
    "chat": "/v1/chat/completions",
    "messages": "/v1/messages",
    "responses": "/v1/responses",
}


def detect_protocol(path: str) -> str | None:
    """Return 'chat' | 'messages' | 'responses' for a supported proxy request path."""
    clean = path.rstrip("/")
    for suffix, proto in _PROTOCOL_SUFFIXES.items():
        if clean == suffix or clean == f"/v1{suffix}":
            return proto
    return None


def resolve_upstream_url(base_url: str, protocol: str) -> str:
    """Resolve upstream target URL for `protocol` with single-protocol pinning.

    - Root URL (`https://host`) or `/v1` prefix (`https://host/v1`): appends the
      canonical path for `protocol`, deduplicating `/v1`.
    - Full endpoint URL ending in `/chat/completions`, `/messages`, or `/responses`:
      pins the proxy to that single protocol and raises ValueError on mismatch.
    """
    clean = base_url.strip().rstrip("/")
    if not clean.startswith(("http://", "https://")):
        raise ValueError(f"upstream URL must start with http:// or https://, got {base_url!r}")
    if protocol not in _CANONICAL_PATHS:
        raise ValueError(f"unsupported protocol: {protocol!r}")
    for suffix, pinned_proto in _PROTOCOL_SUFFIXES.items():
        if clean.endswith(suffix):
            if pinned_proto != protocol:
                raise ValueError(
                    f"upstream URL is pinned to protocol {pinned_proto!r} "
                    f"and cannot serve {protocol!r} requests"
                )
            return clean
    if clean.endswith("/v1"):
        return f"{clean}/{protocol_leaf(protocol)}"
    return f"{clean}{_CANONICAL_PATHS[protocol]}"


def protocol_leaf(protocol: str) -> str:
    return _CANONICAL_PATHS[protocol].removeprefix("/v1/")


def _to_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_anthropic_usage(
    raw_usage: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, int | None]:
    """Normalize Anthropic `/v1/messages` usage into (TokenBreakdown dict, cache_creation)."""
    if not isinstance(raw_usage, Mapping):
        return None, None
    inp = _to_int_or_none(raw_usage.get("input_tokens"))
    out = _to_int_or_none(raw_usage.get("output_tokens"))
    cache_read = _to_int_or_none(raw_usage.get("cache_read_input_tokens"))
    cache_write = _to_int_or_none(raw_usage.get("cache_creation_input_tokens"))
    if inp is None and out is None and cache_read is None and cache_write is None:
        return None, None
    return (
        {
            "input_tokens": inp,
            "output_tokens": out,
            "cached_input_tokens": cache_read,
            "reasoning_tokens": None,
            "cached_included_in_input": False,
            "reasoning_included_in_output": True,
        },
        cache_write,
    )


def extract_responses_usage(raw_usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize OpenAI `/v1/responses` usage into TokenBreakdown dict."""
    if not isinstance(raw_usage, Mapping):
        return None
    inp = _to_int_or_none(raw_usage.get("input_tokens"))
    out = _to_int_or_none(raw_usage.get("output_tokens"))
    in_details = raw_usage.get("input_tokens_details") or {}
    out_details = raw_usage.get("output_tokens_details") or {}
    cached = _to_int_or_none(
        in_details.get("cached_tokens") if isinstance(in_details, Mapping) else None
    )
    reasoning = _to_int_or_none(
        out_details.get("reasoning_tokens") if isinstance(out_details, Mapping) else None
    )
    if inp is None and out is None and cached is None and reasoning is None:
        return None
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cached_input_tokens": cached,
        "reasoning_tokens": reasoning,
        "cached_included_in_input": True,
        "reasoning_included_in_output": True,
    }


def extract_anthropic_system_text(body: Mapping[str, Any]) -> str:
    sys_val = body.get("system")
    if isinstance(sys_val, str):
        return sys_val
    if isinstance(sys_val, list):
        return "\n".join(
            str(b.get("text") or "")
            for b in sys_val
            if isinstance(b, Mapping) and b.get("type") == "text"
        )
    return ""


def normalize_anthropic_messages(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten Anthropic request into messages list preserving tool_result blocks."""
    out: list[dict[str, Any]] = []
    sys_text = extract_anthropic_system_text(body)
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    for msg in body.get("messages") or []:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if isinstance(content, list):
            text_parts: list[str] = []
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif btype == "tool_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id") or ""),
                            "name": "tool",
                            "content": block.get("content"),
                            "is_error": bool(block.get("is_error") is True),
                        }
                    )
            if text_parts:
                out.append({"role": role, "content": "\n".join(text_parts)})
    return out


def parse_anthropic_response(data: Mapping[str, Any]) -> dict[str, Any]:
    """Parse non-streaming Anthropic `/v1/messages` response payload."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in data.get("content") or []:
        if not isinstance(block, Mapping):
            continue
        btype = block.get("type")
        if btype == "text" and isinstance(block.get("text"), str):
            text_parts.append(block["text"])
        elif btype == "thinking" and isinstance(block.get("thinking"), str):
            reasoning_parts.append(block["thinking"])
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": str(block.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or "unknown_tool"),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                }
            )
    usage, cache_write = extract_anthropic_usage(
        data.get("usage") if isinstance(data.get("usage"), Mapping) else None
    )
    return {
        "response_id": str(data["id"]) if data.get("id") else None,
        "content": "".join(text_parts) or None,
        "reasoning_summary": "".join(reasoning_parts) or None,
        "tool_calls": tool_calls,
        "usage": usage,
        "cache_write_tokens": cache_write,
        "completed": data.get("stop_reason") is not None,
    }


def normalize_responses_input(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten OpenAI `/v1/responses` input into normalized messages list."""
    out: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        out.append({"role": "system", "content": instructions})
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        out.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if not isinstance(item, Mapping):
                continue
            itype = item.get("type")
            if itype == "function_call_output":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "name": str(item.get("name") or "tool"),
                        "content": item.get("output"),
                    }
                )
            elif item.get("role"):
                content = item.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        str(c.get("text") or "")
                        for c in content
                        if isinstance(c, Mapping) and isinstance(c.get("text"), str)
                    )
                out.append({"role": str(item["role"]), "content": content})
    return out


def parse_responses_payload(data: Mapping[str, Any]) -> dict[str, Any]:
    """Parse non-streaming OpenAI `/v1/responses` payload."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in data.get("output") or []:
        if not isinstance(item, Mapping):
            continue
        itype = item.get("type")
        if itype == "message":
            for c in item.get("content") or []:
                if (
                    isinstance(c, Mapping)
                    and c.get("type") in {"output_text", "text"}
                    and isinstance(c.get("text"), str)
                ):
                    text_parts.append(c["text"])
        elif itype == "reasoning":
            for s in item.get("summary") or []:
                if isinstance(s, Mapping) and isinstance(s.get("text"), str):
                    reasoning_parts.append(s["text"])
        elif itype == "function_call":
            cid = str(item.get("call_id") or item.get("id") or "")
            tool_calls.append(
                {
                    "id": cid,
                    "item_id": str(item["id"]) if item.get("id") else None,
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or "unknown_tool"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
    usage = extract_responses_usage(
        data.get("usage") if isinstance(data.get("usage"), Mapping) else None
    )
    status = data.get("status")
    return {
        "response_id": str(data["id"]) if data.get("id") else None,
        "content": "".join(text_parts) or None,
        "reasoning_summary": "".join(reasoning_parts) or None,
        "tool_calls": tool_calls,
        "usage": usage,
        "completed": status in {"completed", None} and not data.get("error"),
    }


def _merge_usage(prev: dict[str, Any] | None, nxt: dict[str, Any] | None) -> dict[str, Any] | None:
    if prev is None:
        return dict(nxt) if nxt is not None else None
    if nxt is None:
        return dict(prev)
    merged = dict(prev)
    for k, v in nxt.items():
        if v is not None:
            merged[k] = v
    return merged


class AnthropicSSECollector:
    """Incrementally parses Anthropic `/v1/messages` SSE with incremental UTF-8 decoding."""

    def __init__(self, start_ns: int) -> None:
        self._start_ns = start_ns
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._event: str | None = None
        self.ttft_ms: float | None = None
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._tools: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.cache_write_tokens: int | None = None
        self.response_id: str | None = None
        self.error_message: str | None = None
        self.completed = False
        self.chunk_count = 0

    def _mark_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = round((time.perf_counter_ns() - self._start_ns) / 1_000_000.0, 2)
        self.chunk_count += 1

    def feed(self, raw_bytes: bytes) -> None:
        self._buf += self._decoder.decode(raw_bytes)
        self._drain()

    def _drain(self) -> None:
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line:
                self._event = None
                continue
            if line.startswith("event:"):
                self._event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                self.error_message = self.error_message or "malformed SSE JSON"
                continue
            if not isinstance(obj, Mapping):
                continue
            etype = str(obj.get("type") or self._event or "")
            if etype == "error" or obj.get("error"):
                err = obj.get("error") or obj
                self.error_message = (
                    str(err.get("message") or err) if isinstance(err, Mapping) else str(err)
                )
            elif etype == "message_start":
                msg = obj.get("message") or {}
                if isinstance(msg, Mapping):
                    if msg.get("id"):
                        self.response_id = str(msg["id"])
                    u, cw = extract_anthropic_usage(
                        msg.get("usage") if isinstance(msg.get("usage"), Mapping) else None
                    )
                    self.usage = _merge_usage(self.usage, u)
                    if cw is not None:
                        self.cache_write_tokens = cw
            elif etype == "content_block_start":
                idx = int(obj.get("index", 0))
                cb = obj.get("content_block") or {}
                if isinstance(cb, Mapping) and cb.get("type") == "tool_use":
                    self._tools[idx] = {
                        "id": str(cb.get("id") or f"toolu_{idx}"),
                        "name": str(cb.get("name") or ""),
                        "args_parts": [],
                    }
            elif etype == "content_block_delta":
                idx = int(obj.get("index", 0))
                delta = obj.get("delta") or {}
                if isinstance(delta, Mapping):
                    dtype = delta.get("type")
                    if dtype == "text_delta" and isinstance(delta.get("text"), str):
                        self._mark_token()
                        self.content_parts.append(delta["text"])
                    elif dtype == "thinking_delta" and isinstance(delta.get("thinking"), str):
                        self._mark_token()
                        self.reasoning_parts.append(delta["thinking"])
                    elif dtype == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                        self._mark_token()
                        slot = self._tools.setdefault(
                            idx, {"id": f"toolu_{idx}", "name": "", "args_parts": []}
                        )
                        slot["args_parts"].append(delta["partial_json"])
            elif etype == "message_delta":
                u, cw = extract_anthropic_usage(
                    obj.get("usage") if isinstance(obj.get("usage"), Mapping) else None
                )
                self.usage = _merge_usage(self.usage, u)
                if cw is not None:
                    self.cache_write_tokens = cw
            elif etype == "message_stop":
                self.completed = True

    def finalize(self, total_ms: float) -> dict[str, Any]:
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf.strip():
            self._buf += "\n"
            self._drain()
        tool_calls = [
            {
                "id": slot["id"],
                "type": "function",
                "function": {"name": slot["name"], "arguments": "".join(slot["args_parts"])},
            }
            for _idx, slot in sorted(self._tools.items())
        ]
        err = self.error_message
        if err is None and not self.completed:
            err = "incomplete SSE stream (missing message_stop)"
        tpot_ms = None
        if self.ttft_ms is not None and self.usage and (self.usage.get("output_tokens") or 0) > 1:
            tpot_ms = round(
                max(0.0, total_ms - self.ttft_ms) / (self.usage["output_tokens"] - 1), 3
            )
        return {
            "response_id": self.response_id,
            "content": "".join(self.content_parts) or None,
            "reasoning_summary": "".join(self.reasoning_parts) or None,
            "tool_calls": tool_calls,
            "usage": self.usage,
            "cache_write_tokens": self.cache_write_tokens,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": tpot_ms,
            "error_message": err,
        }


class ResponsesSSECollector:
    """Incrementally parses OpenAI `/v1/responses` SSE with final-frame deduplication."""

    def __init__(self, start_ns: int) -> None:
        self._start_ns = start_ns
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self.ttft_ms: float | None = None
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._calls: dict[str, dict[str, Any]] = {}
        self._final_payload: Mapping[str, Any] | None = None
        self.usage: dict[str, Any] | None = None
        self.response_id: str | None = None
        self.error_message: str | None = None
        self.completed = False
        self.chunk_count = 0

    def _mark_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = round((time.perf_counter_ns() - self._start_ns) / 1_000_000.0, 2)
        self.chunk_count += 1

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
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                self.error_message = self.error_message or "malformed SSE JSON"
                continue
            if not isinstance(obj, Mapping):
                continue
            etype = str(obj.get("type") or "")
            if etype in {"error", "response.failed"} or obj.get("error"):
                err = obj.get("error") or obj
                self.error_message = (
                    str(err.get("message") or err) if isinstance(err, Mapping) else str(err)
                )
            elif etype == "response.output_text.delta" and isinstance(obj.get("delta"), str):
                self._mark_token()
                self.content_parts.append(obj["delta"])
            elif etype == "response.reasoning_summary_text.delta" and isinstance(
                obj.get("delta"), str
            ):
                self._mark_token()
                self.reasoning_parts.append(obj["delta"])
            elif etype == "response.output_item.added":
                item = obj.get("item") or {}
                if isinstance(item, Mapping) and item.get("type") == "function_call":
                    item_id = str(item.get("id") or "")
                    key = item_id or str(item.get("call_id") or len(self._calls))
                    self._calls[key] = {
                        "item_id": item_id or None,
                        "call_id": str(item.get("call_id") or item_id or key),
                        "name": str(item.get("name") or ""),
                        "args_parts": [],
                    }
            elif etype == "response.function_call_arguments.delta":
                key = str(obj.get("item_id") or obj.get("call_id") or "")
                if key and isinstance(obj.get("delta"), str):
                    self._mark_token()
                    slot = self._calls.setdefault(
                        key, {"item_id": key, "call_id": key, "name": "", "args_parts": []}
                    )
                    slot["args_parts"].append(obj["delta"])
            elif etype == "response.completed":
                resp = obj.get("response")
                if isinstance(resp, Mapping):
                    self._final_payload = resp
                    if resp.get("id"):
                        self.response_id = str(resp["id"])
                    self.usage = _merge_usage(
                        self.usage,
                        extract_responses_usage(
                            resp.get("usage") if isinstance(resp.get("usage"), Mapping) else None
                        ),
                    )
                self.completed = True

    def finalize(self, total_ms: float) -> dict[str, Any]:
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf.strip():
            self._buf += "\n"
            self._drain()
        # Final completed frame deduplicates deltas deterministically
        if self._final_payload is not None:
            parsed = parse_responses_payload(self._final_payload)
            content = parsed["content"] or ("".join(self.content_parts) or None)
            reasoning = parsed["reasoning_summary"] or ("".join(self.reasoning_parts) or None)
            tool_calls = parsed["tool_calls"]
            usage = _merge_usage(self.usage, parsed["usage"])
            response_id = parsed["response_id"] or self.response_id
        else:
            content = "".join(self.content_parts) or None
            reasoning = "".join(self.reasoning_parts) or None
            tool_calls = [
                {
                    "id": slot["call_id"],
                    "item_id": slot["item_id"],
                    "type": "function",
                    "function": {"name": slot["name"], "arguments": "".join(slot["args_parts"])},
                }
                for slot in self._calls.values()
            ]
            usage = self.usage
            response_id = self.response_id
        err = self.error_message
        if err is None and not self.completed:
            err = "incomplete SSE stream (missing response.completed)"
        tpot_ms = None
        if self.ttft_ms is not None and usage and (usage.get("output_tokens") or 0) > 1:
            tpot_ms = round(max(0.0, total_ms - self.ttft_ms) / (usage["output_tokens"] - 1), 3)
        return {
            "response_id": response_id,
            "content": content,
            "reasoning_summary": reasoning,
            "tool_calls": tool_calls,
            "usage": usage,
            "cache_write_tokens": None,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": tpot_ms,
            "error_message": err,
        }


def _strip_bearer(header: str | None) -> str | None:
    if not header:
        return None
    parts = header.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            return {"__raw_arguments__": raw}
    return {}


def _compute_cost(
    model: str,
    usage: Mapping[str, Any] | None,
    pricing: PricingTable | None,
    *,
    cache_write_tokens: int | None = None,
) -> float | None:
    """Return exact USD cost, or None when required usage or pricing is missing."""
    if not usage or pricing is None:
        return None
    entry = pricing.models.get(model)
    if entry is None:
        return None
    inp = usage.get("input_tokens")
    out = usage.get("output_tokens")
    if inp is None or out is None:
        return None
    inp_i = int(inp)
    out_i = int(out)
    cw_i = int(cache_write_tokens) if cache_write_tokens is not None else 0
    if cw_i > 0:
        cw_price = getattr(entry, "cache_write", None)
        if cw_price is None:
            return None
    else:
        cw_price = 0.0
    raw_cached = (
        int(usage["cached_input_tokens"]) if usage.get("cached_input_tokens") is not None else 0
    )
    cached_included = bool(usage.get("cached_included_in_input", entry.cached_included_in_input))
    cached = min(raw_cached, inp_i) if cached_included else raw_cached
    non_cached_inp = max(0, inp_i - cached) if cached_included else inp_i
    raw_reas = int(usage["reasoning_tokens"]) if usage.get("reasoning_tokens") is not None else 0
    reas_included = bool(
        usage.get("reasoning_included_in_output", entry.reasoning_included_in_output)
    )
    reas = min(raw_reas, out_i) if reas_included else raw_reas
    non_reas_out = max(0, out_i - reas) if reas_included else out_i
    return (
        non_cached_inp * entry.input
        + cached * entry.cached_input
        + cw_i * cw_price
        + non_reas_out * entry.output
        + reas * entry.reasoning
    ) / 1_000_000.0


def _derive_trace_id(
    explicit_header: str | None,
    model: str,
    messages: list[Mapping[str, Any]],
    *,
    existing_ids: Mapping[str, Any] | None = None,
    has_continuation_link: bool = False,
) -> str:
    if explicit_header and explicit_header.strip():
        cleaned = "".join(
            ch for ch in explicit_header.strip() if ch.isalnum() or ch in ("-", "_", ".")
        )[:64]
        if cleaned:
            return cleaned
    sys_parts = [
        str(m.get("content") or "")[:512]
        for m in messages
        if isinstance(m, Mapping) and m.get("role") == "system"
    ]
    first_user = next(
        (
            str(m.get("content") or "")[:512]
            for m in messages
            if isinstance(m, Mapping) and m.get("role") == "user"
        ),
        "",
    )
    seed = canonical_json({"model": model, "system": sys_parts, "first_user": first_user})
    base_id = f"px_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:20]}"
    # Isolate independent concurrent turn-0 conversations sharing identical first user prompt
    if existing_ids is not None and base_id in existing_ids and not has_continuation_link:
        return f"px_{secrets.token_hex(10)}"
    return base_id


def _looks_like_tool_error(content: Any) -> bool:
    if isinstance(content, Mapping):
        return bool(content.get("error")) or content.get("status") in {"error", "tool_error"}
    if isinstance(content, str) and content.strip().startswith("{"):
        try:
            parsed = json.loads(content.strip())
            if isinstance(parsed, Mapping):
                return bool(parsed.get("error")) or parsed.get("status") in {"error", "tool_error"}
        except json.JSONDecodeError:
            pass
    return False


def _sum_optional_ints(values: list[int | None]) -> int | None:
    if not values or any(v is None for v in values):
        return None
    return sum(v for v in values if v is not None)


__all__ = [
    "_compute_cost",
    "_derive_trace_id",
    "_looks_like_tool_error",
    "_parse_json_args",
    "_strip_bearer",
    "_sum_optional_ints",
    "AnthropicSSECollector",
    "ResponsesSSECollector",
    "detect_protocol",
    "extract_anthropic_system_text",
    "extract_anthropic_usage",
    "extract_responses_usage",
    "normalize_anthropic_messages",
    "normalize_responses_input",
    "parse_anthropic_response",
    "parse_responses_payload",
    "resolve_upstream_url",
]
