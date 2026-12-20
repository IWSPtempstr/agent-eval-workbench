"""Shared OTel/Messages validation sets, coercion helpers, and record parsers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.schemas.trajectory import (
    EnvStateSnapshotRef,
    StepErrorInfo,
    ToolCallRecord,
    ToolOutputRecord,
)

_ADAPTER_TYPES = frozenset(
    {
        "harness",
        "reference",
        "callable",
        "langgraph",
        "openai_agents",
        "subprocess_stdio",
        "subprocess_http",
        "passive_otel",
        "passive_messages",
    }
)
_BENCHMARKS = frozenset({"tau2-bench", "who-and-when", "custom"})
_STATUSES = frozenset(
    {
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault",
    }
)
_ACTOR_TYPES = frozenset({"system", "user_simulator", "human_user", "agent", "tool_env"})
_ROLES = frozenset({"system", "user", "assistant", "tool"})
_OUTPUT_STATUSES = frozenset({"ok", "tool_error", "injected_fault"})
_FAILURE_OUTPUT_STATUSES = frozenset({"failed", "failure", "error", "fault", "exception"})
_COMMIT_STATUSES = frozenset({None, "not_mutating", "committed", "commit_unknown", "not_committed"})
_FAULT_TYPES = frozenset({None, "timeout", "http_503", "corrupted_payload", "rate_limit_429"})
_ERROR_CATEGORIES = frozenset(
    {
        "infra_error",
        "tool_schema_error",
        "tool_execution_error",
        "injected_env_fault",
        "guardrail_violation",
        "simulator_or_env_fault",
    }
)
_USAGE_MAPPING_KEYS = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "prompt_tokens",
        "completion_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
        "cache_read_tokens",
        "reasoning_tokens",
        "reasoning_output_tokens",
        "cached_tokens",
        "cached_included_in_input",
        "reasoning_included_in_output",
    }
)


def _is_nonblank_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _as_nonnegative_int(value: Any) -> int | None:
    parsed = _as_int(value)
    return parsed if parsed is not None and parsed >= 0 else None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _loads_if_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "{[":
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _unwrap_otel_value(value: Any) -> Any:
    """Unwrap OTLP AnyValue wrappers (``{"stringValue": ...}``) when present."""
    if isinstance(value, Mapping) and len(value) == 1:
        key, inner = next(iter(value.items()))
        if key == "stringValue":
            return inner
        if key == "intValue":
            return _as_int(inner)
        if key == "doubleValue":
            return _as_float(inner)
        if key == "boolValue":
            return bool(inner) if inner is not None else None
        if key == "arrayValue" and isinstance(inner, Mapping):
            return [_unwrap_otel_value(v) for v in inner.get("values", [])]
        if key == "kvlistValue" and isinstance(inner, Mapping):
            return {
                item.get("key"): _unwrap_otel_value(item.get("value"))
                for item in inner.get("values", [])
                if isinstance(item, Mapping)
            }
    return value


def _normalize_attributes(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    attrs: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            attrs[str(key)] = _unwrap_otel_value(value)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, Mapping) and "key" in item:
                attrs[str(item["key"])] = _unwrap_otel_value(item.get("value"))
    return attrs


def _parse_tool_calls(raw: Any) -> list[ToolCallRecord]:
    data = _loads_if_json(raw)
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        return []
    records: list[ToolCallRecord] = []
    for position, item in enumerate(data):
        if not isinstance(item, Mapping):
            continue
        call_id = str(item.get("call_id") or item.get("id") or f"call_{position}")
        function = item.get("function") if isinstance(item.get("function"), Mapping) else {}
        tool_name = str(item.get("tool_name") or function.get("name") or item.get("name") or "tool")
        arguments = item.get("arguments")
        if arguments is None:
            arguments = function.get("arguments", {})
        parsed_arguments = _loads_if_json(arguments)
        if not isinstance(parsed_arguments, Mapping):
            parsed_arguments = {"raw": parsed_arguments} if parsed_arguments else {}
        is_mutating = item.get("is_mutating")
        idempotency_key = item.get("idempotency_key")
        records.append(
            ToolCallRecord(
                call_id=call_id,
                event_order=_as_nonnegative_int(item.get("event_order")),
                tool_name=tool_name,
                arguments=dict(parsed_arguments),
                is_mutating=is_mutating if isinstance(is_mutating, bool) else None,
                idempotency_key=(idempotency_key if isinstance(idempotency_key, str) else None),
            )
        )
    return records


def _parse_tool_outputs(raw: Any) -> list[ToolOutputRecord]:
    data = _loads_if_json(raw)
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        return []
    records: list[ToolOutputRecord] = []
    for item in data:
        if not isinstance(item, Mapping):
            continue
        status = _normalize_output_status(item.get("status"))
        commit_status = item.get("commit_status")
        if commit_status not in _COMMIT_STATUSES:
            commit_status = None
        fault_type = item.get("injected_fault_type")
        if fault_type not in _FAULT_TYPES:
            fault_type = None
        records.append(
            ToolOutputRecord(
                call_id=str(item.get("call_id") or item.get("id") or "call"),
                event_order=_as_nonnegative_int(item.get("event_order")),
                tool_name=str(item.get("tool_name") or item.get("name") or "tool"),
                status=status,
                commit_status=commit_status,
                output=item.get("output"),
                injected_fault_type=fault_type,
            )
        )
    return records


def _parse_snapshot(raw: Any) -> EnvStateSnapshotRef | None:
    data = _loads_if_json(raw)
    if not isinstance(data, Mapping):
        return None
    try:
        return EnvStateSnapshotRef.model_validate(dict(data))
    except (ValidationError, TypeError, ValueError):
        return None


def _parse_error(raw: Any) -> StepErrorInfo | None:
    data = _loads_if_json(raw)
    if not isinstance(data, Mapping):
        return None
    category = data.get("category")
    if category not in _ERROR_CATEGORIES:
        category = None
    code = data.get("code")
    code = code if _is_nonblank_str(code) else None
    message = data.get("message")
    message = message if _is_nonblank_str(message) else None
    retryable = data.get("retryable")
    retryable = retryable if isinstance(retryable, bool) else None
    if category is None and code is None and message is None and retryable is None:
        return None
    return StepErrorInfo(
        category=category,
        code=code,
        message=message,
        retryable=retryable,
    )


def _role_to_actor(role: str) -> str:
    return {
        "system": "system",
        "user": "human_user",
        "assistant": "agent",
        "tool": "tool_env",
    }.get(role, "agent")


def _normalize_role(value: Any) -> str:
    role = str(value or "assistant")
    return role if role in _ROLES else "assistant"


def _normalize_actor_type(value: Any, role: str) -> str:
    if isinstance(value, str) and value in _ACTOR_TYPES:
        return value
    return _role_to_actor(role)


def _normalize_match(value: Any, allowed: frozenset[str], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def _normalize_output_status(value: Any) -> str:
    """Preserve tool failure semantics; reject unknown nonblank statuses."""
    if value is None:
        return "ok"
    if isinstance(value, str):
        normalized = value.strip().lower()
        if not normalized:
            return "ok"
        if normalized in _OUTPUT_STATUSES:
            return normalized
        if normalized in _FAILURE_OUTPUT_STATUSES:
            return "tool_error"
    raise ValueError(f"Unsupported tool output status: {value!r}")


def _extract_otlp_spans(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for resource_span in payload.get("resourceSpans", []):
        if not isinstance(resource_span, Mapping):
            continue
        for scope_span in resource_span.get("scopeSpans", []):
            if not isinstance(scope_span, Mapping):
                continue
            for span in scope_span.get("spans", []):
                if not isinstance(span, Mapping):
                    continue
                normalized = dict(span)
                normalized.setdefault("trace_id", normalized.get("traceId"))
                normalized.setdefault("span_id", normalized.get("spanId"))
                normalized.setdefault("parent_span_id", normalized.get("parentSpanId"))
                normalized.setdefault("start_time_unix_nano", normalized.get("startTimeUnixNano"))
                normalized.setdefault("end_time_unix_nano", normalized.get("endTimeUnixNano"))
                spans.append(normalized)
    return spans


def _iter_raw_spans(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, Path):
        return _iter_raw_spans(payload.read_text(encoding="utf-8"))
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return []
        try:
            parsed_whole = json.loads(text)
        except json.JSONDecodeError:
            parsed_whole = None
        if isinstance(parsed_whole, (Mapping, list)):
            return _iter_raw_spans(parsed_whole)
        spans: list[dict[str, Any]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, Mapping):
                if "resourceSpans" in item:
                    spans.extend(_extract_otlp_spans(item))
                else:
                    spans.append(dict(item))
        return spans
    if isinstance(payload, Mapping):
        if "resourceSpans" in payload:
            return _extract_otlp_spans(payload)
        if "spans" in payload and isinstance(payload["spans"], Sequence):
            return [dict(s) for s in payload["spans"] if isinstance(s, Mapping)]
        return [dict(payload)]
    if isinstance(payload, Iterable):
        collected: list[dict[str, Any]] = []
        for item in payload:
            collected.extend(_iter_raw_spans(item))
        return collected
    raise TypeError(f"Unsupported OTel JSONL payload type: {type(payload).__name__}")
