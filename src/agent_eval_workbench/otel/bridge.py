"""Bidirectional bridge between TrajectoryIR v1.2.0 and OTel GenAI JSONL.

Official OTel GenAI semantic-convention attribute names are used for all
exports.  Legacy aliases are accepted on import only.  Missing values are kept
as ``None`` (never coerced to zero or an empty string), capabilities are
derived from observed evidence, and every export passes through a
:class:`SecretRedactor`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.schemas.trajectory import (
    EnvStateSnapshotRef,
    StepErrorInfo,
    StepRecord,
    TokenBreakdown,
    ToolCallRecord,
    ToolOutputRecord,
    TraceCapabilities,
    TrajectoryIR,
    UsageLedgers,
    canonical_json,
)
from agent_eval_workbench.security import SecretRedactor

OTEL_INPUT_TOKENS = "gen_ai.usage.input_tokens"
OTEL_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
OTEL_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
OTEL_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"
OTEL_CACHE_READ_INPUT_TOKENS_LEGACY = "gen_ai.usage.cache_read_input_tokens"
OTEL_REASONING_OUTPUT_TOKENS_LEGACY = "gen_ai.usage.reasoning_tokens"

_OFFICIAL_TOKEN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        OTEL_INPUT_TOKENS,
        OTEL_OUTPUT_TOKENS,
        OTEL_CACHE_READ_INPUT_TOKENS,
        OTEL_REASONING_OUTPUT_TOKENS,
    }
)
_LEGACY_TOKEN_ATTRIBUTES: frozenset[str] = frozenset(
    {OTEL_CACHE_READ_INPUT_TOKENS_LEGACY, OTEL_REASONING_OUTPUT_TOKENS_LEGACY}
)
_ALL_TOKEN_ATTRIBUTES: frozenset[str] = _OFFICIAL_TOKEN_ATTRIBUTES | _LEGACY_TOKEN_ATTRIBUTES

# Internal extension attributes carry fields OTel GenAI does not standardise.
ATTR_STEP_JSON = "agenteval.step.json"
ATTR_STEP_INDEX = "agenteval.step.index"
ATTR_STEP_ACTOR_TYPE = "agenteval.step.actor_type"
ATTR_STEP_ACTOR_ID = "agenteval.step.actor_id"
ATTR_STEP_ROLE = "agenteval.step.role"
ATTR_STEP_CONTENT = "agenteval.step.content"
ATTR_STEP_REASONING = "agenteval.step.reasoning_summary"
ATTR_STEP_CHECKPOINT_REF = "agenteval.step.checkpoint_ref"
ATTR_TRACE_JSON = "agenteval.trace.json"
ATTR_TASK_ID = "agenteval.task_id"
ATTR_BENCHMARK = "agenteval.benchmark"
ATTR_DOMAIN = "agenteval.domain"
ATTR_TRIAL_INDEX = "agenteval.trial_index"
ATTR_SEED = "agenteval.seed"
ATTR_STATUS = "agenteval.status"

_LEGACY_ALIASES: dict[str, str] = {
    OTEL_CACHE_READ_INPUT_TOKENS_LEGACY: OTEL_CACHE_READ_INPUT_TOKENS,
    OTEL_REASONING_OUTPUT_TOKENS_LEGACY: OTEL_REASONING_OUTPUT_TOKENS,
}


def _active_redactor(
    redactor: SecretRedactor | None,
    extra_literals: Iterable[str],
) -> SecretRedactor:
    if redactor is not None:
        return redactor
    return SecretRedactor(extra_literals=extra_literals)


def _stable_hex(*parts: Any, length: int = 16) -> str:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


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
            normalized = _unwrap_otel_value(value)
            attrs[str(key)] = normalized
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, Mapping) and "key" in item:
                value = _unwrap_otel_value(item.get("value"))
                attrs[str(item["key"])] = value
    return attrs


def _token_attributes(attrs: Mapping[str, Any]) -> dict[str, int | None]:
    """Read token counts using official names first, then legacy aliases."""

    def pick(official: str, legacy: str | None = None) -> int | None:
        if official in attrs:
            return _as_int(attrs.get(official))
        if legacy is not None and legacy in attrs:
            return _as_int(attrs.get(legacy))
        return None

    return {
        "input_tokens": pick(OTEL_INPUT_TOKENS),
        "output_tokens": pick(OTEL_OUTPUT_TOKENS),
        "cached_input_tokens": pick(
            OTEL_CACHE_READ_INPUT_TOKENS, OTEL_CACHE_READ_INPUT_TOKENS_LEGACY
        ),
        "reasoning_tokens": pick(OTEL_REASONING_OUTPUT_TOKENS, OTEL_REASONING_OUTPUT_TOKENS_LEGACY),
    }


def _tokens_from_mapping(raw: Any) -> TokenBreakdown | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    nested_usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else raw
    direct = raw
    details_prompt = (
        nested_usage.get("prompt_tokens_details")
        if isinstance(nested_usage.get("prompt_tokens_details"), Mapping)
        else {}
    )
    details_completion = (
        nested_usage.get("completion_tokens_details")
        if isinstance(nested_usage.get("completion_tokens_details"), Mapping)
        else {}
    )

    def first(*candidates: Any) -> int | None:
        for candidate in candidates:
            parsed = _as_int(candidate)
            if parsed is not None:
                return parsed
        return None

    input_tokens = first(
        direct.get("input_tokens"),
        direct.get("prompt_tokens"),
        nested_usage.get("input_tokens"),
        nested_usage.get("prompt_tokens"),
    )
    output_tokens = first(
        direct.get("output_tokens"),
        direct.get("completion_tokens"),
        nested_usage.get("output_tokens"),
        nested_usage.get("completion_tokens"),
    )
    cached = first(
        direct.get("cached_input_tokens"),
        direct.get("cache_read_input_tokens"),
        direct.get("cache_read_tokens"),
        nested_usage.get("cached_input_tokens"),
        nested_usage.get("cache_read_input_tokens"),
        details_prompt.get("cached_tokens"),
    )
    reasoning = first(
        direct.get("reasoning_tokens"),
        direct.get("reasoning_output_tokens"),
        nested_usage.get("reasoning_tokens"),
        nested_usage.get("reasoning_output_tokens"),
        details_completion.get("reasoning_tokens"),
    )
    if input_tokens is None and output_tokens is None and cached is None and reasoning is None:
        return None
    return TokenBreakdown(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
        reasoning_tokens=reasoning,
    )


def _span_attributes(step: StepRecord) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "execute_tool" if step.role == "tool" else "chat",
        ATTR_STEP_INDEX: step.step_index,
        ATTR_STEP_ACTOR_TYPE: step.actor_type,
        ATTR_STEP_ACTOR_ID: step.actor_id,
        ATTR_STEP_ROLE: step.role,
    }
    if step.content is not None:
        attrs[ATTR_STEP_CONTENT] = step.content
    if step.reasoning_summary is not None:
        attrs[ATTR_STEP_REASONING] = step.reasoning_summary
    if step.checkpoint_ref is not None:
        attrs[ATTR_STEP_CHECKPOINT_REF] = step.checkpoint_ref

    if step.tokens is not None:
        if step.tokens.input_tokens is not None:
            attrs[OTEL_INPUT_TOKENS] = step.tokens.input_tokens
        if step.tokens.output_tokens is not None:
            attrs[OTEL_OUTPUT_TOKENS] = step.tokens.output_tokens
        if step.tokens.cached_input_tokens is not None:
            attrs[OTEL_CACHE_READ_INPUT_TOKENS] = step.tokens.cached_input_tokens
        if step.tokens.reasoning_tokens is not None:
            attrs[OTEL_REASONING_OUTPUT_TOKENS] = step.tokens.reasoning_tokens

    raw_step = step.model_dump(mode="json")
    # Keep tokens canonical in the embedded step as well, and never leak
    # legacy attribute names into exports.
    attrs[ATTR_STEP_JSON] = canonical_json(raw_step)
    return attrs


def _span_record(
    trajectory: TrajectoryIR,
    step: StepRecord,
    *,
    include_trace_metadata: bool,
) -> dict[str, Any]:
    attrs = _span_attributes(step)
    attrs["gen_ai.request.model"] = trajectory.agent_meta.model_name
    attrs["gen_ai.agent.id"] = trajectory.agent_meta.agent_id
    attrs["gen_ai.agent.name"] = trajectory.agent_meta.agent_id
    attrs[ATTR_TASK_ID] = trajectory.task_id
    attrs[ATTR_BENCHMARK] = trajectory.benchmark
    attrs[ATTR_DOMAIN] = trajectory.domain
    attrs[ATTR_TRIAL_INDEX] = trajectory.trial_index
    attrs[ATTR_SEED] = trajectory.seed
    attrs[ATTR_STATUS] = trajectory.status
    if include_trace_metadata:
        attrs[ATTR_TRACE_JSON] = canonical_json(trajectory.model_dump(mode="json"))

    start = step.started_at_ms
    duration = step.duration_ms
    start_ns = int(start * 1_000_000) if start is not None else None
    end_ns = (
        int((start + duration) * 1_000_000) if start is not None and duration is not None else None
    )
    span: dict[str, Any] = {
        "trace_id": trajectory.trace_id,
        "span_id": step.span_id,
        "parent_span_id": None,
        "name": "execute_tool" if step.role == "tool" else "chat",
        "kind": "CLIENT",
        "start_time_unix_nano": start_ns,
        "end_time_unix_nano": end_ns,
        "attributes": attrs,
        "status": {"code": "ERROR" if step.error is not None else "OK"},
    }
    return span


def trajectory_to_otel_jsonl(
    trajectory: TrajectoryIR | Mapping[str, Any],
    *,
    redactor: SecretRedactor | None = None,
    extra_literals: Iterable[str] = (),
) -> str:
    """Serialize a TrajectoryIR as redacted OTel GenAI span JSONL (one span/step)."""
    active_redactor = _active_redactor(redactor, extra_literals)
    model = (
        trajectory
        if isinstance(trajectory, TrajectoryIR)
        else TrajectoryIR.model_validate(dict(trajectory))
    )
    spans: list[dict[str, Any]] = []
    if model.steps:
        for position, step in enumerate(model.steps):
            spans.append(
                _span_record(
                    model,
                    step,
                    include_trace_metadata=position == 0,
                )
            )
    else:
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model.agent_meta.model_name,
            "gen_ai.agent.id": model.agent_meta.agent_id,
            ATTR_TASK_ID: model.task_id,
            ATTR_BENCHMARK: model.benchmark,
            ATTR_DOMAIN: model.domain,
            ATTR_TRIAL_INDEX: model.trial_index,
            ATTR_SEED: model.seed,
            ATTR_STATUS: model.status,
            ATTR_TRACE_JSON: canonical_json(model.model_dump(mode="json")),
        }
        spans.append(
            {
                "trace_id": model.trace_id,
                "span_id": _stable_hex(model.trace_id, "metadata"),
                "parent_span_id": None,
                "name": "agenteval.metadata",
                "kind": "INTERNAL",
                "start_time_unix_nano": None,
                "end_time_unix_nano": None,
                "attributes": attrs,
                "status": {"code": "OK"},
            }
        )
    sanitized = active_redactor.redact_obj(spans)
    lines = [canonical_json(span) for span in sanitized]
    return "\n".join(lines) + "\n"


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
        text = payload.read_text(encoding="utf-8")
        return _iter_raw_spans(text)
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return []
        try:
            parsed_whole = json.loads(text)
        except json.JSONDecodeError:
            parsed_whole = None
        if isinstance(parsed_whole, Mapping) and "resourceSpans" in parsed_whole:
            return _extract_otlp_spans(parsed_whole)
        if isinstance(parsed_whole, list):
            return _iter_raw_spans(parsed_whole)
        if isinstance(parsed_whole, Mapping) and (
            "attributes" in parsed_whole or "trace_id" in parsed_whole
        ):
            return [dict(parsed_whole)]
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
        records.append(
            ToolCallRecord(
                call_id=call_id,
                event_order=_as_int(item.get("event_order")),
                tool_name=tool_name,
                arguments=dict(parsed_arguments),
                is_mutating=item.get("is_mutating"),
                idempotency_key=item.get("idempotency_key"),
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
        status = item.get("status")
        if status not in {"ok", "tool_error", "injected_fault"}:
            status = "ok"
        records.append(
            ToolOutputRecord(
                call_id=str(item.get("call_id") or item.get("id") or "call"),
                event_order=_as_int(item.get("event_order")),
                tool_name=str(item.get("tool_name") or item.get("name") or "tool"),
                status=status,
                commit_status=item.get("commit_status"),
                output=item.get("output"),
                injected_fault_type=item.get("injected_fault_type"),
            )
        )
    return records


def _parse_snapshot(raw: Any) -> EnvStateSnapshotRef | None:
    data = _loads_if_json(raw)
    if isinstance(data, Mapping):
        try:
            return EnvStateSnapshotRef.model_validate(dict(data))
        except Exception:  # noqa: BLE001 - incomplete external span snapshot
            return None
    return None


def _parse_error(raw: Any) -> StepErrorInfo | None:
    data = _loads_if_json(raw)
    if isinstance(data, Mapping):
        try:
            return StepErrorInfo.model_validate(dict(data))
        except Exception:  # noqa: BLE001
            # Keep partial error info only if category is valid; otherwise wrap message.
            return StepErrorInfo(
                category=None,
                code=str(data.get("code") or "unknown"),
                message=str(data.get("message") or data.get("raw") or ""),
                retryable=data.get("retryable")
                if isinstance(data.get("retryable"), bool)
                else None,
            )
    return None


def _role_to_actor(role: str) -> str:
    return {
        "system": "system",
        "user": "human_user",
        "assistant": "agent",
        "tool": "tool_env",
    }.get(role, "agent")


def _token_breakdown_from_attrs(attrs: Mapping[str, Any]) -> TokenBreakdown | None:
    if not any(key in attrs for key in _ALL_TOKEN_ATTRIBUTES):
        return None
    counts = _token_attributes(attrs)
    return TokenBreakdown(**counts)


def _step_from_span(
    span: Mapping[str, Any],
    attrs: Mapping[str, Any],
    *,
    position: int,
    default_agent_id: str,
) -> StepRecord:
    raw_step = _loads_if_json(attrs.get(ATTR_STEP_JSON))
    base: dict[str, Any] = {}
    if isinstance(raw_step, Mapping):
        base = dict(raw_step)
        base.pop("tokens", None)

    role = str(attrs.get(ATTR_STEP_ROLE) or base.get("role") or "assistant")
    if role not in {"system", "user", "assistant", "tool"}:
        role = "assistant"
    actor_type = attrs.get(ATTR_STEP_ACTOR_TYPE) or base.get("actor_type")
    if actor_type not in {
        "system",
        "user_simulator",
        "human_user",
        "agent",
        "tool_env",
    }:
        actor_type = _role_to_actor(role)
    span_id = str(span.get("span_id") or base.get("span_id") or "")
    if len(span_id) < 8:
        span_id = _stable_hex(span.get("trace_id"), position, span_id)
    step_index = _as_int(attrs.get(ATTR_STEP_INDEX))
    if step_index is None:
        step_index = _as_int(base.get("step_index"))
    if step_index is None:
        step_index = position
    actor_id = str(
        attrs.get(ATTR_STEP_ACTOR_ID) or base.get("actor_id") or default_agent_id or "unknown_actor"
    )
    content = attrs[ATTR_STEP_CONTENT] if ATTR_STEP_CONTENT in attrs else base.get("content")
    reasoning = (
        attrs[ATTR_STEP_REASONING]
        if ATTR_STEP_REASONING in attrs
        else base.get("reasoning_summary")
    )
    checkpoint_ref = (
        attrs[ATTR_STEP_CHECKPOINT_REF]
        if ATTR_STEP_CHECKPOINT_REF in attrs
        else base.get("checkpoint_ref")
    )
    tokens = _token_breakdown_from_attrs(attrs)
    if tokens is None and base.get("tokens") is not None:
        try:
            tokens = TokenBreakdown.model_validate(base["tokens"])
        except Exception:  # noqa: BLE001
            tokens = None

    tool_calls_raw = base.get("tool_calls")
    if base.get("tool_calls"):
        tool_calls = _parse_tool_calls(tool_calls_raw)
    else:
        tool_calls = []
    tool_outputs_raw = base.get("tool_outputs")
    if base.get("tool_outputs"):
        tool_outputs = _parse_tool_outputs(tool_outputs_raw)
    else:
        tool_outputs = []

    pre_snapshot = base.get("pre_state_snapshot")
    if isinstance(pre_snapshot, Mapping):
        parsed_pre = _parse_snapshot(pre_snapshot)
    else:
        parsed_pre = _parse_snapshot(pre_snapshot)
    post_snapshot = base.get("post_state_snapshot")
    parsed_post = _parse_snapshot(post_snapshot)
    error = _parse_error(base.get("error")) if base.get("error") is not None else None

    payload: dict[str, Any] = {
        "step_index": step_index,
        "source_step_index": base.get("source_step_index"),
        "span_id": span_id,
        "actor_type": actor_type,
        "actor_id": actor_id,
        "role": role,
        "content": content,
        "reasoning_summary": reasoning,
        "tool_calls": tool_calls,
        "tool_outputs": tool_outputs,
        "pre_state_snapshot": parsed_pre,
        "post_state_snapshot": parsed_post,
        "checkpoint_ref": checkpoint_ref,
        "started_at_ms": base.get("started_at_ms"),
        "duration_ms": base.get("duration_ms"),
        "tokens": tokens,
        "error": error,
    }
    return StepRecord.model_validate(payload)


def _aggregate_usage(steps: Sequence[StepRecord]) -> UsageLedgers | None:
    inputs = [s.tokens.input_tokens for s in steps if s.tokens is not None]
    outputs = [s.tokens.output_tokens for s in steps if s.tokens is not None]
    known_inputs = [value for value in inputs if value is not None]
    known_outputs = [value for value in outputs if value is not None]
    cached_values = [
        s.tokens.cached_input_tokens
        for s in steps
        if s.tokens is not None and s.tokens.cached_input_tokens is not None
    ]
    reasoning_values = [
        s.tokens.reasoning_tokens
        for s in steps
        if s.tokens is not None and s.tokens.reasoning_tokens is not None
    ]
    if not known_inputs or not known_outputs:
        return None
    total_input = sum(known_inputs)
    total_output = sum(known_outputs)
    agent_tokens = TokenBreakdown(
        input_tokens=total_input,
        output_tokens=total_output,
        cached_input_tokens=sum(cached_values) if cached_values else None,
        reasoning_tokens=sum(reasoning_values) if reasoning_values else None,
    )
    simulator_tokens = TokenBreakdown(
        input_tokens=None,
        output_tokens=None,
        cached_input_tokens=None,
        reasoning_tokens=None,
    )
    return UsageLedgers(agent=agent_tokens, simulator=simulator_tokens)


def otel_jsonl_to_trajectory(
    payload: Any,
    *,
    trace_id: str | None = None,
    task_id: str | None = None,
    benchmark: str | None = None,
    domain: str | None = None,
    trial_index: int | None = None,
    seed: int | None = None,
    agent_id: str | None = None,
    model_name: str | None = None,
    adapter_type: str | None = None,
    status: str | None = None,
) -> TrajectoryIR:
    """Parse OTel GenAI span JSONL (or a span list/OTLP JSON payload) into IR."""
    raw_spans = _iter_raw_spans(payload)
    if not raw_spans:
        raise ValueError("OTel JSONL payload contains no spans")

    spans: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for raw_span in raw_spans:
        attrs = _normalize_attributes(raw_span.get("attributes"))
        spans.append((raw_span, attrs))

    trace_metadata: dict[str, Any] | None = None
    for _, attrs in spans:
        candidate = _loads_if_json(attrs.get(ATTR_TRACE_JSON))
        if isinstance(candidate, Mapping):
            trace_metadata = dict(candidate)
            break

    first_span, first_attrs = spans[0]
    inferred_trace_id = (
        trace_id
        or (trace_metadata or {}).get("trace_id")
        or first_span.get("trace_id")
        or first_span.get("traceId")
        or (first_attrs.get("trace.id") if "trace.id" in first_attrs else None)
    )
    if not inferred_trace_id:
        inferred_trace_id = _stable_hex(canonical_json([attrs for _, attrs in spans]), "trace")
    inferred_trace_id = str(inferred_trace_id)
    if len(inferred_trace_id) < 16:
        inferred_trace_id = _stable_hex(inferred_trace_id, length=32)

    existing_agent_meta = (
        trace_metadata.get("agent_meta")
        if trace_metadata and isinstance(trace_metadata.get("agent_meta"), Mapping)
        else {}
    )
    inferred_agent_id = (
        agent_id
        or existing_agent_meta.get("agent_id")
        or first_attrs.get("gen_ai.agent.id")
        or first_attrs.get("gen_ai.agent.name")
        or "unknown_agent"
    )
    inferred_model_name = (
        model_name
        or existing_agent_meta.get("model_name")
        or first_attrs.get("gen_ai.request.model")
        or first_attrs.get("gen_ai.response.model")
        or "unknown_model"
    )

    steps: list[StepRecord] = []
    for position, (raw_span, attrs) in enumerate(spans):
        if ATTR_TRACE_JSON in attrs and ATTR_STEP_JSON not in attrs:
            # Metadata-only span emitted for a zero-step trajectory.
            continue
        steps.append(
            _step_from_span(
                raw_span,
                attrs,
                position=position,
                default_agent_id=str(inferred_agent_id),
            )
        )

    if trace_metadata is not None:
        base = dict(trace_metadata)
        base["trace_id"] = inferred_trace_id
        base["steps"] = [step.model_dump(mode="json") for step in steps]
        if task_id is not None:
            base["task_id"] = task_id
        if benchmark is not None:
            base["benchmark"] = benchmark
        if domain is not None:
            base["domain"] = domain
        if trial_index is not None:
            base["trial_index"] = trial_index
        if seed is not None:
            base["seed"] = seed
        if status is not None:
            base["status"] = status
        if agent_id is not None or model_name is not None:
            meta = dict(base.get("agent_meta") or {})
            if agent_id is not None:
                meta["agent_id"] = agent_id
            if model_name is not None:
                meta["model_name"] = model_name
            base["agent_meta"] = meta
        return TrajectoryIR.model_validate(base)

    usage_ledgers = _aggregate_usage(steps)
    has_token_usage = usage_ledgers is not None
    has_checkpoints = bool(steps) and all(
        step.checkpoint_ref is not None and step.checkpoint_ref != "" for step in steps
    )
    has_env_state = any(
        step.pre_state_snapshot is not None or step.post_state_snapshot is not None
        for step in steps
    )
    has_actor_attrs = any(
        ATTR_STEP_ACTOR_ID in attrs or ATTR_STEP_ACTOR_TYPE in attrs for _, attrs in spans
    )
    pipeline_edges = [
        (step.pre_state_snapshot.state_hash, step.post_state_snapshot.state_hash)
        for step in steps
        if step.pre_state_snapshot is not None and step.post_state_snapshot is not None
    ]
    initial_state_hash = (
        trace_metadata.get("initial_state_hash")
        if trace_metadata and trace_metadata.get("initial_state_hash")
        else (pipeline_edges[0][0] if has_env_state and pipeline_edges else None)
    )
    terminal_state_hash = (
        trace_metadata.get("terminal_state_hash")
        if trace_metadata and trace_metadata.get("terminal_state_hash")
        else (pipeline_edges[-1][1] if has_env_state and pipeline_edges else None)
    )
    if has_env_state and (initial_state_hash is None or terminal_state_hash is None):
        has_env_state = False
    capabilities = TraceCapabilities(
        has_environment_state=has_env_state,
        has_step_checkpoints=has_checkpoints,
        has_token_usage=has_token_usage,
        has_cost_ledger=False,
        supports_replay=False,
        supports_actor_attribution=has_actor_attrs,
    )
    resolved_benchmark = benchmark or first_attrs.get(ATTR_BENCHMARK) or "custom"
    if resolved_benchmark not in {"tau2-bench", "who-and-when", "custom"}:
        resolved_benchmark = "custom"
    resolved_status = status or first_attrs.get(ATTR_STATUS) or "completed"
    if resolved_status not in {
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault",
    }:
        resolved_status = "completed"
    resolved_adapter = adapter_type or "passive_otel"
    if resolved_adapter not in {
        "harness",
        "reference",
        "callable",
        "langgraph",
        "openai_agents",
        "subprocess_stdio",
        "subprocess_http",
        "passive_otel",
        "passive_messages",
    }:
        resolved_adapter = "passive_otel"
    return TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": inferred_trace_id,
            "task_id": str(task_id or first_attrs.get(ATTR_TASK_ID) or "unknown_task"),
            "benchmark": resolved_benchmark,
            "domain": str(domain or first_attrs.get(ATTR_DOMAIN) or "unknown"),
            "trial_index": _as_int(trial_index)
            if trial_index is not None
            else (_as_int(first_attrs.get(ATTR_TRIAL_INDEX)) or 0),
            "seed": _as_int(seed)
            if seed is not None
            else (_as_int(first_attrs.get(ATTR_SEED)) or 0),
            "capabilities": capabilities.model_dump(mode="json"),
            "agent_meta": {
                "adapter_type": resolved_adapter,
                "agent_id": str(inferred_agent_id),
                "model_name": str(inferred_model_name),
            },
            "steps": [step.model_dump(mode="json") for step in steps],
            "initial_state_hash": initial_state_hash,
            "terminal_state_hash": terminal_state_hash,
            "usage_ledgers": (
                usage_ledgers.model_dump(mode="json") if usage_ledgers is not None else None
            ),
            "runtime_cost_snapshot": None,
            "status": resolved_status,
        }
    )


def _extract_messages(messages: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata: dict[str, Any] = {}
    if isinstance(messages, Path):
        text = messages.read_text(encoding="utf-8")
        return _extract_messages(text)
    if isinstance(messages, str):
        stripped = messages.strip()
        if not stripped:
            return [], {}
        try:
            parsed_any: Any = json.loads(stripped)
        except json.JSONDecodeError:
            parsed_any = [json.loads(line) for line in stripped.splitlines() if line.strip()]
        return _extract_messages(parsed_any)
    if isinstance(messages, Mapping):
        if "messages" in messages and isinstance(messages["messages"], Sequence):
            metadata = {k: v for k, v in messages.items() if k != "messages"}
            return [
                dict(item) for item in messages["messages"] if isinstance(item, Mapping)
            ], metadata
        if "events" in messages and isinstance(messages["events"], Sequence):
            metadata = {k: v for k, v in messages.items() if k != "events"}
            return [
                dict(item) for item in messages["events"] if isinstance(item, Mapping)
            ], metadata
        return [dict(messages)], {}
    if isinstance(messages, Iterable):
        return [dict(item) for item in messages if isinstance(item, Mapping)], metadata
    raise TypeError(f"Unsupported messages payload type: {type(messages).__name__}")


def messages_to_trajectory(
    messages: Any,
    *,
    trace_id: str | None = None,
    task_id: str | None = None,
    benchmark: str | None = None,
    domain: str | None = None,
    trial_index: int = 0,
    seed: int = 0,
    agent_id: str | None = None,
    model_name: str | None = None,
    adapter_type: str = "passive_messages",
    status: str = "completed",
) -> TrajectoryIR:
    """Convert OpenAI-style chat messages JSON/JSONL into a passive TrajectoryIR."""
    entries, metadata = _extract_messages(messages)
    resolved_trace_id = (
        trace_id
        or metadata.get("trace_id")
        or (f"messages-{_stable_hex(canonical_json(entries), length=24)}")
    )
    resolved_trace_id = str(resolved_trace_id)
    if len(resolved_trace_id) < 16:
        resolved_trace_id = _stable_hex(resolved_trace_id, length=32)

    default_agent_id = str(
        agent_id
        or metadata.get("agent_id")
        or next(
            (
                entry.get("name")
                for entry in entries
                if entry.get("role") == "assistant" and entry.get("name")
            ),
            None,
        )
        or "agent_main"
    )
    resolved_model_name = str(
        model_name
        or metadata.get("model_name")
        or next((entry.get("model") for entry in entries if entry.get("model")), "unknown")
    )
    if adapter_type not in {
        "harness",
        "reference",
        "callable",
        "langgraph",
        "openai_agents",
        "subprocess_stdio",
        "subprocess_http",
        "passive_otel",
        "passive_messages",
    }:
        adapter_type = "passive_messages"
    if benchmark not in {None, "tau2-bench", "who-and-when", "custom"}:
        benchmark = "custom"
    if status not in {
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault",
    }:
        status = "completed"

    pending_call_names: dict[str, str] = {}
    steps: list[StepRecord] = []
    for position, entry in enumerate(entries):
        raw_role = str(entry.get("role") or entry.get("actor_type") or "assistant")
        role = {
            "assistant": "assistant",
            "tool": "tool",
            "user": "user",
            "system": "system",
            "developer": "system",
        }.get(raw_role, "assistant")
        actor_type = entry.get("actor_type")
        if actor_type not in {
            "system",
            "user_simulator",
            "human_user",
            "agent",
            "tool_env",
        }:
            actor_type = _role_to_actor(role)

        tool_calls = _parse_tool_calls(entry.get("tool_calls"))
        for call in tool_calls:
            pending_call_names[call.call_id] = call.tool_name

        tool_outputs: list[ToolOutputRecord] = []
        if role == "tool":
            call_id = str(entry.get("tool_call_id") or entry.get("call_id") or "call")
            tool_name = str(
                entry.get("name")
                or entry.get("tool_name")
                or pending_call_names.get(call_id)
                or "tool"
            )
            output_status = entry.get("status")
            if output_status not in {"ok", "tool_error", "injected_fault"}:
                output_status = "ok"
            tool_outputs.append(
                ToolOutputRecord(
                    call_id=call_id,
                    event_order=_as_int(entry.get("event_order")),
                    tool_name=tool_name,
                    status=output_status,
                    commit_status=None,
                    output=entry.get("output", entry.get("content")),
                )
            )

        actor_id = entry.get("actor_id") or entry.get("name")
        if not actor_id:
            if role == "assistant":
                actor_id = default_agent_id
            elif role == "tool":
                actor_id = tool_outputs[0].tool_name if tool_outputs else "tool_env"
            elif role == "system":
                actor_id = "system"
            else:
                actor_id = "user"
        actor_id = str(actor_id)

        content = entry.get("content")
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, Mapping)
                and part.get("type") in {"text", "input_text", "output_text"}
            ]
            content = "".join(text_parts) if text_parts else None
        if content is not None and not isinstance(content, str):
            content = str(content)

        reasoning = entry.get("reasoning_summary")
        if reasoning is None and isinstance(entry.get("reasoning"), str):
            reasoning = entry.get("reasoning")

        tokens = _tokens_from_mapping(entry)
        if tokens is None and isinstance(entry.get("metadata"), Mapping):
            tokens = _tokens_from_mapping(entry["metadata"])
        if tokens is None:
            tokens = None

        error_data = entry.get("error")
        step_error: StepErrorInfo | None = None
        if isinstance(error_data, Mapping):
            step_error = _parse_error(error_data)

        span_id = entry.get("span_id")
        if not span_id or len(str(span_id)) < 8:
            span_id = _stable_hex(resolved_trace_id, position, entry.get("id"), length=16)
        source_step_index = entry.get("source_step_index")
        if source_step_index is None and entry.get("id") is not None:
            source_step_index = entry.get("id")

        steps.append(
            StepRecord.model_validate(
                {
                    "step_index": position,
                    "source_step_index": source_step_index,
                    "span_id": str(span_id),
                    "actor_type": actor_type,
                    "actor_id": actor_id,
                    "role": role,
                    "content": content,
                    "reasoning_summary": reasoning
                    if isinstance(reasoning, str) or reasoning is None
                    else str(reasoning),
                    "tool_calls": [call.model_dump(mode="json") for call in tool_calls],
                    "tool_outputs": [output.model_dump(mode="json") for output in tool_outputs],
                    "pre_state_snapshot": None,
                    "post_state_snapshot": None,
                    "checkpoint_ref": entry.get("checkpoint_ref"),
                    "started_at_ms": _as_float(entry.get("started_at_ms")),
                    "duration_ms": _as_float(entry.get("duration_ms")),
                    "tokens": tokens.model_dump(mode="json") if tokens else None,
                    "error": step_error.model_dump(mode="json") if step_error else None,
                }
            )
        )

    usage_ledgers = _aggregate_usage(steps)
    has_checkpoints = bool(steps) and all(
        step.checkpoint_ref is not None and step.checkpoint_ref != "" for step in steps
    )
    capabilities = TraceCapabilities(
        has_environment_state=False,
        has_step_checkpoints=has_checkpoints,
        has_token_usage=usage_ledgers is not None,
        has_cost_ledger=False,
        supports_replay=False,
        supports_actor_attribution=True,
    )
    resolved_task_id = str(
        task_id or metadata.get("task_id") or f"messages-{resolved_trace_id[:8]}"
    )
    resolved_benchmark = benchmark or metadata.get("benchmark") or "custom"
    resolved_domain = str(domain or metadata.get("domain") or "unknown")
    return TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": resolved_trace_id,
            "task_id": resolved_task_id,
            "benchmark": resolved_benchmark,
            "domain": resolved_domain,
            "trial_index": trial_index,
            "seed": seed,
            "capabilities": capabilities.model_dump(mode="json"),
            "agent_meta": {
                "adapter_type": adapter_type,
                "agent_id": default_agent_id,
                "model_name": resolved_model_name,
            },
            "steps": [step.model_dump(mode="json") for step in steps],
            "initial_state_hash": None,
            "terminal_state_hash": None,
            "usage_ledgers": (
                usage_ledgers.model_dump(mode="json") if usage_ledgers is not None else None
            ),
            "runtime_cost_snapshot": None,
            "status": status,
        }
    )


__all__ = [
    "ATTR_STEP_JSON",
    "ATTR_TRACE_JSON",
    "OTEL_CACHE_READ_INPUT_TOKENS",
    "OTEL_CACHE_READ_INPUT_TOKENS_LEGACY",
    "OTEL_INPUT_TOKENS",
    "OTEL_OUTPUT_TOKENS",
    "OTEL_REASONING_OUTPUT_TOKENS",
    "OTEL_REASONING_OUTPUT_TOKENS_LEGACY",
    "messages_to_trajectory",
    "otel_jsonl_to_trajectory",
    "trajectory_to_otel_jsonl",
]
