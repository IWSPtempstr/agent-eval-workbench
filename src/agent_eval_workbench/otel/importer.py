"""Import OTel GenAI span JSONL or OTLP payloads into TrajectoryIR."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agent_eval_workbench.otel.attributes import (
    ATTR_BENCHMARK,
    ATTR_DOMAIN,
    ATTR_SEED,
    ATTR_STATUS,
    ATTR_STEP_ACTOR_ID,
    ATTR_STEP_ACTOR_TYPE,
    ATTR_STEP_CHECKPOINT_REF,
    ATTR_STEP_CONTENT,
    ATTR_STEP_INDEX,
    ATTR_STEP_JSON,
    ATTR_STEP_REASONING,
    ATTR_STEP_ROLE,
    ATTR_TASK_ID,
    ATTR_TRACE_JSON,
    ATTR_TRIAL_INDEX,
    OTEL_CACHE_WRITE_INPUT_TOKENS,
    OTEL_CACHE_WRITE_INPUT_TOKENS_LEGACY,
    OTEL_PROVIDER_NAME,
    OTEL_PROVIDER_NAME_LEGACY,
    _aggregate_usage,
    _embedded_tokens,
    _has_agent_usage,
    _has_explicit_actor_identity,
    _stable_hex,
    _tokens_from_attrs,
    _validate_embedded_trace,
)
from agent_eval_workbench.otel.common import (
    _ADAPTER_TYPES,
    _BENCHMARKS,
    _STATUSES,
    _as_float,
    _as_int,
    _as_nonnegative_int,
    _is_nonblank_str,
    _iter_raw_spans,
    _loads_if_json,
    _normalize_actor_type,
    _normalize_attributes,
    _normalize_match,
    _normalize_role,
    _parse_error,
    _parse_snapshot,
    _parse_tool_calls,
    _parse_tool_outputs,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import (
    StepRecord,
    TraceCapabilities,
    TrajectoryIR,
)


def _span_trace_ids(
    spans: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> set[str]:
    found: set[str] = set()
    for raw_span, attrs in spans:
        for key in ("trace_id", "traceId"):
            value = raw_span.get(key)
            if _is_nonblank_str(value):
                found.add(value)
        attr_trace_id = attrs.get("trace.id")
        if _is_nonblank_str(attr_trace_id):
            found.add(attr_trace_id)
        trace_metadata = _loads_if_json(attrs.get(ATTR_TRACE_JSON))
        if isinstance(trace_metadata, Mapping):
            metadata_trace_id = trace_metadata.get("trace_id")
            if _is_nonblank_str(metadata_trace_id):
                found.add(metadata_trace_id)
    return found


def _span_actor_id(
    attrs: Mapping[str, Any],
    base: Mapping[str, Any],
    default_agent_id: str,
) -> str:
    for candidate in (
        attrs.get(ATTR_STEP_ACTOR_ID),
        base.get("actor_id"),
        attrs.get("gen_ai.agent.id"),
        attrs.get("gen_ai.agent.name"),
    ):
        if _is_nonblank_str(candidate):
            return candidate
    return default_agent_id or "unknown_actor"


def _span_times(
    span: Mapping[str, Any],
    base: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    started_at_ms = _as_float(base.get("started_at_ms"))
    duration_ms = _as_float(base.get("duration_ms"))
    start_ns = _as_int(span.get("start_time_unix_nano"))
    if start_ns is None:
        start_ns = _as_int(span.get("startTimeUnixNano"))
    end_ns = _as_int(span.get("end_time_unix_nano"))
    if end_ns is None:
        end_ns = _as_int(span.get("endTimeUnixNano"))
    if started_at_ms is None and start_ns is not None:
        started_at_ms = start_ns / 1_000_000
    if duration_ms is None and start_ns is not None and end_ns is not None and end_ns >= start_ns:
        duration_ms = (end_ns - start_ns) / 1_000_000
    return started_at_ms, duration_ms


def _step_from_span(
    span: Mapping[str, Any],
    attrs: Mapping[str, Any],
    *,
    position: int,
    default_agent_id: str,
) -> tuple[StepRecord, bool]:
    raw_step = _loads_if_json(attrs.get(ATTR_STEP_JSON))
    base: dict[str, Any] = dict(raw_step) if isinstance(raw_step, Mapping) else {}

    role = _normalize_role(attrs.get(ATTR_STEP_ROLE) or base.get("role") or "assistant")
    actor_type = _normalize_actor_type(
        attrs.get(ATTR_STEP_ACTOR_TYPE) or base.get("actor_type"), role
    )
    span_id = str(span.get("span_id") or base.get("span_id") or "")
    if len(span_id) < 8:
        span_id = _stable_hex(span.get("trace_id") or span.get("traceId"), position, span_id)
    step_index = _as_int(attrs.get(ATTR_STEP_INDEX))
    if step_index is None:
        step_index = _as_int(base.get("step_index"))
    if step_index is None:
        step_index = position
    actor_id = _span_actor_id(attrs, base, default_agent_id)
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
    tokens = _tokens_from_attrs(attrs, _embedded_tokens(base.get("tokens")))

    tool_calls = _parse_tool_calls(base.get("tool_calls")) if base.get("tool_calls") else []
    tool_outputs = _parse_tool_outputs(base.get("tool_outputs")) if base.get("tool_outputs") else []
    pre_snapshot = _parse_snapshot(base.get("pre_state_snapshot"))
    post_snapshot = _parse_snapshot(base.get("post_state_snapshot"))
    error = _parse_error(base.get("error")) if base.get("error") is not None else None
    started_at_ms, duration_ms = _span_times(span, base)

    step = StepRecord.model_validate(
        {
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
            "pre_state_snapshot": pre_snapshot,
            "post_state_snapshot": post_snapshot,
            "checkpoint_ref": checkpoint_ref,
            "started_at_ms": started_at_ms,
            "duration_ms": duration_ms,
            "tokens": tokens,
            "error": error,
        }
    )
    return step, _has_explicit_actor_identity(attrs, base)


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

    spans: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (raw_span, _normalize_attributes(raw_span.get("attributes"))) for raw_span in raw_spans
    ]
    trace_ids = _span_trace_ids(spans)
    if len(trace_ids) > 1:
        raise ValueError(
            "OTel JSONL payload contains multiple trace IDs: " + ", ".join(sorted(trace_ids))
        )

    trace_metadata: dict[str, Any] | None = None
    trace_attrs: dict[str, Any] | None = None
    for _, attrs in spans:
        candidate = _loads_if_json(attrs.get(ATTR_TRACE_JSON))
        if isinstance(candidate, Mapping):
            trace_metadata = dict(candidate)
            trace_attrs = attrs
            break

    first_span, first_attrs = spans[0]
    inferred_trace_id = (
        trace_id
        or (trace_metadata or {}).get("trace_id")
        or first_span.get("trace_id")
        or first_span.get("traceId")
        or first_attrs.get("trace.id")
        or next(iter(trace_ids), None)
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
    has_explicit_identity = False
    for position, (raw_span, attrs) in enumerate(spans):
        if ATTR_TRACE_JSON in attrs and ATTR_STEP_JSON not in attrs:
            # Metadata-only span emitted for a zero-step trajectory.
            continue
        step, explicit_identity = _step_from_span(
            raw_span,
            attrs,
            position=position,
            default_agent_id=str(inferred_agent_id),
        )
        has_explicit_identity = has_explicit_identity or explicit_identity
        steps.append(step)

    if trace_metadata is not None:
        _validate_embedded_trace(trace_metadata, trace_attrs or {}, steps)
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
    has_token_usage = _has_agent_usage(usage_ledgers)
    has_checkpoints = bool(steps) and all(
        step.checkpoint_ref is not None and step.checkpoint_ref != "" for step in steps
    )
    has_env_state = any(
        step.pre_state_snapshot is not None or step.post_state_snapshot is not None
        for step in steps
    )
    pipeline_edges = [
        (step.pre_state_snapshot.state_hash, step.post_state_snapshot.state_hash)
        for step in steps
        if step.pre_state_snapshot is not None and step.post_state_snapshot is not None
    ]
    initial_state_hash = pipeline_edges[0][0] if has_env_state and pipeline_edges else None
    terminal_state_hash = pipeline_edges[-1][1] if has_env_state and pipeline_edges else None
    if has_env_state and (initial_state_hash is None or terminal_state_hash is None):
        has_env_state = False
    capabilities = TraceCapabilities(
        has_environment_state=has_env_state,
        has_step_checkpoints=has_checkpoints,
        has_token_usage=has_token_usage,
        has_cost_ledger=False,
        supports_replay=False,
        supports_actor_attribution=has_explicit_identity,
    )
    resolved_benchmark = _normalize_match(
        benchmark or first_attrs.get(ATTR_BENCHMARK) or "custom",
        _BENCHMARKS,
        "custom",
    )
    resolved_status = _normalize_match(
        status or first_attrs.get(ATTR_STATUS) or "completed",
        _STATUSES,
        "completed",
    )
    resolved_adapter = _normalize_match(
        adapter_type or "passive_otel", _ADAPTER_TYPES, "passive_otel"
    )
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


def extract_otel_span_metadata(payload: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """Collect JSON-safe OTel GenAI v0.1.0 companion span metadata from span payloads.

    Returns ``{trace_id: {span_id: {"provider_name": str | None,
    "cache_write_input_tokens": int | None}}}``. Spans without either a provider
    name or cache-write attribute are omitted so legacy bundles remain unchanged.
    """

    raw_spans = _iter_raw_spans(payload)
    metadata: dict[str, dict[str, dict[str, Any]]] = {}
    for position, raw_span in enumerate(raw_spans):
        attrs = _normalize_attributes(raw_span.get("attributes"))
        provider_present = OTEL_PROVIDER_NAME in attrs or OTEL_PROVIDER_NAME_LEGACY in attrs
        write_present = (
            OTEL_CACHE_WRITE_INPUT_TOKENS in attrs or OTEL_CACHE_WRITE_INPUT_TOKENS_LEGACY in attrs
        )
        if not provider_present and not write_present:
            continue
        raw_step = _loads_if_json(attrs.get(ATTR_STEP_JSON))
        base: dict[str, Any] = dict(raw_step) if isinstance(raw_step, Mapping) else {}
        trace_metadata = _loads_if_json(attrs.get(ATTR_TRACE_JSON))
        if isinstance(trace_metadata, Mapping) and _is_nonblank_str(trace_metadata.get("trace_id")):
            trace_id = str(trace_metadata["trace_id"])
        else:
            trace_id = None
            for key in ("trace_id", "traceId"):
                value = raw_span.get(key)
                if _is_nonblank_str(value):
                    trace_id = value
                    break
            if trace_id is None and _is_nonblank_str(attrs.get("trace.id")):
                trace_id = attrs.get("trace.id")
        if not trace_id:
            trace_id = _stable_hex(raw_span.get("trace_id") or raw_span.get("traceId"), "trace")
        span_id = str(
            raw_span.get("span_id") or raw_span.get("spanId") or base.get("span_id") or ""
        )
        if len(span_id) < 8:
            span_id = _stable_hex(
                raw_span.get("trace_id") or raw_span.get("traceId"), position, span_id
            )
        provider_name: str | None = None
        if OTEL_PROVIDER_NAME in attrs:
            raw_provider = attrs.get(OTEL_PROVIDER_NAME)
            provider_name = raw_provider if _is_nonblank_str(raw_provider) else None
        elif OTEL_PROVIDER_NAME_LEGACY in attrs:
            raw_provider = attrs.get(OTEL_PROVIDER_NAME_LEGACY)
            provider_name = raw_provider if _is_nonblank_str(raw_provider) else None
        cache_write: int | None = None
        if OTEL_CACHE_WRITE_INPUT_TOKENS in attrs:
            cache_write = _as_nonnegative_int(attrs.get(OTEL_CACHE_WRITE_INPUT_TOKENS))
        elif OTEL_CACHE_WRITE_INPUT_TOKENS_LEGACY in attrs:
            cache_write = _as_nonnegative_int(attrs.get(OTEL_CACHE_WRITE_INPUT_TOKENS_LEGACY))
        trace_bucket = metadata.setdefault(str(trace_id), {})
        if span_id in trace_bucket:
            raise ValueError(
                f"duplicate OTel span metadata for trace_id={trace_id!r}, span_id={span_id!r}"
            )
        trace_bucket[span_id] = {
            "provider_name": provider_name,
            "cache_write_input_tokens": cache_write,
        }
    return metadata
