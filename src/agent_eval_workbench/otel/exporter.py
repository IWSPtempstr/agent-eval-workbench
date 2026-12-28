"""Serialize TrajectoryIR to redacted OTel GenAI span JSONL."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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
    ATTR_TRACE_STEP_COUNT,
    ATTR_TRACE_STEP_IDS,
    ATTR_TRIAL_INDEX,
    OTEL_CACHE_READ_INPUT_TOKENS,
    OTEL_CACHE_WRITE_INPUT_TOKENS,
    OTEL_INPUT_TOKENS,
    OTEL_OUTPUT_TOKENS,
    OTEL_PROVIDER_NAME,
    OTEL_REASONING_OUTPUT_TOKENS,
    _active_redactor,
    _stable_hex,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import TrajectoryIR
from agent_eval_workbench.security import SecretRedactor


def _span_attributes(step: Mapping[str, Any]) -> dict[str, Any]:
    role = str(step.get("role") or "")
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "execute_tool" if role == "tool" else "chat",
        ATTR_STEP_INDEX: step.get("step_index"),
        ATTR_STEP_ACTOR_TYPE: step.get("actor_type"),
        ATTR_STEP_ACTOR_ID: step.get("actor_id"),
        ATTR_STEP_ROLE: role,
    }
    if step.get("content") is not None:
        attrs[ATTR_STEP_CONTENT] = step["content"]
    if step.get("reasoning_summary") is not None:
        attrs[ATTR_STEP_REASONING] = step["reasoning_summary"]
    if step.get("checkpoint_ref") is not None:
        attrs[ATTR_STEP_CHECKPOINT_REF] = step["checkpoint_ref"]

    tokens = step.get("tokens")
    if isinstance(tokens, Mapping):
        if tokens.get("input_tokens") is not None:
            attrs[OTEL_INPUT_TOKENS] = tokens["input_tokens"]
        if tokens.get("output_tokens") is not None:
            attrs[OTEL_OUTPUT_TOKENS] = tokens["output_tokens"]
        if tokens.get("cached_input_tokens") is not None:
            attrs[OTEL_CACHE_READ_INPUT_TOKENS] = tokens["cached_input_tokens"]
        if tokens.get("reasoning_tokens") is not None:
            attrs[OTEL_REASONING_OUTPUT_TOKENS] = tokens["reasoning_tokens"]

    # Embed the already-redacted step mapping; never serialize raw secrets.
    attrs[ATTR_STEP_JSON] = canonical_json(step)
    return attrs


def _trace_identity_attributes(trace_data: Mapping[str, Any]) -> dict[str, Any]:
    raw_steps = trace_data.get("steps")
    steps = (
        [step for step in raw_steps if isinstance(step, Mapping)]
        if isinstance(raw_steps, list)
        else []
    )
    identities = [
        {"step_index": step.get("step_index"), "span_id": step.get("span_id")} for step in steps
    ]
    return {
        ATTR_TRACE_STEP_COUNT: len(identities),
        ATTR_TRACE_STEP_IDS: canonical_json(identities),
    }


def _span_record(
    trace_data: Mapping[str, Any],
    step: Mapping[str, Any],
    *,
    include_trace_metadata: bool,
    span_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    attrs = _span_attributes(step)
    if isinstance(span_metadata, Mapping):
        trace_id = trace_data.get("trace_id")
        span_id = step.get("span_id")
        entry = None
        trace_bucket = span_metadata.get(trace_id) if isinstance(trace_id, str) else None
        if isinstance(trace_bucket, Mapping) and isinstance(span_id, str):
            entry = trace_bucket.get(span_id)
        if not isinstance(entry, Mapping) and isinstance(span_id, str):
            entry = span_metadata.get(span_id)
        if isinstance(entry, Mapping):
            provider_name = entry.get("provider_name")
            if isinstance(provider_name, str) and provider_name.strip():
                attrs[OTEL_PROVIDER_NAME] = provider_name
            cache_write = entry.get("cache_write_input_tokens")
            if cache_write is not None and not isinstance(cache_write, bool):
                attrs[OTEL_CACHE_WRITE_INPUT_TOKENS] = cache_write
    agent_meta = trace_data.get("agent_meta")
    if not isinstance(agent_meta, Mapping):
        agent_meta = {}
    attrs["gen_ai.request.model"] = agent_meta.get("model_name")
    attrs["gen_ai.agent.id"] = agent_meta.get("agent_id")
    attrs["gen_ai.agent.name"] = agent_meta.get("agent_id")
    attrs[ATTR_TASK_ID] = trace_data.get("task_id")
    attrs[ATTR_BENCHMARK] = trace_data.get("benchmark")
    attrs[ATTR_DOMAIN] = trace_data.get("domain")
    attrs[ATTR_TRIAL_INDEX] = trace_data.get("trial_index")
    attrs[ATTR_SEED] = trace_data.get("seed")
    attrs[ATTR_STATUS] = trace_data.get("status")
    if include_trace_metadata:
        attrs[ATTR_TRACE_JSON] = canonical_json(trace_data)
        attrs.update(_trace_identity_attributes(trace_data))

    start = step.get("started_at_ms")
    duration = step.get("duration_ms")
    start_ns = int(start * 1_000_000) if start is not None else None
    end_ns = (
        int((start + duration) * 1_000_000) if start is not None and duration is not None else None
    )
    return {
        "trace_id": trace_data.get("trace_id"),
        "span_id": step.get("span_id"),
        "parent_span_id": None,
        "name": "execute_tool" if step.get("role") == "tool" else "chat",
        "kind": "CLIENT",
        "start_time_unix_nano": start_ns,
        "end_time_unix_nano": end_ns,
        "attributes": attrs,
        "status": {"code": "ERROR" if step.get("error") is not None else "OK"},
    }


def trajectory_to_otel_jsonl(
    trajectory: TrajectoryIR | Mapping[str, Any],
    *,
    redactor: SecretRedactor | None = None,
    extra_literals: Iterable[str] = (),
    span_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Serialize a TrajectoryIR as redacted OTel GenAI span JSONL (one span/step)."""
    active_redactor = _active_redactor(redactor, extra_literals)
    model = (
        trajectory
        if isinstance(trajectory, TrajectoryIR)
        else TrajectoryIR.model_validate(dict(trajectory))
    )
    # Redact the structured model dump before embedding it as JSON strings.
    trace_data: Mapping[str, Any] = active_redactor.redact_obj(model.model_dump(mode="json"))
    raw_steps = trace_data.get("steps")
    steps = raw_steps if isinstance(raw_steps, list) else []
    spans: list[dict[str, Any]] = []
    if steps:
        for position, step in enumerate(steps):
            if not isinstance(step, Mapping):
                continue
            spans.append(
                _span_record(
                    trace_data,
                    step,
                    include_trace_metadata=position == 0,
                    span_metadata=span_metadata,
                )
            )
    else:
        agent_meta = trace_data.get("agent_meta")
        if not isinstance(agent_meta, Mapping):
            agent_meta = {}
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": agent_meta.get("model_name"),
            "gen_ai.agent.id": agent_meta.get("agent_id"),
            ATTR_TASK_ID: trace_data.get("task_id"),
            ATTR_BENCHMARK: trace_data.get("benchmark"),
            ATTR_DOMAIN: trace_data.get("domain"),
            ATTR_TRIAL_INDEX: trace_data.get("trial_index"),
            ATTR_SEED: trace_data.get("seed"),
            ATTR_STATUS: trace_data.get("status"),
        }
        attrs[ATTR_TRACE_JSON] = canonical_json(trace_data)
        attrs.update(_trace_identity_attributes(trace_data))
        spans.append(
            {
                "trace_id": trace_data.get("trace_id"),
                "span_id": _stable_hex(trace_data.get("trace_id"), "metadata"),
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
