"""Import chat message transcripts into TrajectoryIR."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.otel.attributes import (
    _aggregate_usage,
    _has_agent_usage,
    _stable_hex,
    _tokens_from_mapping,
)
from agent_eval_workbench.otel.common import (
    _ADAPTER_TYPES,
    _BENCHMARKS,
    _STATUSES,
    _as_float,
    _as_nonnegative_int,
    _is_nonblank_str,
    _normalize_actor_type,
    _normalize_match,
    _normalize_output_status,
    _parse_error,
    _parse_tool_calls,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import (
    StepRecord,
    ToolOutputRecord,
    TraceCapabilities,
    TrajectoryIR,
)

_MESSAGE_ROLE_MAP = {
    "assistant": "assistant",
    "tool": "tool",
    "user": "user",
    "system": "system",
    "developer": "system",
}


def _extract_messages(messages: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata: dict[str, Any] = {}
    if isinstance(messages, Path):
        return _extract_messages(messages.read_text(encoding="utf-8"))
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
            return (
                [dict(item) for item in messages["messages"] if isinstance(item, Mapping)],
                metadata,
            )
        if "events" in messages and isinstance(messages["events"], Sequence):
            metadata = {k: v for k, v in messages.items() if k != "events"}
            return (
                [dict(item) for item in messages["events"] if isinstance(item, Mapping)],
                metadata,
            )
        return [dict(messages)], {}
    if isinstance(messages, Iterable):
        return [dict(item) for item in messages if isinstance(item, Mapping)], metadata
    raise TypeError(f"Unsupported messages payload type: {type(messages).__name__}")


def _message_content(entry: Mapping[str, Any]) -> Any:
    content = entry.get("content")
    if isinstance(content, list):
        text_parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping)
            and part.get("type") in {"text", "input_text", "output_text"}
        ]
        return "".join(text_parts) if text_parts else None
    if content is not None and not isinstance(content, str):
        return str(content)
    return content


def _message_reasoning(entry: Mapping[str, Any]) -> str | None:
    reasoning = entry.get("reasoning_summary")
    if reasoning is None and isinstance(entry.get("reasoning"), str):
        reasoning = entry.get("reasoning")
    if reasoning is None:
        return None
    return reasoning if isinstance(reasoning, str) else str(reasoning)


def _messages_explicit_identity(
    entries: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    agent_id: str | None,
) -> bool:
    if not entries:
        return False
    if _is_nonblank_str(agent_id) or _is_nonblank_str(metadata.get("agent_id")):
        return True
    for entry in entries:
        raw_role = str(entry.get("role") or entry.get("actor_type") or "assistant")
        role = _MESSAGE_ROLE_MAP.get(raw_role, "assistant")
        actor_type = _normalize_actor_type(entry.get("actor_type"), role)
        if role == "tool" or actor_type != "agent":
            continue
        if _is_nonblank_str(entry.get("actor_id")) or _is_nonblank_str(entry.get("name")):
            return True
    return False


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
    """Convert an OpenAI/Anthropic-style messages transcript into IR."""
    entries, metadata = _extract_messages(messages)
    entries_digest = _stable_hex(canonical_json(entries), length=24)
    resolved_trace_id = trace_id or metadata.get("trace_id") or (f"messages-{entries_digest}")
    resolved_trace_id = str(resolved_trace_id)
    if len(resolved_trace_id) < 16:
        resolved_trace_id = _stable_hex(resolved_trace_id, length=32)

    first_assistant_name = next(
        (
            entry.get("name")
            for entry in entries
            if entry.get("role") == "assistant" and entry.get("name")
        ),
        None,
    )
    default_agent_id = str(
        agent_id or metadata.get("agent_id") or first_assistant_name or "agent_main"
    )
    first_model = next((entry.get("model") for entry in entries if entry.get("model")), None)
    resolved_model_name = str(model_name or metadata.get("model_name") or first_model or "unknown")
    resolved_adapter = _normalize_match(
        adapter_type or "passive_messages", _ADAPTER_TYPES, "passive_messages"
    )
    resolved_benchmark = _normalize_match(
        benchmark or metadata.get("benchmark") or "custom",
        _BENCHMARKS,
        "custom",
    )
    resolved_status = _normalize_match(status or "completed", _STATUSES, "completed")

    steps: list[StepRecord] = []
    pending_call_names: dict[str, str] = {}
    for position, entry in enumerate(entries):
        raw_role = str(entry.get("role") or entry.get("actor_type") or "assistant")
        role = _MESSAGE_ROLE_MAP.get(raw_role, "assistant")
        actor_type = _normalize_actor_type(entry.get("actor_type"), role)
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
            output_status = _normalize_output_status(entry.get("status"))
            tool_outputs.append(
                ToolOutputRecord(
                    call_id=call_id,
                    event_order=_as_nonnegative_int(entry.get("event_order")),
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

        tokens = _tokens_from_mapping(entry)
        if tokens is None and isinstance(entry.get("metadata"), Mapping):
            tokens = _tokens_from_mapping(entry["metadata"])
        error_data = entry.get("error")
        step_error = _parse_error(error_data) if isinstance(error_data, Mapping) else None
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
                    "content": _message_content(entry),
                    "reasoning_summary": _message_reasoning(entry),
                    "tool_calls": [call.model_dump(mode="json") for call in tool_calls],
                    "tool_outputs": [output.model_dump(mode="json") for output in tool_outputs],
                    "pre_state_snapshot": None,
                    "post_state_snapshot": None,
                    "checkpoint_ref": entry.get("checkpoint_ref"),
                    "started_at_ms": _as_float(entry.get("started_at_ms")),
                    "duration_ms": _as_float(entry.get("duration_ms")),
                    "tokens": tokens.model_dump(mode="json") if tokens else None,
                    "error": (step_error.model_dump(mode="json") if step_error else None),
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
        has_token_usage=_has_agent_usage(usage_ledgers),
        has_cost_ledger=False,
        supports_replay=False,
        supports_actor_attribution=_messages_explicit_identity(entries, metadata, agent_id),
    )
    return TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": resolved_trace_id,
            "task_id": str(task_id or metadata.get("task_id") or f"messages-{entries_digest}"),
            "benchmark": resolved_benchmark,
            "domain": str(domain or metadata.get("domain") or "unknown"),
            "trial_index": trial_index,
            "seed": seed,
            "capabilities": capabilities.model_dump(mode="json"),
            "agent_meta": {
                "adapter_type": resolved_adapter,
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
            "status": resolved_status,
        }
    )
