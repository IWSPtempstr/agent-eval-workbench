"""Shared judge evidence models, parsing, and strict anchoring validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel

JudgeVerdict = Literal["pass", "fail", "ungradable"]
JudgeMode = Literal["A", "B"]

_ASSISTANT_SOURCES = {
    "assistant",
    "agent",
    "assistant_content",
    "assistant_text",
    "assistant_response",
    "agent_output",
    "model",
    "final_answer",
}
_TOOL_SOURCES = {
    "tool",
    "tool_output",
    "tool_outputs",
    "tool_log",
    "tool_logs",
    "observation",
    "observations",
    "tool_result",
    "tool_results",
}
_TOOL_OUTPUT_KEYS = ("tool_outputs", "tool_logs", "tool_results", "observations", "tool_output")
_METADATA_KEYS = frozenset(
    {
        "call_id",
        "tool_name",
        "status",
        "commit_status",
        "span_id",
        "trace_id",
        "step_index",
        "step",
        "role",
        "actor_type",
        "timestamp",
        "duration_ms",
        "metadata",
    }
)


class EvidenceAnchor(StrictImmutableModel):
    """Auditable step/quote pointer supporting a Layer 2 pass verdict."""

    step_index: int
    quote: str
    source: str | None = None
    field: str | None = None
    tool_name: str | None = None
    call_id: str | None = None
    note: str | None = None


class Layer2JudgeResult(StrictImmutableModel):
    """Evidence-first Layer 2 judgment with explicit ungradable rejection states."""

    mode: JudgeMode | None = None
    evidence_anchors: list[EvidenceAnchor] = Field(default_factory=list)
    rationale: str | None = None
    verdict: JudgeVerdict
    ungradable_reason: str | None = None
    workbench_passed: bool | None = None
    invalid_unanchored_verdict: bool = False
    rubric_results: list[Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_verdict(self) -> Layer2JudgeResult:
        if self.verdict == "ungradable":
            if not self.ungradable_reason or not self.ungradable_reason.strip():
                raise ValueError("ungradable verdict requires non-empty ungradable_reason")
            if self.workbench_passed is not None:
                raise ValueError("ungradable verdict requires workbench_passed=None")
        elif self.ungradable_reason is not None:
            raise ValueError("ungradable_reason only valid for ungradable verdict")
        elif self.workbench_passed is not None and self.workbench_passed is not (
            self.verdict == "pass"
        ):
            raise ValueError("verdict contradicts workbench_passed")
        return self

    @property
    def passed(self) -> bool | None:
        return self.workbench_passed


@dataclass(frozen=True)
class _Region:
    source: str
    text: str
    tool_name: str | None = None
    call_id: str | None = None


@dataclass(frozen=True)
class _ToolRecord:
    tool_name: str | None
    call_id: str | None
    output: Any
    has_output: bool


def field_of(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return next((obj[name] for name in names if obj.get(name) is not None), default)
    return next((v for n in names if (v := getattr(obj, n, None)) is not None), default)


def to_payload(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): json_value(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except TypeError:
            return obj.model_dump()
    return obj


def json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "model_dump"):
        return to_payload(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def normalize_mode(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = {1: "A", 2: "B"}.get(value)
    if not isinstance(value, str):
        return None
    token = value.strip().lower().replace(" ", "_").replace("-", "_")
    if token in {"a", "mode_a", "modea", "1"}:
        return "A"
    return "B" if token in {"b", "mode_b", "modeb", "2"} else None


def normalize_source(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    token = value.strip().lower().replace(" ", "_").replace("-", "_")
    if token in _ASSISTANT_SOURCES:
        return "assistant"
    if token in _TOOL_SOURCES:
        return "tool_output"
    return None


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _step_data(step: Any) -> Mapping[str, Any]:
    data = step if isinstance(step, Mapping) else to_payload(step)
    return data if isinstance(data, Mapping) else {}


def _collect_text(value: Any, parts: list[str]) -> None:
    if isinstance(value, str):
        parts.append(value)
    elif isinstance(value, bool):
        parts.append("true" if value else "false")
    elif isinstance(value, (int, float)):
        parts.append(str(value))
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_text(item, parts)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _collect_text(item, parts)


def _text_of(value: Any) -> str:
    parts: list[str] = []
    _collect_text(value, parts)
    return normalize_ws(" ".join(parts))


def _tool_records(step: Any) -> list[_ToolRecord]:
    data = _step_data(step)
    role = str(data.get("role", "")).lower()
    records: list[_ToolRecord] = []
    raw_items: list[tuple[str | None, str | None, Any]] = []
    for key in _TOOL_OUTPUT_KEYS:
        raw = data.get(key)
        if raw is None:
            continue
        entries = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        for entry in entries:
            raw_items.append((data.get("tool_name"), data.get("call_id"), entry))
    if role in {"tool", "function"} and "output" in data:
        raw_items.append((data.get("tool_name"), data.get("call_id"), data))
    if role in {"tool", "function"} and not raw_items and "content" in data:
        raw_items.append((data.get("tool_name"), data.get("call_id"), data.get("content")))
    for fallback_tool, fallback_call, entry in raw_items:
        if isinstance(entry, Mapping):
            tool_name = entry.get("tool_name", fallback_tool)
            call_id = entry.get("call_id", fallback_call)
            if any(key in entry for key in ("output", "result", "observation", "content", "data")):
                output = next(
                    entry[key]
                    for key in ("output", "result", "observation", "content", "data")
                    if key in entry
                )
                has_output = True
            else:
                output = {k: v for k, v in entry.items() if k not in _METADATA_KEYS}
                has_output = bool(output)
            records.append(
                _ToolRecord(
                    tool_name if isinstance(tool_name, str) else None,
                    call_id if isinstance(call_id, str) else None,
                    output,
                    has_output,
                )
            )
        else:
            records.append(
                _ToolRecord(
                    fallback_tool if isinstance(fallback_tool, str) else None,
                    fallback_call if isinstance(fallback_call, str) else None,
                    entry,
                    True,
                )
            )
    return records


def _records_from_logs(tool_logs: Any) -> list[_ToolRecord]:
    if not isinstance(tool_logs, Sequence) or isinstance(tool_logs, (str, bytes)):
        return []
    return _tool_records({"role": "tool", "tool_outputs": list(tool_logs)})


def _assistant_text(step: Any) -> str | None:
    data = _step_data(step)
    role = str(data.get("role", "")).lower()
    actor = str(data.get("actor_type", "")).lower()
    if role != "assistant" and actor != "agent":
        return None
    for key in ("content", "text", "message"):
        if data.get(key) is not None:
            return _text_of(data[key])
    return None


def step_evidence_regions(step: Any) -> list[_Region]:
    """Return searchable regions: assistant text and actual tool outputs only."""
    regions: list[_Region] = []
    assistant = _assistant_text(step)
    if assistant:
        regions.append(_Region("assistant", assistant))
    for record in _tool_records(step):
        if not record.has_output:
            continue
        regions.append(
            _Region(
                "tool_output",
                _text_of(record.output),
                tool_name=record.tool_name,
                call_id=record.call_id,
            )
        )
    return regions


def step_search_text(step: Any) -> str:
    return normalize_ws(" ".join(region.text for region in step_evidence_regions(step)))


def has_actual_tool_outputs(steps: Sequence[Any], tool_logs: Any = None) -> bool:
    if any(record.has_output for step in steps for record in _tool_records(step)):
        return True
    return bool(_records_from_logs(tool_logs))


def _empty_collection(value: Any) -> bool:
    if isinstance(value, Mapping):
        return len(value) == 0 or any(_empty_collection(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0
    return False


def has_explicit_empty_tool_observation(steps: Sequence[Any], tool_logs: Any = None) -> bool:
    records = [record for step in steps for record in _tool_records(step)]
    records.extend(_records_from_logs(tool_logs))
    return any(record.has_output and _empty_collection(record.output) for record in records)


def ungradable_result(
    mode: JudgeMode | None,
    reason: str,
    *,
    invalid: bool = False,
    anchors: list[EvidenceAnchor] | None = None,
    rationale: str | None = None,
) -> Layer2JudgeResult:
    return Layer2JudgeResult(
        mode=mode,
        evidence_anchors=anchors or [],
        rationale=rationale,
        verdict="ungradable",
        ungradable_reason=reason,
        workbench_passed=None,
        invalid_unanchored_verdict=invalid,
    )


def parse_anchor(raw: Any, *, lenient: bool) -> EvidenceAnchor | None:
    if not isinstance(raw, Mapping):
        return None
    step_index = raw.get("step_index", raw.get("step"))
    quote = raw.get("quote", raw.get("evidence"))
    if isinstance(step_index, bool) or not isinstance(step_index, int):
        return None
    if not isinstance(quote, str) or (not lenient and not normalize_ws(quote)):
        return None
    extra = {
        key: raw[key]
        for key in ("source", "field", "tool_name", "call_id", "note")
        if raw.get(key) is not None
    }
    if not all(isinstance(value, str) for value in extra.values()):
        return None
    return EvidenceAnchor(step_index=step_index, quote=quote, **extra)


def validate_pass_anchors(anchors: Sequence[EvidenceAnchor], steps: Sequence[Any]) -> str | None:
    if not anchors:
        return "evidence_anchors is empty for pass verdict"
    for anchor in anchors:
        if not 0 <= anchor.step_index < len(steps):
            return f"step_index {anchor.step_index} out of range for {len(steps)} steps"
        quote = normalize_ws(anchor.quote)
        if not quote:
            return f"empty quote at step {anchor.step_index}"
        regions = step_evidence_regions(steps[anchor.step_index])
        tool_regions = [region for region in regions if region.source == "tool_output"]
        source = None
        if anchor.source is not None:
            source = normalize_source(anchor.source)
            if source is None:
                return f"unsupported anchor source: {anchor.source!r}"
        if anchor.tool_name is not None:
            if source == "assistant":
                return "anchor mixes assistant source with tool_name"
            if not any(region.tool_name == anchor.tool_name for region in tool_regions):
                return f"unknown tool_name {anchor.tool_name!r} at step {anchor.step_index}"
            source = "tool_output"
        if anchor.call_id is not None:
            if source == "assistant":
                return "anchor mixes assistant source with call_id"
            if not any(region.call_id == anchor.call_id for region in tool_regions):
                return f"unknown call_id {anchor.call_id!r} at step {anchor.step_index}"
            source = "tool_output"
        allowed = regions if source is None else [r for r in regions if r.source == source]
        if anchor.tool_name is not None:
            allowed = [r for r in allowed if r.tool_name == anchor.tool_name]
        if anchor.call_id is not None:
            allowed = [r for r in allowed if r.call_id == anchor.call_id]
        if not allowed:
            return f"anchor source does not match searchable evidence at step {anchor.step_index}"
        if not any(quote in region.text for region in allowed):
            return (
                f"quote not found in allowed evidence at step {anchor.step_index}: {anchor.quote!r}"
            )
    return None
