"""Trajectory event extraction, ordering, call-id correlation, and predicates."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_eval_workbench.evaluation.trajectory_match import get_field, normalize_arguments
from agent_eval_workbench.schemas.primitives import canonical_json

_SUCCESS = frozenset({"ok", "success", "completed", "succeeded"})
_FAILURE = frozenset({"tool_error", "error", "failed", "failure"})
_FAULT_KEYS = ("fault_type", "injected_fault_type", "injected_fault_message")
_MISSING = object()


@dataclass
class _Event:
    step_index: int
    sequence: int
    call_id: str | None
    tool_name: str
    arguments: Any
    injected_fault: bool
    outcome: str
    is_mutating: bool | None
    idempotent: bool | None
    event_order: int = -1
    explicit_order: bool = False
    output: Any = None
    commit_status: str | None = None
    uid: int = -1


@dataclass
class _Observation:
    step_index: int
    sequence: int
    kind: str
    value: Any
    event_order: int = -1
    explicit_order: bool = False
    uid: int = -1


@dataclass
class _Evidence:
    events: list[_Event]
    observations: list[_Observation]


def strictly_before(left: Any, right: Any) -> bool:
    """True only when both records prove a strict chronological ordering."""
    if left.explicit_order or right.explicit_order:
        return left.explicit_order and right.explicit_order and left.event_order < right.event_order
    return (left.step_index, left.sequence) < (right.step_index, right.sequence)


def _classify(status: Any, injected: bool, ok: Any, success: Any, output: Any) -> tuple[str, bool]:
    out = output if isinstance(output, Mapping) else {}
    text = str(status).lower() if status is not None else None
    if injected or text == "injected_fault" or any(out.get(key) for key in _FAULT_KEYS):
        return "injected_fault", True
    bools = (ok, success, out.get("ok"), out.get("success"))
    failed = (
        text in _FAILURE
        or any(value is False for value in bools)
        or out.get("error") not in (None, "", False)
    )
    if failed:
        return "error", False
    succeeded = text in _SUCCESS or any(value is True for value in bools)
    return ("ok" if succeeded else "unknown"), False


def _is_agent_actor(item: Any) -> bool:
    return (actor := get_field(item, "actor_type")) is None or str(actor).lower() == "agent"


def _explicit_order(item: Any, record: Any) -> tuple[int, bool]:
    for source in (item, record):
        if source is not None and (value := get_field(source, "event_order")) is not None:
            return int(value), True
    return -1, False


def _mk_event(
    item: Any,
    step_index: int,
    sequence: int,
    *,
    record: Any = None,
    call_id: str | None = None,
    structured: bool = False,
) -> _Event:
    function = get_field(item, "function")
    call_source = function if isinstance(function, Mapping) else item
    name = get_field(call_source, "tool_name", "name")
    arguments = get_field(call_source, "arguments", "args", "input")
    if not isinstance(name, str) or not name:
        raise ValueError("tool event is missing a non-empty tool name")
    raw_cid = call_id if call_id is not None else get_field(item, "call_id", "id")
    cid = str(raw_cid) if raw_cid is not None else None
    source = record if record is not None else item
    status = get_field(source, "status", "outcome")
    output = get_field(source, "output", "result", "response")
    ok, success = get_field(item, "ok"), get_field(item, "success")
    if record is not None:
        ok = ok if ok is not None else get_field(record, "ok")
        success = success if success is not None else get_field(record, "success")
    fault = get_field(source, "injected_fault_type", "fault_type")
    injected = bool(fault) or get_field(item, "injected_fault", default=False) is True
    outcome, injected = _classify(status, injected, ok, success, output)
    if not structured and cid is None and status is None and output is None:
        if ok is None and success is None and outcome == "unknown":
            outcome = "ok"
    mutating = get_field(item, "is_mutating", "mutating")
    if mutating is None and record is not None:
        mutating = get_field(record, "is_mutating", "mutating")
    order, explicit = _explicit_order(item, record)
    idempotent = get_field(item, "idempotent", default=get_field(source, "idempotent"))
    return _Event(
        step_index,
        sequence,
        cid,
        name,
        normalize_arguments(arguments),
        injected,
        outcome,
        mutating,
        idempotent,
        order,
        explicit,
        output,
        get_field(source, "commit_status"),
    )


def _snapshot_value(value: Any) -> Any:
    summary = get_field(value, "summary")
    if isinstance(summary, Mapping):
        merged = dict(summary)
        merged.setdefault("summary", summary)
        return merged
    return summary if summary is not None else value


def _state_of(item: Any) -> Any:
    value = get_field(
        item, "post_state_snapshot", "state_snapshot", "actual_state", "state", "snapshot"
    )
    return _MISSING if value is None else _snapshot_value(value)


def _response_of(item: Any) -> str | None:
    actor = get_field(item, "actor_type")
    if actor is not None and str(actor).lower() != "agent":
        return None
    role = get_field(item, "role")
    role_text = str(role).lower() if role is not None else None
    if role_text not in (None, "assistant", "agent") and actor is None:
        return None
    has_tool = get_field(item, "tool_name", "name", "function") is not None
    if has_tool and role_text is None and actor is None:
        return None
    for key in ("content", "agent_output", "final_response", "response", "text"):
        value = item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)
        if isinstance(value, str) and value:
            return value
    return None


def _step_index_of(item: Any, fallback: int) -> int:
    try:
        return int(get_field(item, "step_index", "step", default=fallback))
    except (TypeError, ValueError):
        return fallback


def _build_output_index(steps: Sequence[Any]) -> dict[str, Any]:
    index: dict[str, Any] = {}
    for step in steps:
        for record in get_field(step, "tool_outputs", "outputs", default=[]) or []:
            cid = get_field(record, "call_id", "id")
            if cid is not None and str(cid) not in index:
                index[str(cid)] = record
    return index


def _observations_for(item: Any, step_index: int, sequence: int) -> tuple[list[_Observation], int]:
    observations: list[_Observation] = []
    for kind, value in (("state", _state_of(item)), ("response", _response_of(item))):
        if value is not _MISSING and value is not None:
            observations.append(_Observation(step_index, sequence, kind, value))
            sequence += 1
    return observations, sequence


def _step_evidence(
    step: Any, pos: int, sequence: int, output_index: dict[str, Any]
) -> tuple[list[_Event], list[_Observation], int]:
    events: list[_Event] = []
    step_index = _step_index_of(step, pos)
    calls = get_field(step, "tool_calls", "calls", default=[]) or []
    outputs = get_field(step, "tool_outputs", "outputs", default=[]) or []
    if _is_agent_actor(step):
        for pos_call, call in enumerate(calls):
            raw_cid = get_field(call, "call_id", "id")
            cid_str = str(raw_cid) if raw_cid is not None else None
            record = output_index.get(cid_str) if cid_str is not None else None
            if record is None and cid_str is None and outputs and len(outputs) == len(calls):
                record = outputs[pos_call]
            events.append(
                _mk_event(
                    call, step_index, sequence, record=record, call_id=cid_str, structured=True
                )
            )
            sequence += 1
    observations, sequence = _observations_for(step, step_index, sequence)
    return events, observations, sequence


def _looks_like_step(item: Any) -> bool:
    if get_field(item, "tool_name", "name", "function") is not None:
        return False
    keys = "tool_calls", "calls", "role", "step_index", "actor_type", "content", "state"
    return get_field(item, *keys) is not None or get_field(item, "post_state_snapshot") is not None


def _raw_event_evidence(
    item: Any, pos: int, sequence: int
) -> tuple[list[_Event], list[_Observation], int]:
    events: list[_Event] = []
    step_index = _step_index_of(item, pos)
    if _is_agent_actor(item) and get_field(item, "tool_name", "name", "function") is not None:
        events.append(_mk_event(item, step_index, sequence, structured=False))
        sequence += 1
    observations, sequence = _observations_for(item, step_index, sequence)
    return events, observations, sequence


def _assign_defaults(events: list[_Event], observations: list[_Observation]) -> None:
    events.sort(key=lambda item: (item.step_index, item.sequence))
    observations.sort(key=lambda item: (item.step_index, item.sequence))
    for collection in (events, observations):
        fallback = 0
        for item in collection:
            if not item.explicit_order:
                item.event_order = fallback
                fallback += 1
    for uid, subject in enumerate([*events, *observations]):
        subject.uid = uid


def collect_evidence(payload: Any) -> _Evidence:
    if payload is None:
        return _Evidence([], [])
    root, raw_items, steps = payload, None, None
    events: list[_Event] = []
    observations: list[_Observation] = []
    sequence = 0
    if isinstance(payload, Mapping):
        if "events" in payload:
            raw_items = payload["events"]
        elif "steps" in payload:
            steps = payload["steps"]
        elif "messages" in payload:
            raw_items = payload["messages"]
    elif not isinstance(payload, (str, bytes, Sequence)) and hasattr(payload, "steps"):
        steps = payload.steps
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw_items = payload
    if steps is not None:
        step_list = list(steps)
        output_index = _build_output_index(step_list)
        for pos, step in enumerate(step_list):
            new_events, new_obs, sequence = _step_evidence(step, pos, sequence, output_index)
            events.extend(new_events)
            observations.extend(new_obs)
    elif raw_items is not None:
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise ValueError("events must be a sequence of tool calls, steps, or a trajectory")
        item_list = list(raw_items)
        output_index = _build_output_index([item for item in item_list if _looks_like_step(item)])
        for pos, item in enumerate(item_list):
            if _looks_like_step(item):
                new_events, new_obs, sequence = _step_evidence(item, pos, sequence, output_index)
            else:
                new_events, new_obs, sequence = _raw_event_evidence(item, pos, sequence)
            events.extend(new_events)
            observations.extend(new_obs)
    else:
        raise ValueError("events must be a sequence of tool calls, steps, or a trajectory")
    if isinstance(root, Mapping):
        known = [item.step_index for item in [*events, *observations]]
        next_index = max(known, default=-1) + 1
        for key in ("actual_state", "final_state", "state"):
            if (value := root.get(key)) is not None:
                obs = _Observation(next_index, sequence, "state", _snapshot_value(value))
                observations.append(obs)
                sequence += 1
        for key in ("agent_output", "final_response", "response"):
            if isinstance(value := root.get(key), str) and value:
                observations.append(_Observation(next_index, sequence, "response", value))
                sequence += 1
    _assign_defaults(events, observations)
    return _Evidence(events, observations)


def _resolve_path(data: Any, path: str) -> tuple[bool, Any]:
    tokens = re.findall(r"""\[['"]([^'"]+)['"]\]|\[(\d+)\]|([^.\[\]]+)""", path)
    current = data
    for quoted, index_text, plain in tokens:
        token = quoted or plain or index_text
        if isinstance(current, Mapping):
            if token not in current:
                return False, None
            current = current[token]
        elif isinstance(current, (list, tuple)):
            try:
                index = int(token)
            except ValueError:
                return False, None
            if index < 0 or index >= len(current):
                return False, None
            current = current[index]
        else:
            return False, None
    return True, current


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _values_match(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_values_match(a, b) for a, b in zip(actual, expected, strict=True))
        )
    try:
        return canonical_json(actual) == canonical_json(expected)
    except (TypeError, ValueError):
        return actual == expected


_OP = {
    "eq": "eq == equals expected value matches",
    "ne": "ne != not_equals",
    "gt": "gt > greater_than",
    "gte": "gte ge >= min",
    "lt": "lt < less_than",
    "lte": "lte le <= max",
    "contains": "contains includes",
    "in": "in",
    "regex": "regex pattern",
}
_OP = {alias: op for op, aliases in _OP.items() for alias in aliases.split()}
_PATH_KEYS = ("path", "jsonpath", "json_path", "state_path", "field_path", "pointer")


def _compare(op: str, actual: Any, expected: Any) -> bool:
    if op in {"eq", "ne"}:
        matched = _values_match(actual, expected)
        return matched if op == "eq" else not matched
    if op in {"gt", "gte", "lt", "lte"}:
        try:
            if op == "gt":
                return bool(actual > expected)
            if op == "gte":
                return bool(actual >= expected)
            if op == "lt":
                return bool(actual < expected)
            return bool(actual <= expected)
        except TypeError:
            return False
    if op in {"contains", "not_contains"}:
        if isinstance(actual, str):
            present = str(expected).casefold() in actual.casefold()
        elif isinstance(actual, Mapping):
            present = expected in actual
        else:
            present = isinstance(actual, (list, tuple, set)) and any(
                _values_match(item, expected) for item in actual
            )
        return present if op == "contains" else not present
    if op == "in":
        return isinstance(expected, (list, tuple, set)) and any(
            _values_match(actual, item) for item in expected
        )
    if op == "regex":
        try:
            return re.search(str(expected), str(actual)) is not None
        except re.error:
            return False
    return False
