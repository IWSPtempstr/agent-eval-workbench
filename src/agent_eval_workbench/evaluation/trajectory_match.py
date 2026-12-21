"""Deterministic trajectory matching aligned with agentevals match semantics."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json

TrajectoryMatchMode = Literal["strict", "unordered", "subset", "superset"]
ArgMatchMode = Literal["exact", "ignore", "subset", "superset"]

_TRAJECTORY_MODES = frozenset({"strict", "unordered", "subset", "superset"})
_ARG_MODES = frozenset({"exact", "ignore", "subset", "superset"})
_ROLE_ALIASES = {"ai": "assistant", "human": "user", "llm": "assistant"}
_NormalizedMessage = tuple[str | None, tuple["_NormalizedCall", ...]]


class TrajectoryMatchResult(StrictImmutableModel):
    """Immutable verdict for one trajectory match invocation."""

    matched: bool
    mode: TrajectoryMatchMode
    arg_match_mode: ArgMatchMode
    mismatch_reasons: list[str] = Field(default_factory=list)
    reference_message_count: int | None = Field(default=None, ge=0)
    actual_message_count: int | None = Field(default=None, ge=0)
    reference_tool_call_count: int | None = Field(default=None, ge=0)
    actual_tool_call_count: int | None = Field(default=None, ge=0)
    matched_reference_call_count: int = Field(default=0, ge=0)
    matched_actual_call_count: int = Field(default=0, ge=0)

    @property
    def passed(self) -> bool:
        return self.matched


@dataclass(frozen=True)
class _NormalizedCall:
    name: str
    arguments: Any


def _normalize_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _normalize_json(value.model_dump())
    if isinstance(value, Mapping):
        return {str(key): _normalize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def get_field(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return next((obj[name] for name in names if obj.get(name) is not None), default)
    return next(
        (value for name in names if (value := getattr(obj, name, None)) is not None), default
    )


def normalize_arguments(value: Any) -> Any:
    """Normalize arguments, decoding JSON strings when possible."""

    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return value
    return _normalize_json(value)


def _json_subset(actual: Any, reference: Any) -> bool:
    if isinstance(actual, Mapping) and isinstance(reference, Mapping):
        return all(
            key in reference and _json_subset(item, reference[key]) for key, item in actual.items()
        )
    return canonical_json(actual) == canonical_json(reference)


def arguments_match(actual: Any, reference: Any, mode: ArgMatchMode = "exact") -> bool:
    """Match actual tool arguments against reference arguments."""

    if mode not in _ARG_MODES:
        raise ValueError(f"unsupported arg match mode: {mode!r}")
    if mode == "ignore":
        return True
    normalized_actual = normalize_arguments(actual)
    normalized_reference = normalize_arguments(reference)
    if mode == "exact":
        return canonical_json(normalized_actual) == canonical_json(normalized_reference)
    if mode == "subset":
        return _json_subset(normalized_actual, normalized_reference)
    return _json_subset(normalized_reference, normalized_actual)


def _normalize_call(call: Any) -> _NormalizedCall:
    if isinstance(call, Mapping):
        function = call.get("function")
        if isinstance(function, Mapping):
            name = function.get("name", call.get("tool_name", call.get("name")))
            args = function.get("arguments", call.get("arguments", call.get("args")))
        else:
            name = call.get("tool_name", call.get("name"))
            args = call.get("arguments", call.get("args", call.get("input")))
    else:
        function = getattr(call, "function", None)
        if isinstance(function, Mapping):
            name = function.get("name", getattr(call, "tool_name", getattr(call, "name", None)))
            args = function.get(
                "arguments", getattr(call, "arguments", getattr(call, "args", None))
            )
        else:
            name = getattr(call, "tool_name", getattr(call, "name", None))
            args = getattr(call, "arguments", getattr(call, "args", None))
    if not isinstance(name, str) or not name:
        raise ValueError("tool call is missing a non-empty tool name")
    return _NormalizedCall(name=name, arguments=normalize_arguments(args))


def _normalize_calls(calls: Any) -> tuple[_NormalizedCall, ...]:
    if calls is None:
        return ()
    if isinstance(calls, Mapping):
        calls = [calls]
    return tuple(_normalize_call(call) for call in calls)


def _normalize_message(message: Any) -> _NormalizedMessage:
    if isinstance(message, Mapping):
        role = message.get("role", message.get("type"))
        calls = message.get("tool_calls", message.get("toolCalls", message.get("calls")))
    else:
        role = getattr(message, "role", getattr(message, "type", None))
        calls = getattr(message, "tool_calls", None)
        if calls is None:
            calls = getattr(message, "toolCalls", getattr(message, "calls", None))
    if role is not None:
        text = str(role).lower()
        role = _ROLE_ALIASES.get(text, text)
    return role, _normalize_calls(calls)


def _normalize_trajectory(payload: Any) -> tuple[list[_NormalizedMessage], int, int]:
    if payload is None:
        raise ValueError("trajectory payload is required")
    if isinstance(payload, Mapping):
        if "messages" in payload:
            raw = payload["messages"]
        elif "steps" in payload:
            raw = payload["steps"]
        else:
            raise ValueError("trajectory mapping must contain 'messages' or 'steps'")
    elif not isinstance(payload, (str, bytes)) and hasattr(payload, "messages"):
        raw = payload.messages
    elif not isinstance(payload, (str, bytes, Sequence)) and hasattr(payload, "steps"):
        raw = payload.steps
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw = payload
    else:
        raise ValueError("trajectory payload must be a sequence of messages or steps")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("messages must be a sequence")
    messages = [_normalize_message(message) for message in raw]
    return messages, len(messages), sum(len(calls) for _, calls in messages)


def _calls_match(
    actual: _NormalizedCall, reference: _NormalizedCall, arg_match_mode: ArgMatchMode
) -> bool:
    return actual.name == reference.name and arguments_match(
        actual.arguments, reference.arguments, arg_match_mode
    )


def _bipartite_match(
    left: Sequence[_NormalizedCall],
    right: Sequence[_NormalizedCall],
    arg_match_mode: ArgMatchMode,
) -> tuple[set[int], list[int], list[int]]:
    """Compute a maximum one-to-one call matching via augmenting paths."""

    adjacency = [
        [_calls_match(left_call, right_call, arg_match_mode) for right_call in right]
        for left_call in left
    ]
    matched_right = [-1] * len(right)
    matched_left: set[int] = set()

    def augment(left_index: int, seen: list[bool]) -> bool:
        for right_index in range(len(right)):
            if not adjacency[left_index][right_index] or seen[right_index]:
                continue
            seen[right_index] = True
            if matched_right[right_index] == -1 or augment(matched_right[right_index], seen):
                matched_right[right_index] = left_index
                return True
        return False

    for left_index in range(len(left)):
        if augment(left_index, [False] * len(right)):
            matched_left.add(left_index)
    unmatched_left = [index for index in range(len(left)) if index not in matched_left]
    unmatched_right = [index for index in range(len(right)) if matched_right[index] == -1]
    return matched_left, unmatched_left, unmatched_right


def _call_label(call: _NormalizedCall) -> str:
    return f"{call.name}({canonical_json(call.arguments)})"


def _strict_verdict(
    actual_messages: Sequence[_NormalizedMessage],
    reference_messages: Sequence[_NormalizedMessage],
    arg_match_mode: ArgMatchMode,
) -> tuple[list[str], int, int]:
    reasons: list[str] = []
    matched_calls = 0
    if len(actual_messages) != len(reference_messages):
        reasons.append(
            f"message count mismatch: actual={len(actual_messages)} "
            f"reference={len(reference_messages)}"
        )
        return reasons, 0, 0
    for index, (actual_msg, reference_msg) in enumerate(
        zip(actual_messages, reference_messages, strict=True)
    ):
        actual_role, actual_calls = actual_msg
        reference_role, reference_calls = reference_msg
        if actual_role != reference_role:
            reasons.append(
                f"message {index} role mismatch: actual={actual_role!r} "
                f"reference={reference_role!r}"
            )
            continue
        if len(actual_calls) != len(reference_calls):
            reasons.append(
                f"message {index} tool call count mismatch: actual={len(actual_calls)} "
                f"reference={len(reference_calls)}"
            )
            continue
        matched_left, unmatched_actual, unmatched_reference = _bipartite_match(
            actual_calls, reference_calls, arg_match_mode
        )
        matched_calls += len(matched_left)
        if unmatched_actual or unmatched_reference:
            details = [
                *(_call_label(actual_calls[i]) for i in unmatched_actual),
                *(_call_label(reference_calls[i]) for i in unmatched_reference),
            ]
            reasons.append(
                f"message {index} tool calls do not match one-to-one: {', '.join(details)}"
            )
    return reasons, matched_calls, matched_calls


def _unordered_verdict(
    actual_messages: Sequence[_NormalizedMessage],
    reference_messages: Sequence[_NormalizedMessage],
    arg_match_mode: ArgMatchMode,
) -> tuple[list[str], int, int]:
    actual_roles = sorted(str(role) for role, _ in actual_messages)
    reference_roles = sorted(str(role) for role, _ in reference_messages)
    if actual_roles != reference_roles:
        return [f"role multiset mismatch: actual={actual_roles} reference={reference_roles}"], 0, 0
    actual_calls = [call for _, calls in actual_messages for call in calls]
    reference_calls = [call for _, calls in reference_messages for call in calls]
    matched_left, unmatched_actual, unmatched_reference = _bipartite_match(
        actual_calls, reference_calls, arg_match_mode
    )
    reasons: list[str] = []
    if unmatched_actual or unmatched_reference:
        reasons.append(
            "tool calls do not match one-to-one regardless of order: "
            f"unmatched_actual={[_call_label(actual_calls[i]) for i in unmatched_actual]} "
            f"unmatched_reference={[_call_label(reference_calls[i]) for i in unmatched_reference]}"
        )
    return reasons, len(matched_left), len(matched_left)


def _containment_verdict(
    actual_calls: Sequence[_NormalizedCall],
    reference_calls: Sequence[_NormalizedCall],
    mode: Literal["subset", "superset"],
    arg_match_mode: ArgMatchMode,
) -> tuple[list[str], int, int]:
    if mode == "subset":
        left, right = actual_calls, reference_calls
        message = "actual tool calls not contained in reference trajectory: "
    else:
        left, right = reference_calls, actual_calls
        message = "reference tool calls not covered by actual trajectory: "
    matched_left, unmatched, _ = _bipartite_match(left, right, arg_match_mode)
    reasons = [message + str([_call_label(left[i]) for i in unmatched])] if unmatched else []
    return reasons, len(matched_left), len(matched_left)


class TrajectoryMatchEvaluator:
    """Independent matcher with strict/unordered/subset/superset trajectory modes."""

    def __init__(
        self,
        mode: TrajectoryMatchMode = "strict",
        arg_match_mode: ArgMatchMode = "exact",
    ) -> None:
        self._validate_modes(mode, arg_match_mode)
        self.mode: TrajectoryMatchMode = mode
        self.arg_match_mode: ArgMatchMode = arg_match_mode

    @staticmethod
    def _validate_modes(mode: str, arg_match_mode: str) -> None:
        if mode not in _TRAJECTORY_MODES:
            raise ValueError(f"unsupported trajectory match mode: {mode!r}")
        if arg_match_mode not in _ARG_MODES:
            raise ValueError(f"unsupported arg match mode: {arg_match_mode!r}")

    def evaluate(
        self,
        actual: Any = None,
        reference: Any = None,
        *,
        candidate: Any = None,
        expected: Any = None,
        mode: TrajectoryMatchMode | None = None,
        arg_match_mode: ArgMatchMode | None = None,
    ) -> TrajectoryMatchResult:
        if actual is None:
            actual = candidate
        if reference is None:
            reference = expected
        if actual is None or reference is None:
            raise ValueError("both actual and reference trajectories are required")
        effective_mode = self.mode if mode is None else mode
        effective_arg_mode = self.arg_match_mode if arg_match_mode is None else arg_match_mode
        self._validate_modes(effective_mode, effective_arg_mode)
        actual_messages, actual_msg_count, actual_call_count = _normalize_trajectory(actual)
        reference_messages, reference_msg_count, reference_call_count = _normalize_trajectory(
            reference
        )
        if effective_mode == "strict":
            reasons, matched_ref, matched_actual = _strict_verdict(
                actual_messages, reference_messages, effective_arg_mode
            )
        elif effective_mode == "unordered":
            reasons, matched_ref, matched_actual = _unordered_verdict(
                actual_messages, reference_messages, effective_arg_mode
            )
        else:
            actual_calls = [call for _, calls in actual_messages for call in calls]
            reference_calls = [call for _, calls in reference_messages for call in calls]
            reasons, matched_ref, matched_actual = _containment_verdict(
                actual_calls, reference_calls, effective_mode, effective_arg_mode
            )
        return TrajectoryMatchResult(
            matched=not reasons,
            mode=effective_mode,
            arg_match_mode=effective_arg_mode,
            mismatch_reasons=reasons,
            reference_message_count=reference_msg_count,
            actual_message_count=actual_msg_count,
            reference_tool_call_count=reference_call_count,
            actual_tool_call_count=actual_call_count,
            matched_reference_call_count=matched_ref,
            matched_actual_call_count=matched_actual,
        )

    def match(self, *args: Any, **kwargs: Any) -> TrajectoryMatchResult:
        return self.evaluate(*args, **kwargs)


__all__ = [
    "ArgMatchMode",
    "TrajectoryMatchEvaluator",
    "TrajectoryMatchMode",
    "TrajectoryMatchResult",
    "arguments_match",
    "get_field",
    "normalize_arguments",
]
