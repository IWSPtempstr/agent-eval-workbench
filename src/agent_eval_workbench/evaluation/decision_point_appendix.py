"""System-appendix faithful prefix isolation, window protection, and usage capture helpers."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any


class SystemAppendixError(ValueError):
    """Fail-closed system appendix ambiguity / truncation error (CLI exit code 2)."""


def extract_usage(raw: Any) -> dict[str, Any] | None:
    """Extract an actual usage mapping from a model response without synthesizing values."""

    usage: Any = None
    if isinstance(raw, Mapping):
        if "usage" in raw:
            usage = raw.get("usage")
        elif isinstance(raw.get("choices"), list):
            usage = raw.get("usage")
        elif "content" in raw or "cost_usd" in raw:
            usage = raw.get("usage")
    elif hasattr(raw, "usage"):
        usage = getattr(raw, "usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump(mode="json")
    if not isinstance(usage, Mapping):
        return None
    return copy.deepcopy(dict(usage))


def notify_call_context(caller: Any, **context: Any) -> None:
    """Optionally notify a caller wrapper of (role, instance, turn) context for strict cassettes."""

    setter = getattr(caller, "set_call_context", None)
    if callable(setter):
        setter(**context)


def _content_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _leading_system_count(messages: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    for message in messages:
        if message.get("role") == "system":
            count += 1
        else:
            break
    return count


def apply_system_appendix(
    messages: Sequence[Mapping[str, Any]],
    appendix_text: str,
    *,
    old_target_text: str | None = None,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Return messages with appendix injected/replaced only in role=='system' segments.

    When ``old_target_text`` is supplied (paired baseline/candidate verification), the old
    target block must be absent from user/tool messages, unique if present in a system
    message, and otherwise injected after the common leading system prefix.  Returns the
    derived messages and the indices of system messages carrying the appendix.
    """

    derived = [copy.deepcopy(dict(message)) for message in messages]
    if old_target_text:
        for message in derived:
            role = message.get("role")
            text = _content_text(message)
            if role in ("user", "tool") and old_target_text in text:
                raise SystemAppendixError(
                    "system_appendix_ambiguous: old target segment appears in user/tool message"
                )
        system_hits: list[tuple[int, int]] = []
        for index, message in enumerate(derived):
            if message.get("role") != "system":
                continue
            count = _content_text(message).count(old_target_text)
            if count:
                system_hits.append((index, count))
        total_hits = sum(count for _index, count in system_hits)
        if total_hits > 1 or len(system_hits) > 1:
            raise SystemAppendixError(
                "system_appendix_ambiguous: old target segment appears multiple times"
            )
        if total_hits == 1:
            index = system_hits[0][0]
            delta = index
            msg = derived[delta]
            if msg.get("role") != "system":
                raise SystemAppendixError("system_appendix_ambiguous: non-system match")
            content = _content_text(msg)
            new_content = content.replace(old_target_text, appendix_text, 1)
            msg["content"] = new_content
            return derived, {delta}
        # old target absent: reject partial/conflicting appearances in other messages.
        stripped_lines = [line.strip() for line in old_target_text.splitlines() if line.strip()]
        if stripped_lines:
            for message in derived:
                text = _content_text(message)
                for line in stripped_lines:
                    if line in text:
                        raise SystemAppendixError(
                            "system_appendix_ambiguous: partial old target segment found"
                        )
        insert_at = _leading_system_count(derived)
        derived.insert(insert_at, {"role": "system", "content": appendix_text})
        return derived, {insert_at}
    insert_at = _leading_system_count(derived)
    derived.insert(insert_at, {"role": "system", "content": appendix_text})
    return derived, {insert_at}


def _group_units(messages: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
    units: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(messages):
        msg = messages[index]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            unit = [dict(msg)]
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                unit.append(dict(messages[index]))
                index += 1
            units.append(unit)
        else:
            units.append([dict(msg)])
            index += 1
    return units


def window_messages_preserving_appendix(
    messages: Sequence[Mapping[str, Any]],
    appendix_indices: set[int],
    *,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Window messages while preserving the complete appendix and latest required turn."""

    from agent_eval_workbench.evaluation.decision_point_continuation import (
        _canonical_text,
        _window_wire_messages,
    )

    copied = [dict(message) for message in messages]
    if len(_canonical_text(copied)) <= max_chars:
        return copied
    if not appendix_indices:
        return _window_wire_messages(copied, max_chars)
    leading_sys_count = _leading_system_count(copied)
    preserved_indices = set(range(leading_sys_count)) | {
        index for index in appendix_indices if index < len(copied)
    }
    preserved = [copied[index] for index in sorted(preserved_indices)]
    remaining = [message for index, message in enumerate(copied) if index not in preserved_indices]
    last_unit = _group_units(remaining)[-1] if remaining else []
    required = [*preserved, *last_unit]
    if len(_canonical_text(required)) > max_chars:
        raise SystemAppendixError(
            "system_appendix_overflow: system instructions, appendix, and latest turn "
            "cannot fit context window"
        )
    earlier = remaining[: len(remaining) - len(last_unit)]
    budget = max_chars - len(_canonical_text(required)) - 2
    if earlier and budget > 2:
        earlier_window = _window_wire_messages(earlier, max_chars=budget)
    else:
        earlier_window = []
    combined = [*preserved, *earlier_window, *last_unit]
    while len(_canonical_text(combined)) > max_chars and earlier_window:
        excess = len(_canonical_text(combined)) - max_chars
        budget = budget - excess - 2
        if budget <= 2:
            earlier_window = []
        else:
            earlier_window = _window_wire_messages(earlier, max_chars=budget)
        combined = [*preserved, *earlier_window, *last_unit]
    if len(_canonical_text(combined)) > max_chars:
        raise SystemAppendixError(
            "system_appendix_overflow: appendix and latest turn cannot fit context window"
        )
    return combined


__all__ = [
    "SystemAppendixError",
    "apply_system_appendix",
    "extract_usage",
    "notify_call_context",
    "window_messages_preserving_appendix",
]
