"""Bucket-safe token usage aggregation for multi-turn simulators."""

from __future__ import annotations

from collections.abc import Sequence

from agent_eval_workbench.schemas.trajectory import TokenBreakdown


def aggregate_usage_history(history: Sequence[TokenBreakdown]) -> TokenBreakdown:
    """Aggregate usages, normalizing mixed inclusion conventions per billing bucket."""

    def total(field: str) -> int | None:
        values = [getattr(item, field) for item in history]
        return None if any(value is None for value in values) else sum(values)

    def inclusive(base: str, detail: str, flag: str) -> int | None:
        accumulated = 0
        for item in history:
            base_value = getattr(item, base)
            detail_value = getattr(item, detail)
            if base_value is None or (not getattr(item, flag) and detail_value is None):
                return None
            accumulated += base_value if getattr(item, flag) else base_value + detail_value
        return accumulated

    cached_flags = {item.cached_included_in_input for item in history}
    reasoning_flags = {item.reasoning_included_in_output for item in history}
    input_tokens = total("input_tokens")
    output_tokens = total("output_tokens")
    if len(cached_flags) > 1:
        input_tokens = inclusive("input_tokens", "cached_input_tokens", "cached_included_in_input")
        cached_flag = True
    else:
        cached_flag = next(iter(cached_flags))
    if len(reasoning_flags) > 1:
        output_tokens = inclusive(
            "output_tokens", "reasoning_tokens", "reasoning_included_in_output"
        )
        reasoning_flag = True
    else:
        reasoning_flag = next(iter(reasoning_flags))
    return TokenBreakdown(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=total("cached_input_tokens"),
        reasoning_tokens=total("reasoning_tokens"),
        cached_included_in_input=cached_flag,
        reasoning_included_in_output=reasoning_flag,
    )
