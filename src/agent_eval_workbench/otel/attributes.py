"""OTel GenAI attribute names, token metering, and usage aggregation helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.otel.common import (
    _USAGE_MAPPING_KEYS,
    _as_int,
    _as_nonnegative_int,
    _is_nonblank_str,
)
from agent_eval_workbench.schemas.trajectory import (
    StepRecord,
    TokenBreakdown,
    UsageLedgers,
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
_TOKEN_ATTR_SPECS: tuple[tuple[str, str, str | None], ...] = (
    ("input_tokens", OTEL_INPUT_TOKENS, None),
    ("output_tokens", OTEL_OUTPUT_TOKENS, None),
    (
        "cached_input_tokens",
        OTEL_CACHE_READ_INPUT_TOKENS,
        OTEL_CACHE_READ_INPUT_TOKENS_LEGACY,
    ),
    (
        "reasoning_tokens",
        OTEL_REASONING_OUTPUT_TOKENS,
        OTEL_REASONING_OUTPUT_TOKENS_LEGACY,
    ),
)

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


def _token_attributes(attrs: Mapping[str, Any]) -> dict[str, int | None]:
    """Read token counts using official names first, then legacy aliases."""
    counts: dict[str, int | None] = {}
    for field, official, legacy in _TOKEN_ATTR_SPECS:
        if official in attrs:
            counts[field] = _as_int(attrs.get(official))
        elif legacy is not None and legacy in attrs:
            counts[field] = _as_int(attrs.get(legacy))
        else:
            counts[field] = None
    return counts


def _token_flags(raw: Mapping[str, Any], nested_usage: Mapping[str, Any]) -> tuple[bool, bool]:
    cached_flag = raw.get("cached_included_in_input")
    if not isinstance(cached_flag, bool):
        cached_flag = nested_usage.get("cached_included_in_input")
    reasoning_flag = raw.get("reasoning_included_in_output")
    if not isinstance(reasoning_flag, bool):
        reasoning_flag = nested_usage.get("reasoning_included_in_output")
    return (
        cached_flag if isinstance(cached_flag, bool) else True,
        reasoning_flag if isinstance(reasoning_flag, bool) else True,
    )


def _tokens_from_mapping(raw: Any) -> TokenBreakdown | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    nested_usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else raw
    direct = raw
    prompt_details = (
        nested_usage.get("prompt_tokens_details")
        if isinstance(nested_usage.get("prompt_tokens_details"), Mapping)
        else {}
    )
    completion_details = (
        nested_usage.get("completion_tokens_details")
        if isinstance(nested_usage.get("completion_tokens_details"), Mapping)
        else {}
    )
    observed_keys = set(raw) | set(nested_usage) | set(prompt_details) | set(completion_details)
    if not (observed_keys & _USAGE_MAPPING_KEYS):
        return None

    def first(*candidates: Any) -> int | None:
        for candidate in candidates:
            parsed = _as_nonnegative_int(candidate)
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
        nested_usage.get("cache_read_tokens"),
        prompt_details.get("cached_tokens"),
    )
    reasoning = first(
        direct.get("reasoning_tokens"),
        direct.get("reasoning_output_tokens"),
        nested_usage.get("reasoning_tokens"),
        nested_usage.get("reasoning_output_tokens"),
        completion_details.get("reasoning_tokens"),
    )
    cached_flag, reasoning_flag = _token_flags(raw, nested_usage)
    return TokenBreakdown(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
        reasoning_tokens=reasoning,
        cached_included_in_input=cached_flag,
        reasoning_included_in_output=reasoning_flag,
    )


def _tokens_from_attrs(
    attrs: Mapping[str, Any], embedded: TokenBreakdown | None
) -> TokenBreakdown | None:
    """Combine span token attributes with embedded IR metering semantics.

    Standard OTel counts come from attributes (official names win over legacy
    aliases).  IR-only inclusion flags and absent embedded/attribute
    observations survive the round trip as ``None``.
    """
    if not any(key in attrs for key in _ALL_TOKEN_ATTRIBUTES):
        return embedded
    counts = _token_attributes(attrs)
    if embedded is not None:
        for field, official, legacy in _TOKEN_ATTR_SPECS:
            present = official in attrs or (legacy is not None and legacy in attrs)
            if not present:
                counts[field] = getattr(embedded, field)
    cached_flag = embedded.cached_included_in_input if embedded is not None else True
    reasoning_flag = embedded.reasoning_included_in_output if embedded is not None else True
    return TokenBreakdown(
        **counts,
        cached_included_in_input=cached_flag,
        reasoning_included_in_output=reasoning_flag,
    )


def _embedded_tokens(raw: Any) -> TokenBreakdown | None:
    if isinstance(raw, TokenBreakdown):
        return raw
    if not isinstance(raw, Mapping):
        return None
    try:
        return TokenBreakdown.model_validate(dict(raw))
    except (ValidationError, TypeError, ValueError):
        return None


def _has_explicit_actor_identity(
    attrs: Mapping[str, Any], base: Mapping[str, Any] | None = None
) -> bool:
    if _is_nonblank_str(attrs.get(ATTR_STEP_ACTOR_ID)):
        return True
    if isinstance(base, Mapping) and _is_nonblank_str(base.get("actor_id")):
        return True
    return False


def _aggregate_group(
    group: list[StepRecord],
    *,
    cached_flag_field: str = "cached_included_in_input",
) -> TokenBreakdown:
    if not group:
        return TokenBreakdown(
            input_tokens=None,
            output_tokens=None,
            cached_input_tokens=None,
            reasoning_tokens=None,
            cached_included_in_input=True,
            reasoning_included_in_output=True,
        )
    tokens = [step.tokens for step in group]
    all_observed = all(item is not None for item in tokens)
    observed = [item for item in tokens if item is not None]

    def total(field: str, flag_field: str | None = None) -> int | None:
        if not all_observed or not observed:
            return None
        values = [getattr(item, field) for item in observed]
        if any(value is None for value in values):
            return None
        if flag_field is not None:
            flags = {getattr(item, flag_field) for item in observed}
            if len(flags) != 1:
                return None
        return sum(values)

    if observed:
        cached_flag = all(getattr(item, cached_flag_field) for item in observed)
        reasoning_flag = all(item.reasoning_included_in_output for item in observed)
    else:
        cached_flag = True
        reasoning_flag = True
    return TokenBreakdown(
        input_tokens=total("input_tokens"),
        output_tokens=total("output_tokens"),
        cached_input_tokens=total("cached_input_tokens", cached_flag_field),
        reasoning_tokens=total("reasoning_tokens", "reasoning_included_in_output"),
        cached_included_in_input=cached_flag,
        reasoning_included_in_output=reasoning_flag,
    )


def _aggregate_usage(steps: Sequence[StepRecord]) -> UsageLedgers | None:
    agent = _aggregate_group([step for step in steps if step.actor_type == "agent"])
    simulator = _aggregate_group([step for step in steps if step.actor_type == "user_simulator"])
    agent_complete = agent.input_tokens is not None and agent.output_tokens is not None
    simulator_complete = simulator.input_tokens is not None and simulator.output_tokens is not None
    if not agent_complete and not simulator_complete:
        return None
    return UsageLedgers(agent=agent, simulator=simulator)


def _has_agent_usage(ledger: UsageLedgers | None) -> bool:
    if ledger is None:
        return False
    return ledger.agent.input_tokens is not None and ledger.agent.output_tokens is not None
