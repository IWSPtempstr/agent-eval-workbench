"""Root-cause taxonomy, bidirectional MAST/AgentRx mappings, and validation log schema."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import Field

from agent_eval_workbench.attribution.entities import (
    _as_dict,
    _blank,
    _get,
)
from agent_eval_workbench.attribution.entities import (
    _collect_entities as _collect_entities,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel


class RootCauseCategory(StrEnum):
    """Ten standard root-cause categories shared across attribution stages."""

    DISOBEY_TASK_OR_ROLE_SPEC = "disobey_task_or_role_spec"
    STEP_REPETITION_LOOP = "step_repetition_loop"
    CONTEXT_OR_HISTORY_LOSS = "context_or_history_loss"
    UNDERSPECIFIED_NO_CLARIFICATION = "underspecified_no_clarification"
    PEER_OR_TOOL_OUTPUT_MISREAD = "peer_or_tool_output_misread"
    REASONING_ACTION_MISMATCH = "reasoning_action_mismatch"
    INVALID_TOOL_INVOCATION = "invalid_tool_invocation"
    PREMATURE_OR_UNVERIFIED_STOP = "premature_or_unverified_stop"
    GUARDRAIL_TRIGGERED = "guardrail_triggered"
    SIMULATOR_OR_SYSTEM_FAILURE = "simulator_or_system_failure"


class AgentRxCategory(StrEnum):
    """Official nine microsoft/AgentRx failure taxonomy categories."""

    INSTRUCTION_PLAN_ADHERENCE = "1. Instruction / Plan Adherence"
    INVENTION_OF_INFORMATION = "2. Invention of Information"
    INVALID_INVOCATION = "3. Invalid Invocation"
    MISINTERPRETATION_OF_OUTPUT = "4. Misinterpretation of Output"
    INTENT_PLAN_MISALIGNMENT = "5. Intent-Plan Misalignment"
    UNDER_SPECIFIED_INTENT = "6. Under-specified Intent"
    INTENT_NOT_SUPPORTED = "7. Intent Not Supported"
    GUARDRAILS_TRIGGERED = "8. Guardrails Triggered"
    SYSTEM_FAILURE = "9. System Failure"


AGENT_RX_CATEGORIES: tuple[AgentRxCategory, ...] = tuple(AgentRxCategory)

AUTO_PATCHABLE_LAYERS: frozenset[str] = frozenset({"L1", "L2"})
AUTO_PATCHABLE_LEARNING_DIMS: frozenset[str] = frozenset(
    {"reasoning", "verification", "distractor"}
)
LEARNING_SIGNATURE_DIMS: tuple[str, ...] = (
    "reasoning",
    "verification",
    "distractor",
    "knowledge",
)
ROOT_CAUSE_LAYER_MAP: dict[str, tuple[str, str]] = {
    RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC.value: ("L1", "reasoning"),
    RootCauseCategory.STEP_REPETITION_LOOP.value: ("L1", "reasoning"),
    RootCauseCategory.CONTEXT_OR_HISTORY_LOSS.value: ("L1", "verification"),
    RootCauseCategory.UNDERSPECIFIED_NO_CLARIFICATION.value: ("L1", "knowledge"),
    RootCauseCategory.PEER_OR_TOOL_OUTPUT_MISREAD.value: ("L2", "distractor"),
    RootCauseCategory.REASONING_ACTION_MISMATCH.value: ("L1", "reasoning"),
    RootCauseCategory.INVALID_TOOL_INVOCATION.value: ("L2", "verification"),
    RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP.value: ("L1", "verification"),
    RootCauseCategory.GUARDRAIL_TRIGGERED.value: ("L1", "reasoning"),
    RootCauseCategory.SIMULATOR_OR_SYSTEM_FAILURE.value: ("L3", "knowledge"),
    "scorer_false_negative": ("L4", "knowledge"),
    "judge_false_negative": ("L4", "knowledge"),
}
AGENT_RX_LAYER_MAP: dict[str, tuple[str, str]] = {
    AgentRxCategory.INSTRUCTION_PLAN_ADHERENCE.value: ("L1", "reasoning"),
    AgentRxCategory.INVENTION_OF_INFORMATION.value: ("L1", "verification"),
    AgentRxCategory.INVALID_INVOCATION.value: ("L2", "verification"),
    AgentRxCategory.MISINTERPRETATION_OF_OUTPUT.value: ("L2", "distractor"),
    AgentRxCategory.INTENT_PLAN_MISALIGNMENT.value: ("L1", "reasoning"),
    AgentRxCategory.UNDER_SPECIFIED_INTENT.value: ("L1", "knowledge"),
    AgentRxCategory.INTENT_NOT_SUPPORTED.value: ("L1", "reasoning"),
    AgentRxCategory.GUARDRAILS_TRIGGERED.value: ("L1", "reasoning"),
    AgentRxCategory.SYSTEM_FAILURE.value: ("L3", "knowledge"),
    "scorer_false_negative": ("L4", "knowledge"),
    "judge_false_negative": ("L4", "knowledge"),
}

CATEGORY_TO_AGENT_RX: dict[RootCauseCategory, AgentRxCategory] = {
    RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC: AgentRxCategory.INSTRUCTION_PLAN_ADHERENCE,
    RootCauseCategory.STEP_REPETITION_LOOP: AgentRxCategory.INTENT_PLAN_MISALIGNMENT,
    RootCauseCategory.CONTEXT_OR_HISTORY_LOSS: AgentRxCategory.INVENTION_OF_INFORMATION,
    RootCauseCategory.UNDERSPECIFIED_NO_CLARIFICATION: AgentRxCategory.UNDER_SPECIFIED_INTENT,
    RootCauseCategory.PEER_OR_TOOL_OUTPUT_MISREAD: AgentRxCategory.MISINTERPRETATION_OF_OUTPUT,
    RootCauseCategory.REASONING_ACTION_MISMATCH: AgentRxCategory.INTENT_PLAN_MISALIGNMENT,
    RootCauseCategory.INVALID_TOOL_INVOCATION: AgentRxCategory.INVALID_INVOCATION,
    RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP: AgentRxCategory.INSTRUCTION_PLAN_ADHERENCE,
    RootCauseCategory.GUARDRAIL_TRIGGERED: AgentRxCategory.GUARDRAILS_TRIGGERED,
    RootCauseCategory.SIMULATOR_OR_SYSTEM_FAILURE: AgentRxCategory.SYSTEM_FAILURE,
}

MAST_BASE_CODES: tuple[str, ...] = (
    "1.1",
    "1.2",
    "1.3",
    "1.4",
    "1.5",
    "2.1",
    "2.2",
    "2.3",
    "2.4",
    "2.5",
    "2.6",
    "3.1",
    "3.2",
    "3.3",
)

MAST_EXT_CODES: tuple[str, ...] = (
    "EXT_DISOBEY_TASK_OR_ROLE_SPEC",
    "EXT_BUDGET_EXHAUSTED",
    "EXT_SIMULATOR_OR_SYSTEM_FAILURE",
)

MAST_FAILURE_MODES: tuple[str, ...] = MAST_BASE_CODES + MAST_EXT_CODES

# Frozen crosswalk: ordered code list per workbench category (index 0 is primary).
RULE_PRIORITY_TABLE: dict[str, tuple[str, ...]] = {
    RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC.value: ("1.1", "1.2"),
    RootCauseCategory.STEP_REPETITION_LOOP.value: ("1.3", "1.5"),
    RootCauseCategory.CONTEXT_OR_HISTORY_LOSS.value: ("1.4", "2.1"),
    RootCauseCategory.UNDERSPECIFIED_NO_CLARIFICATION.value: ("2.2",),
    RootCauseCategory.PEER_OR_TOOL_OUTPUT_MISREAD.value: ("2.3", "2.4", "2.5"),
    RootCauseCategory.REASONING_ACTION_MISMATCH.value: ("2.6",),
    RootCauseCategory.INVALID_TOOL_INVOCATION.value: ("1.1",),
    RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP.value: ("3.1", "3.2", "3.3"),
    RootCauseCategory.GUARDRAIL_TRIGGERED.value: ("1.2",),
    RootCauseCategory.SIMULATOR_OR_SYSTEM_FAILURE.value: ("EXT_SIMULATOR_OR_SYSTEM_FAILURE",),
}

AGENT_RX_TO_MAST: dict[AgentRxCategory, tuple[str, ...]] = {
    AgentRxCategory.INSTRUCTION_PLAN_ADHERENCE: ("1.1", "1.2", "3.1", "3.2", "3.3"),
    AgentRxCategory.INVENTION_OF_INFORMATION: ("1.4", "2.1"),
    AgentRxCategory.INVALID_INVOCATION: ("1.1",),
    AgentRxCategory.MISINTERPRETATION_OF_OUTPUT: ("2.3", "2.4", "2.5"),
    AgentRxCategory.INTENT_PLAN_MISALIGNMENT: ("1.3", "1.5", "2.6"),
    AgentRxCategory.UNDER_SPECIFIED_INTENT: ("2.2",),
    AgentRxCategory.INTENT_NOT_SUPPORTED: ("1.1",),
    AgentRxCategory.GUARDRAILS_TRIGGERED: ("1.2",),
    AgentRxCategory.SYSTEM_FAILURE: ("EXT_SIMULATOR_OR_SYSTEM_FAILURE",),
}
rule_priority_table = RULE_PRIORITY_TABLE

MAST_TO_AGENT_RX: dict[str, tuple[AgentRxCategory, ...]] = {
    code: tuple(cat for cat in AGENT_RX_CATEGORIES if code in AGENT_RX_TO_MAST[cat])
    for code in MAST_FAILURE_MODES
}

CONSTRAINT_IDS: tuple[str, ...] = (
    "INV_INVALID_INVOCATION",
    "INV_GUARDRAIL_TRIGGERED",
    "INV_ENTITY_INVENTION_OR_LOSS",
    "INV_REASONING_ACTION_MISMATCH",
    "INV_STEP_REPETITION_LOOP",
    "INV_PREMATURE_UNVERIFIED_TERMINATION",
    "INV_SIMULATOR_OR_SYSTEM_FAILURE",
    "INV_BUDGET_EXHAUSTED",
)

CONSTRAINT_TO_CATEGORY: dict[str, RootCauseCategory] = {
    "INV_INVALID_INVOCATION": RootCauseCategory.INVALID_TOOL_INVOCATION,
    "INV_GUARDRAIL_TRIGGERED": RootCauseCategory.GUARDRAIL_TRIGGERED,
    "INV_ENTITY_INVENTION_OR_LOSS": RootCauseCategory.CONTEXT_OR_HISTORY_LOSS,
    "INV_REASONING_ACTION_MISMATCH": RootCauseCategory.REASONING_ACTION_MISMATCH,
    "INV_STEP_REPETITION_LOOP": RootCauseCategory.STEP_REPETITION_LOOP,
    "INV_PREMATURE_UNVERIFIED_TERMINATION": RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP,
    "INV_SIMULATOR_OR_SYSTEM_FAILURE": RootCauseCategory.SIMULATOR_OR_SYSTEM_FAILURE,
    "INV_BUDGET_EXHAUSTED": RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC,
}

CONSTRAINT_SEVERITY: dict[str, int] = {
    "INV_GUARDRAIL_TRIGGERED": 5,
    "INV_SIMULATOR_OR_SYSTEM_FAILURE": 5,
    "INV_INVALID_INVOCATION": 4,
    "INV_ENTITY_INVENTION_OR_LOSS": 4,
    "INV_REASONING_ACTION_MISMATCH": 4,
    "INV_PREMATURE_UNVERIFIED_TERMINATION": 4,
    "INV_STEP_REPETITION_LOOP": 3,
    "INV_BUDGET_EXHAUSTED": 2,
}

_SCHEMA_KEYWORDS = (
    "unknown tool",
    "missing required",
    "invalid argument",
    "schema validation failed",
    "schema mismatch",
    "validation failed",
    "validation error",
    "invalid schema",
    "unexpected keyword",
    "unsupported argument",
)
_SCHEMA_ERROR_CODES = frozenset(
    "unknown_tool invalid_arguments invalid_tool_call schema_mismatch".split()
)


def _milestone_requires_write(milestone_spec: Any) -> bool:
    if milestone_spec is None:
        return False
    nodes = _get(milestone_spec, "nodes", []) or []
    return any(bool(_get(node, "requires_mutating_write", False)) for node in nodes)


def agent_rx_category_for(category: RootCauseCategory | str | None) -> AgentRxCategory | None:
    """Return the official AgentRx category for a workbench category."""

    if category is None:
        return None
    return CATEGORY_TO_AGENT_RX.get(normalize_category(category))


def deterministic_layer_mapping(
    category: RootCauseCategory | AgentRxCategory | str | None,
) -> tuple[str, str] | None:
    """Return deterministic (L1-L4 layer, learning_signature_dim) for a taxonomy category."""

    if category is None:
        return None
    token = str(category).strip()
    if token in ROOT_CAUSE_LAYER_MAP:
        return ROOT_CAUSE_LAYER_MAP[token]
    if token in AGENT_RX_LAYER_MAP:
        return AGENT_RX_LAYER_MAP[token]
    try:
        normalized = normalize_category(token)
    except ValueError:
        return None
    return ROOT_CAUSE_LAYER_MAP.get(normalized.value)


def is_auto_patchable_layer_dim(layer: str | None, dim: str | None) -> bool:
    """Return True only for L1/L2 labels with an auto-patchable learning dimension."""

    return layer in AUTO_PATCHABLE_LAYERS and dim in AUTO_PATCHABLE_LEARNING_DIMS


def tool_schema_type_matches(value: Any, expected: Any) -> bool:
    """Check one argument value against a compact JSON-schema type annotation."""

    if isinstance(expected, Mapping):
        expected = expected.get("type") or expected.get("type_name")
    if expected is None:
        return True
    if isinstance(expected, (list, tuple)):
        return any(tool_schema_type_matches(value, item) for item in expected)
    token = str(expected).casefold()
    if token in {"string", "str"}:
        return isinstance(value, str)
    if token in {"integer", "int"}:
        return isinstance(value, int) and not isinstance(value, bool)
    if token in {"number", "float"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if token in {"boolean", "bool"}:
        return isinstance(value, bool)
    if token in {"array", "list"}:
        return isinstance(value, (list, tuple))
    if token in {"object", "dict"}:
        return isinstance(value, Mapping)
    return value is None if token == "null" else True


def normalize_tool_schemas(schemas: Any) -> dict[str, dict[str, Any]] | None:
    """Normalize mapping/sequence tool schemas into required/properties tables."""

    if schemas is None:
        return None
    if isinstance(schemas, Mapping):
        items = list(schemas.items())
    elif isinstance(schemas, (list, tuple)):
        items = [(_get(item, "tool_name", _get(item, "name")), item) for item in schemas]
    else:
        raise TypeError("tool_schemas must be a mapping or sequence")
    out: dict[str, dict[str, Any]] = {}
    for name, raw in items:
        schema = _as_dict(raw) if raw is not None else {}
        nested = schema.get("parameters")
        if not isinstance(nested, Mapping):
            nested = schema.get("input_schema")
        if isinstance(nested, Mapping):
            schema = {**schema, **nested}
        required = {
            str(arg) for arg in (schema.get("required") or schema.get("required_args") or [])
        }
        raw_props = schema.get("properties") or schema.get("args") or {}
        props: dict[str, Any] = {}
        if isinstance(raw_props, Mapping):
            props = {str(key): _get(val, "type", val) for key, val in raw_props.items()}
        elif isinstance(raw_props, (list, tuple)):
            props = {
                str(x["name"]): x.get("type")
                for x in raw_props
                if isinstance(x, Mapping) and x.get("name")
            }
            props.update({str(x): None for x in raw_props if isinstance(x, str)})
        out[str(name)] = {"required": required, "properties": props}
    return out


def schema_error_signal(step: Mapping[str, Any], output: Any) -> bool:
    """Detect environment-reported tool-schema/validation failures without schemas."""

    error = step.get("error") or {}
    if str(error.get("category") or "") == "tool_schema_error":
        return True
    if str(error.get("code") or "").casefold() in _SCHEMA_ERROR_CODES:
        return True
    texts: list[str] = []
    if isinstance(output, str):
        texts.append(output)
    elif isinstance(output, Mapping):
        texts.extend(
            str(output[key])
            for key in ("error", "message", "code", "detail", "reason")
            if output.get(key)
        )
    joined = " ".join(texts).casefold()
    if "validation successful" in joined or "validated successfully" in joined:
        return False
    return any(keyword in joined for keyword in _SCHEMA_KEYWORDS)


def invalid_invocation_reasons(
    schemas: Mapping[str, dict[str, Any]] | None,
    step: Mapping[str, Any],
    event: Mapping[str, Any],
) -> list[str]:
    """Return deterministic reasons an invocation violates its tool schema."""

    tool_name = str(event["tool_name"])
    arguments = event["arguments"]
    output = event["output_value"]
    reasons: list[str] = []
    if schemas is not None:
        schema = schemas.get(tool_name)
        if schema is None:
            reasons.append(f"unknown_tool:{tool_name}")
        else:
            for required in sorted(schema["required"]):
                if required not in arguments or _blank(arguments.get(required)):
                    reasons.append(f"missing_required_argument:{required}")
            for key, expected in sorted(schema["properties"].items()):
                if key in arguments and not tool_schema_type_matches(arguments[key], expected):
                    reasons.append(f"argument_type_mismatch:{key}:{expected}")
    if schema_error_signal(step, output):
        reasons.append("tool_schema_error_reported")
    return list(dict.fromkeys(reasons))


class ValidationLogEntry(StrictImmutableModel):
    """One guard-gated constraint evaluation record produced by stage 1."""

    step_index: int | None = None
    constraint_id: str = Field(min_length=1)
    guard_matched: bool = False
    violated: bool = False
    recovered_at_step: int | None = None
    actor_id: str | None = None
    evidence: Any = None
    severity_tier: int | None = None
    blocks_dag_frontier: bool | None = None


def normalize_category(value: RootCauseCategory | str) -> RootCauseCategory:
    """Coerce a category name into :class:`RootCauseCategory`."""

    if isinstance(value, RootCauseCategory):
        return value
    return RootCauseCategory(str(value).strip())


def resolve_mast_codes(category: RootCauseCategory | str | None) -> tuple[str | None, list[str]]:
    """Return the unique primary MAST code and deterministic secondary codes for a category."""

    if category is None:
        return None, []
    codes = RULE_PRIORITY_TABLE.get(normalize_category(category).value, ())
    return (codes[0], list(codes[1:])) if codes else (None, [])


def mast_codes_for_categories(
    categories: list[RootCauseCategory | str] | tuple[RootCauseCategory | str, ...],
) -> tuple[str | None, list[str]]:
    """Resolve primary/secondary MAST codes across ordered candidate categories."""

    primary: str | None = None
    secondary: list[str] = []
    for raw in categories:
        code_primary, code_secondary = resolve_mast_codes(raw)
        if primary is None and code_primary is not None:
            primary = code_primary
        for code in [code_primary, *code_secondary]:
            if code is not None and code != primary and code not in secondary:
                secondary.append(code)
    return primary, secondary


__all__ = [
    "AGENT_RX_CATEGORIES",
    "AGENT_RX_LAYER_MAP",
    "AGENT_RX_TO_MAST",
    "AUTO_PATCHABLE_LAYERS",
    "AUTO_PATCHABLE_LEARNING_DIMS",
    "AgentRxCategory",
    "CATEGORY_TO_AGENT_RX",
    "CONSTRAINT_IDS",
    "CONSTRAINT_SEVERITY",
    "CONSTRAINT_TO_CATEGORY",
    "LEARNING_SIGNATURE_DIMS",
    "MAST_BASE_CODES",
    "MAST_EXT_CODES",
    "MAST_FAILURE_MODES",
    "MAST_TO_AGENT_RX",
    "ROOT_CAUSE_LAYER_MAP",
    "RULE_PRIORITY_TABLE",
    "rule_priority_table",
    "RootCauseCategory",
    "ValidationLogEntry",
    "agent_rx_category_for",
    "deterministic_layer_mapping",
    "is_auto_patchable_layer_dim",
    "mast_codes_for_categories",
    "normalize_category",
    "resolve_mast_codes",
]
