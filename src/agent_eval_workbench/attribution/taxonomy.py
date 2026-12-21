"""Root-cause taxonomy, bidirectional MAST mappings, and validation log schema."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import Field

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json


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


# AgentRx defines nine agent-side categories; guardrail_triggered is the workbench safety layer.
AGENT_RX_CATEGORIES: tuple[RootCauseCategory, ...] = tuple(
    category
    for category in RootCauseCategory
    if category is not RootCauseCategory.GUARDRAIL_TRIGGERED
)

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
    "EXT_INVALID_TOOL_INVOCATION",
    "EXT_GUARDRAIL_TRIGGERED",
    "EXT_SIMULATOR_OR_SYSTEM_FAILURE",
    "EXT_BUDGET_EXHAUSTED",
)

MAST_FAILURE_MODES: tuple[str, ...] = MAST_BASE_CODES + MAST_EXT_CODES

# Ordered code list per category.  Index 0 is the unique primary MAST code; the rest are secondary.
RULE_PRIORITY_TABLE: dict[str, tuple[str, ...]] = {
    RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC.value: (
        "1.1",
        "1.2",
        "2.3",
        "EXT_BUDGET_EXHAUSTED",
    ),
    RootCauseCategory.STEP_REPETITION_LOOP.value: ("1.3",),
    RootCauseCategory.CONTEXT_OR_HISTORY_LOSS.value: ("1.4", "2.1"),
    RootCauseCategory.UNDERSPECIFIED_NO_CLARIFICATION.value: ("2.2",),
    RootCauseCategory.PEER_OR_TOOL_OUTPUT_MISREAD.value: ("2.5", "2.4", "3.2"),
    RootCauseCategory.REASONING_ACTION_MISMATCH.value: ("2.6",),
    RootCauseCategory.INVALID_TOOL_INVOCATION.value: ("EXT_INVALID_TOOL_INVOCATION",),
    RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP.value: ("3.1", "3.2", "3.3", "1.5"),
    RootCauseCategory.GUARDRAIL_TRIGGERED.value: ("EXT_GUARDRAIL_TRIGGERED", "1.2"),
    RootCauseCategory.SIMULATOR_OR_SYSTEM_FAILURE.value: ("EXT_SIMULATOR_OR_SYSTEM_FAILURE",),
}

AGENT_RX_TO_MAST: dict[RootCauseCategory, tuple[str, ...]] = {
    category: RULE_PRIORITY_TABLE[category.value] for category in RootCauseCategory
}
rule_priority_table = RULE_PRIORITY_TABLE

MAST_TO_AGENT_RX: dict[str, tuple[RootCauseCategory, ...]] = {
    code: tuple(
        category for category in RootCauseCategory if code in RULE_PRIORITY_TABLE[category.value]
    )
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


_SCHEMA_KEYWORDS = tuple(
    "unknown tool|missing required|invalid argument|schema|validation|unexpected keyword".split("|")
)
_SCHEMA_ERROR_CODES = frozenset(
    "unknown_tool invalid_arguments invalid_tool_call schema_mismatch".split()
)


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        try:
            return dict(obj.model_dump(mode="json"))
        except TypeError:
            return dict(obj.model_dump())
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    raise TypeError(f"expected mapping or model, got {type(obj).__name__}")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


_ENTITY_TOKEN_RE = re.compile(r"\b(?:[A-Za-z]{1,12}[-_][A-Za-z0-9]*\d+|[A-Za-z]{1,12}\d{2,})\b")
_SKIP_ID_PREFIXES = ("call_", "span_", "step_", "trace_", "ckpt_")


def _note(reasons: list[str], default: str) -> str:
    return "; ".join(reasons) or default


def _collect_entities(value: Any, out: set[str]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_l = str(key).casefold()
            if key_l == "id" or key_l.endswith("_id"):
                if isinstance(item, str) and item.strip():
                    out.add(item.strip())
                elif isinstance(item, (list, tuple)):
                    out.update(str(s).strip() for s in item if isinstance(s, str) and s.strip())
            _collect_entities(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_entities(item, out)
    elif isinstance(value, str):
        for token in _ENTITY_TOKEN_RE.findall(value):
            if not token.casefold().startswith(_SKIP_ID_PREFIXES):
                out.add(token)


def _entity_args(arguments: Any) -> dict[str, Any]:
    found: dict[str, Any] = {}

    def walk(obj: Any, prefix: str) -> None:
        if not isinstance(obj, Mapping):
            return
        for key, item in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            key_l = str(key).casefold()
            if key_l == "id" or key_l.endswith("_id"):
                found[path] = item
            elif isinstance(item, Mapping):
                walk(item, path)
            elif isinstance(item, (list, tuple)):
                for idx, sub in enumerate(item):
                    if isinstance(sub, Mapping):
                        walk(sub, f"{path}[{idx}]")

    walk(arguments, "")
    return found


def _normalize_target(eargs: Mapping[str, Any]) -> str:
    def norm(value: Any) -> str:
        if isinstance(value, (list, tuple)):
            return ",".join(str(item) for item in value)
        if isinstance(value, Mapping):
            return canonical_json(dict(value))
        return "" if value is None else str(value)

    if not eargs:
        return ""
    return canonical_json({str(k): norm(v) for k, v in sorted(eargs.items())})


def _milestone_requires_write(milestone_spec: Any) -> bool:
    if milestone_spec is None:
        return False
    nodes = _get(milestone_spec, "nodes", []) or []
    return any(bool(_get(node, "requires_mutating_write", False)) for node in nodes)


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
    "AGENT_RX_TO_MAST",
    "CONSTRAINT_IDS",
    "CONSTRAINT_SEVERITY",
    "CONSTRAINT_TO_CATEGORY",
    "MAST_BASE_CODES",
    "MAST_EXT_CODES",
    "MAST_FAILURE_MODES",
    "MAST_TO_AGENT_RX",
    "RULE_PRIORITY_TABLE",
    "rule_priority_table",
    "RootCauseCategory",
    "ValidationLogEntry",
    "mast_codes_for_categories",
    "normalize_category",
    "resolve_mast_codes",
]
