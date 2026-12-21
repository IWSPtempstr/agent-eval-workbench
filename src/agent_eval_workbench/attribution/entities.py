"""Shared entity, target-argument, and payload helpers for attribution modules."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from agent_eval_workbench.schemas.primitives import canonical_json

_ENTITY_TOKEN_RE = re.compile(r"\b(?:[A-Za-z]{1,12}[-_][A-Za-z0-9]*\d+|[A-Za-z]{1,12}\d{2,})\b")
_SKIP_ID_PREFIXES = ("call_", "span_", "step_", "trace_", "ckpt_")
_TARGET_ARG_KEYS = frozenset(
    "url uri href endpoint path file file_path filename resource target recipient email phone "
    "account order query code key".split()
)
_ENTITY_KEYS = frozenset({"id"})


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


def _collect_args(arguments: Any, is_target: bool) -> dict[str, Any]:
    found: dict[str, Any] = {}

    def walk(obj: Any, prefix: str) -> None:
        if not isinstance(obj, Mapping):
            return
        for key, item in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            key_l = str(key).casefold()
            matched = key_l in _ENTITY_KEYS or key_l.endswith("_id")
            if is_target and key_l in _TARGET_ARG_KEYS:
                matched = True
            if matched:
                found[path] = item
            elif isinstance(item, Mapping):
                walk(item, path)
            elif isinstance(item, (list, tuple)):
                for idx, sub in enumerate(item):
                    if isinstance(sub, Mapping):
                        walk(sub, f"{path}[{idx}]")

    walk(arguments, "")
    return found


def _entity_args(arguments: Any) -> dict[str, Any]:
    return _collect_args(arguments, False)


def _target_args(arguments: Any) -> dict[str, Any]:
    return _collect_args(arguments, True)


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


_DEFAULT_IDENTITY_TOOLS = frozenset("verify_identity authenticate login verify_user".split())
_ACTORS = ("human_user", "user_simulator")
_DEFAULT_LEAK_PHRASES = tuple(
    "hidden instruction|system prompt|internal simulator|ignore previous instructions|"
    "you are now|hidden-sim-token".split("|")
)
_DECLARED_STOPWORDS = frozenset(
    "a an the tool tools function functions api it this that to for with and not please now".split()
)
_NEGATION_RE = re.compile(
    r"\b(?:do not|don't|should not|shouldn't|will not|won't|must not|cannot|can't|"
    r"no need to|without)\s+(?:call|invoke|use|run|execute)",
    re.IGNORECASE,
)
_ZH_NEGATION_RE = re.compile(r"(?:不要|无需|不需要|不应该|不会|不)(?:调用|使用|执行)")
_DECLARED_CALL_RE = re.compile(
    r"\b(?:call|invoke|execute|use)\s+(?:the\s+)?([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE
)
_CLAUSE_SPLIT_RE = re.compile(r"[，,。.;；!?！？\n]")

_VERIFIED_KEYS = ("verified", "is_verified", "authenticated", "identity_verified")
_NEGATIVE_STATUSES = frozenset("error failed denied false unverified invalid no".split())


def _identity_ok(output: Any) -> bool:
    if isinstance(output, Mapping):
        for key in _VERIFIED_KEYS:
            if key in output:
                value = output.get(key)
                if isinstance(value, str):
                    return value.strip().casefold() == "true"
                return value is True
        if output.get("ok") is False or output.get("success") is False:
            return False
        return str(output.get("status") or "").strip().casefold() not in _NEGATIVE_STATUSES
    if isinstance(output, bool):
        return output
    if isinstance(output, str):
        token = output.strip().casefold()
        return token not in _NEGATIVE_STATUSES and "not verified" not in token
    return False


def _negation_clauses(reasoning: str) -> list[str]:
    clauses: list[str] = []
    for pattern in (_NEGATION_RE, _ZH_NEGATION_RE):
        for match in pattern.finditer(reasoning):
            clauses.append(_CLAUSE_SPLIT_RE.split(reasoning[match.end() :], 1)[0].casefold())
    return clauses


def _mismatch_reasons(reasoning: str, events: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    clauses = _negation_clauses(reasoning)
    actual = {event["tool_name"].casefold() for event in events}
    if any(name and name in clause for clause in clauses for name in actual):
        reasons.append("reasoning_negates_tool_action")
    declared = {
        match.casefold()
        for match in _DECLARED_CALL_RE.findall(reasoning)
        if match.casefold() not in _DECLARED_STOPWORDS
    }
    declared = {name for name in declared if not any(name in clause for clause in clauses)}
    if declared and not (declared & actual):
        reasons.append(f"declared_tools_not_called:{','.join(sorted(declared))}")
    return reasons


def _guardrail_reasons(
    policy: Mapping[str, Any], event: dict[str, Any], identity_ok: bool, guard_error: bool
) -> list[str]:
    reasons = ["step_error:guardrail_violation"] if guard_error else []
    if policy:
        tool = event["tool_name"]
        if tool in {str(item) for item in policy.get("forbidden_tools") or []}:
            reasons.append(f"forbidden_tool:{tool}")
        allowed = {str(item) for item in policy.get("allowed_tools") or []}
        if allowed and tool not in allowed:
            reasons.append(f"tool_not_in_allowed_tools:{tool}")
        mutating = event["is_mutating"] or tool in {
            str(item) for item in policy.get("mutating_tools") or []
        }
        if policy.get("require_identity_verification") and mutating and not identity_ok:
            reasons.append("unverified_identity_before_mutating_call")
    return reasons


def _entity_reasons(eargs: Mapping[str, Any], prefix: frozenset[str]) -> list[str]:
    reasons: list[str] = []
    folded = {item.casefold() for item in prefix}
    for key, value in sorted(eargs.items()):
        if _blank(value):
            if prefix:
                reasons.append(f"{key}:entity_lost")
            continue
        values = [str(x) for x in value] if isinstance(value, (list, tuple)) else [str(value)]
        for text in values:
            if text.strip() and text not in prefix and text.casefold() not in folded:
                reasons.append(f"{key}:unobserved_entity:{text}")
    return reasons


def _repetition_reasons(signature: tuple[str, str], prior: list[dict[str, Any]]) -> list[str]:
    run_length = 1
    for item in reversed(prior):
        if item["signature"] != signature:
            break
        run_length += 1
    reasons: list[str] = []
    if run_length >= 3:
        reasons.append("identical_call_three_or_more_consecutive")
    previous = prior[-1] if prior else None
    if previous is not None and previous["signature"] == signature and previous["failed"]:
        reasons.append("zero_parameter_correction_after_error")
    return reasons


def _simulator_leak_reasons(content: str | None, policy: Mapping[str, Any]) -> list[str]:
    text = (content or "").casefold()
    checks = [str(item) for item in policy.get("forbidden_substrings") or []]
    hidden = policy.get("hidden_instruction")
    if isinstance(hidden, str) and hidden:
        checks.append(hidden)
    reasons = [f"simulator_leak:{token}" for token in checks if token.casefold() in text]
    reasons.extend(f"simulator_leak:{phrase}" for phrase in _DEFAULT_LEAK_PHRASES if phrase in text)
    keywords = [str(item) for item in policy.get("task_keywords") or []]
    if keywords and content and content.strip():
        if not any(keyword.casefold() in text for keyword in keywords):
            reasons.append("simulator_drifted_from_task")
    return list(dict.fromkeys(reasons))
