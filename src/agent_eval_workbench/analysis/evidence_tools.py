"""Trace slice, violation, state-diff, and anti-hallucination citation tools."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent_eval_workbench.analysis import formats as _fmt
from agent_eval_workbench.analysis.io_safety import (
    AnalysisError,
    redact_deep,
    resolve_and_read_json,
)
from agent_eval_workbench.attribution.invariants import GuardCheckedConstraintEngine
from agent_eval_workbench.attribution.taxonomy import CONSTRAINT_TO_CATEGORY, resolve_mast_codes
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

_LEAF_FIELDS = ("content", "tool_calls", "tool_outputs", "error")


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "error_code": code, "message": message, **extra}


def _active(redactor: SecretRedactor | None) -> SecretRedactor:
    return redactor or SecretRedactor()


def _load_indexed(
    bundle_path: str,
    trace_id: str | None,
    root_dir: Path | None,
    active: SecretRedactor,
) -> tuple[Any, Any, Any, list[str], dict[str, Any] | None]:
    try:
        resolved, doc = resolve_and_read_json(bundle_path, root_dir=root_dir)
        traces, warnings = _fmt.index_raw_trajectories(doc)
    except AnalysisError as exc:
        return None, None, None, [], redact_deep(_error(exc.code, exc.message), active)
    if trace_id is None:
        return resolved, doc, traces, warnings, None
    if not isinstance(trace_id, str) or not trace_id.strip():
        return (
            resolved,
            doc,
            traces,
            warnings,
            redact_deep(_error("invalid_trace_id", "trace_id required"), active),
        )
    indexed = traces.get(trace_id)
    if indexed is None:
        return (
            resolved,
            doc,
            traces,
            warnings,
            redact_deep(_error("trace_not_found", "trace_id not found", trace_id=trace_id), active),
        )
    return resolved, doc, indexed, warnings, None


def _clip(value: Any, max_chars: int = 2000) -> tuple[Any, bool]:
    if isinstance(value, str):
        return (value[:max_chars], True) if len(value) > max_chars else (value, False)
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return (encoded[:max_chars], True) if len(encoded) > max_chars else (value, False)


def get_trace_slice(
    bundle_path: str,
    trace_id: str,
    start_step: int = 0,
    end_step: int = 10,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    if not _fmt.is_strict_nonneg_int(start_step) or not _fmt.is_strict_nonneg_int(end_step):
        return redact_deep(_error("invalid_range", "invalid step bounds"), active)
    if start_step > end_step:
        return redact_deep(_error("invalid_range", "start_step > end_step"), active)
    if not isinstance(trace_id, str) or not trace_id.strip():
        return redact_deep(_error("invalid_trace_id", "trace_id required"), active)
    _resolved, _doc, indexed, warnings, err = _load_indexed(bundle_path, trace_id, root_dir, active)
    if err:
        return err
    indices = sorted(i for i in indexed.steps_by_index if start_step <= i <= end_step)
    truncated, steps = False, []
    for i in indices:
        cleaned = redact_deep(copy.deepcopy(indexed.steps_by_index[i]), active)
        clipped_step = {}
        for key, value in cleaned.items():
            clipped, cut = _clip(value)
            clipped_step[key] = clipped
            truncated = truncated or cut
        steps.append(clipped_step)
    payload: dict[str, Any] = {
        "status": "ok",
        "trace_id": trace_id,
        "task_id": indexed.task_id,
        "domain": indexed.domain,
        "trace_status": indexed.status,
        "capabilities": dict(indexed.capabilities),
        "total_steps": len(indexed.steps_by_index),
        "start_step": start_step,
        "end_step": end_step,
        "steps": steps,
        "step_count": len(steps),
        "truncated": truncated,
        "warnings": [*warnings, *indexed.warnings],
    }
    rendered = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    while len(rendered) > 32000 and payload["steps"]:
        payload["steps"].pop()
        payload.update(truncated=True, steps_truncated=True, step_count=len(payload["steps"]))
        rendered = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    return redact_deep(payload, active)


def _entry(entry: Any) -> dict[str, Any]:
    if hasattr(entry, "model_dump"):
        dumped = entry.model_dump(mode="json")
        return dict(dumped) if isinstance(dumped, Mapping) else {}
    return dict(entry) if isinstance(entry, Mapping) else {}


def get_violations(
    bundle_path: str,
    trace_id: str,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    if not isinstance(trace_id, str) or not trace_id.strip():
        return redact_deep(_error("invalid_trace_id", "trace_id required"), active)
    _resolved, _doc, indexed, warnings, err = _load_indexed(bundle_path, trace_id, root_dir, active)
    if err:
        return err
    attr = indexed.attribution if isinstance(indexed.attribution, Mapping) else {}
    log = attr.get("validation_log") if "validation_log" in attr else None
    if isinstance(log, list):
        source, entries = "precomputed", [_entry(e) for e in log]
        scope: dict[str, Any] = {
            "tool_schemas": "unknown",
            "guardrail_policy": "unknown",
            "milestone_spec": "unknown",
            "missing": [],
        }
    else:
        source = "stage1_live"
        entries = [_entry(e) for e in GuardCheckedConstraintEngine().check(indexed.trajectory)]
        scope = {
            "tool_schemas": "missing",
            "guardrail_policy": "missing",
            "milestone_spec": "missing",
            "missing": ["tool_schemas", "guardrail_policy", "milestone_spec"],
        }
    violations = []
    for e in entries:
        if e.get("violated") is not True:
            continue
        cid = e.get("constraint_id")
        cat = CONSTRAINT_TO_CATEGORY.get(cid)
        primary, secondary = resolve_mast_codes(cat)
        recovered_at = e.get("recovered_at_step")
        violations.append(
            {
                "constraint_id": cid,
                "step_index": e.get("step_index"),
                "severity_tier": e.get("severity_tier"),
                "recovered_at_step": recovered_at,
                "recovered": recovered_at is not None,
                "category": str(cat.value) if cat is not None else None,
                "mast_codes": ([primary] if primary is not None else []) + list(secondary),
                "evidence": e.get("evidence"),
            }
        )
    candidate = bool(
        attr
        and (
            attr.get("root_cause_candidates")
            or attr.get("evidence")
            or attr.get("first_faulty_step") is not None
        )
    )
    if source == "precomputed":
        detail = "zero_violations" if not violations else "precomputed_violations_found"
    elif violations:
        detail = "stage1_live_violations_found"
    elif candidate:
        detail = "candidate_evidence_only_no_precomputed_validation_log"
    else:
        detail = "no_precomputed_validation_log_zero_violations"
    return redact_deep(
        {
            "status": "ok",
            "source": source,
            "trace_id": trace_id,
            "violations": violations,
            "violation_count": len(violations),
            "check_scope": scope,
            "status_detail": detail,
            "warnings": [*warnings, *indexed.warnings],
        },
        active,
    )


def get_state_diff(
    bundle_path: str,
    trace_id: str,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    if not isinstance(trace_id, str) or not trace_id.strip():
        return redact_deep(_error("invalid_trace_id", "trace_id required"), active)
    _resolved, _doc, indexed, warnings, err = _load_indexed(bundle_path, trace_id, root_dir, active)
    if err:
        return err
    evaluation = indexed.evaluation if isinstance(indexed.evaluation, Mapping) else {}
    terminal = (
        evaluation.get("terminal_state_diff") if "terminal_state_diff" in evaluation else None
    )
    caps = indexed.capabilities if isinstance(indexed.capabilities, Mapping) else {}
    has_env = caps.get("has_environment_state")
    traj = indexed.trajectory
    status = "not_applicable" if has_env is False and terminal is None else "ok"
    return redact_deep(
        {
            "trace_id": trace_id,
            "task_id": indexed.task_id,
            "domain": indexed.domain,
            "initial_state_hash": traj.get("initial_state_hash"),
            "terminal_state_hash": traj.get("terminal_state_hash"),
            "terminal_state_diff": terminal,
            "guardrail_violated": evaluation.get("guardrail_violated"),
            "reward_basis": evaluation.get("reward_basis"),
            "component_results": evaluation.get("component_results"),
            "has_environment_state": has_env,
            "status": status,
            "warnings": [*warnings, *indexed.warnings],
        },
        active,
    )


def _leaf_values(value: Any, *, json_depth: int = 0, max_depth: int = 6) -> list[str]:
    if isinstance(value, Mapping):
        return [
            leaf
            for item in value.values()
            for leaf in _leaf_values(item, json_depth=json_depth, max_depth=max_depth)
        ]
    if isinstance(value, (list, tuple)):
        return [
            leaf
            for item in value
            for leaf in _leaf_values(item, json_depth=json_depth, max_depth=max_depth)
        ]
    if value is None:
        return []
    if isinstance(value, bool):
        return ["true" if value else "false", str(value)]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("{", "[", '"'):
            if json_depth >= max_depth:
                return []
            try:
                decoded = json.loads(stripped)
            except (json.JSONDecodeError, ValueError, TypeError):
                decoded = None
            if isinstance(decoded, (dict, list)):
                return _leaf_values(decoded, json_depth=json_depth + 1, max_depth=max_depth)
            if isinstance(decoded, str) and decoded != value:
                return _leaf_values(decoded, json_depth=json_depth + 1, max_depth=max_depth)
        return [value]
    return [str(value)]


def verify_citations(
    bundle_path: str,
    citations: list[dict[str, Any]],
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    if not isinstance(citations, list):
        return redact_deep(_error("invalid_citations", "citations must be a list"), active)
    _resolved, _doc, traces, warnings, err = _load_indexed(bundle_path, None, root_dir, active)
    if err:
        return err
    if not citations:
        return redact_deep(
            {
                "status": "ok",
                "all_valid": False,
                "valid_count": 0,
                "invalid_count": 0,
                "results": [],
                "warnings": [*warnings, "no citations provided"],
            },
            active,
        )
    results, valid_count, invalid_count = [], 0, 0
    for index, c in enumerate(citations):
        if not isinstance(c, Mapping):
            results.append(
                {
                    "index": index,
                    "trace_id": None,
                    "step_index": None,
                    "valid": False,
                    "reason": "citation must be an object",
                }
            )
            invalid_count += 1
            continue
        trace_id, step_index = c.get("trace_id"), c.get("step_index")
        quote = c.get("quote") if "quote" in c else None
        valid, reason = True, "valid"
        if not isinstance(trace_id, str) or not trace_id.strip():
            valid, reason = False, "invalid_trace_id"
        elif trace_id not in traces:
            valid, reason = False, "trace_not_found"
        elif not _fmt.is_strict_nonneg_int(step_index):
            valid, reason = False, "invalid_step_index"
        elif step_index not in traces[trace_id].steps_by_index:
            valid, reason = False, "step_not_found"
        elif quote is None:
            valid, reason = False, "missing_quote"
        elif not isinstance(quote, str):
            valid, reason = False, "invalid_quote"
        else:
            stripped = quote.strip()
            if not stripped:
                valid, reason = False, "empty_quote"
            elif stripped == REDACTED_TOKEN:
                valid, reason = False, "placeholder_quote"
            else:
                step = traces[trace_id].steps_by_index[step_index]
                leaves = [
                    leaf
                    for f in _LEAF_FIELDS
                    if f in step
                    for leaf in _leaf_values(redact_deep(step[f], active))
                ]
                if not any(stripped in leaf for leaf in leaves):
                    valid, reason = False, "quote_not_found_in_leaf_values"
        results.append(
            {
                "index": index,
                "valid": valid,
                "reason": reason,
                "trace_id": trace_id if isinstance(trace_id, str) else None,
                "step_index": step_index if _fmt.is_strict_nonneg_int(step_index) else None,
            }
        )
        valid_count += int(valid)
        invalid_count += int(not valid)
    return redact_deep(
        {
            "status": "ok",
            "all_valid": invalid_count == 0,
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "results": results,
            "warnings": warnings,
        },
        active,
    )


__all__ = ["get_state_diff", "get_trace_slice", "get_violations", "verify_citations"]
