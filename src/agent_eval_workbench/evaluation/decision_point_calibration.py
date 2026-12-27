"""Polarity-safe Rogan-Gladen and Cohen kappa calibration for decision-point verdicts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from agent_eval_workbench.evaluation.calibration import RoganGladenCalibrator
from agent_eval_workbench.evaluation.kappa import compute_cohens_kappa
from agent_eval_workbench.schemas.decision_point import DecisionPointCalibrationSummary
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_EXCLUDED_STATUSES = ("inconclusive_single_turn", "ungradable")
_PASS_LABEL, _FAIL_LABEL = "pass", "fail"


def _verdict_get(verdict: Any, name: str, default: Any = None) -> Any:
    if isinstance(verdict, Mapping):
        return verdict.get(name, default)
    return getattr(verdict, name, default)


def redact_response_projection(
    content: Any,
    tool_calls: Sequence[Any] | None = (),
    redactor: SecretRedactor | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Canonical recursive redaction for response_content and response_tool_calls."""

    active = redactor or SecretRedactor()
    if content is not None and not isinstance(content, str):
        raise ValueError("response_content must be a string or None")
    redacted_content = active.redact_text(content) if isinstance(content, str) else None
    redacted_calls: list[dict[str, Any]] = []
    for call in tool_calls or ():
        if not isinstance(call, Mapping):
            raise ValueError("response_tool_calls entries must be mappings")
        redacted_calls.append(dict(active.redact_obj(dict(call))))
    return redacted_content, redacted_calls


def _canonical_redacted_rollout_turns(
    rollout_turns: Sequence[Any], redactor: SecretRedactor
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for turn in rollout_turns:
        data = turn.model_dump(mode="json") if hasattr(turn, "model_dump") else dict(turn)
        rc, r_calls = redact_response_projection(
            data.get("response_content"), data.get("response_tool_calls") or (), redactor
        )
        raw_outs = data.get("tool_outputs") or ()
        red_outs: list[dict[str, Any]] = []
        for out in raw_outs:
            od = out.model_dump(mode="json") if hasattr(out, "model_dump") else dict(out)
            out_val = od.get("output")
            red_out = redactor.redact_text(out_val) if isinstance(out_val, str) else out_val
            red_outs.append(
                {
                    "call_id": od.get("call_id"),
                    "tool_name": od.get("tool_name"),
                    "status": od.get("status"),
                    "output": red_out,
                }
            )
        normalized.append(
            {
                "turn_index": data.get("turn_index"),
                "response_content": rc,
                "response_tool_calls": r_calls,
                "tool_outputs": red_outs,
            }
        )
    return normalized


def compute_response_sha256(
    content: Any,
    tool_calls: Sequence[Any] | None = (),
    redactor: SecretRedactor | None = None,
    *,
    rollout_turns: Sequence[Any] | None = None,
) -> str:
    """Compute canonical 64-char SHA-256 over redacted response (or full multi-turn rollout)."""

    active = redactor or SecretRedactor()
    if rollout_turns is not None:
        payload: dict[str, Any] = {
            "rollout_turns": _canonical_redacted_rollout_turns(rollout_turns, active)
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    redacted_content, redacted_calls = redact_response_projection(content, tool_calls, active)
    payload = {
        "response_content": redacted_content,
        "response_tool_calls": redacted_calls,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _is_v13_record(record: Mapping[str, Any]) -> bool:
    return (
        record.get("schema_version") == "1.3.0"
        or "evaluated_model" in record
        or "response_sha256" in record
        or "judge_models" in record
    )


def _normalize_human_records(human_labels: Any) -> list[dict[str, Any]]:
    if isinstance(human_labels, Mapping):
        if "records" in human_labels or "schema_version" in human_labels:
            if human_labels.get("schema_version") != "1.3.0" or not isinstance(
                human_labels.get("records"), (list, tuple)
            ):
                raise ValueError(
                    "invalid calibration labels envelope; expected schema_version 1.3.0"
                )
            entries = list(human_labels["records"])
            return _normalize_list_records(entries)
        records: list[dict[str, Any]] = []
        for key, value in human_labels.items():
            if isinstance(value, Mapping):
                records.append(dict(value, instance_id=key))
            elif isinstance(value, bool) or value is None:
                records.append({"instance_id": key, "human_violation_present": value})
            else:
                raise ValueError(f"invalid calibration label value for {key!r}")
        return records
    if isinstance(human_labels, (list, tuple)):
        return _normalize_list_records(list(human_labels))
    raise ValueError("calibration labels must be a JSON object or list")


def _normalize_list_records(entries: list[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("calibration label list entries must be JSON objects with instance_id")
        item = dict(entry)
        if not isinstance(item.get("instance_id"), str) or not item["instance_id"].strip():
            raise ValueError("calibration label entry requires non-empty instance_id")
        records.append(item)
    return records


def _record_matches_verdict(
    record: Mapping[str, Any], verdict: Any, redactor: SecretRedactor
) -> bool:
    rec_model = record.get("evaluated_model")
    verdict_model = _verdict_get(verdict, "evaluated_model")
    if isinstance(rec_model, str) and rec_model and rec_model != verdict_model:
        return False
    rec_sha = record.get("response_sha256")
    if not isinstance(rec_sha, str) or not rec_sha:
        return False
    verdict_sha = compute_response_sha256(
        _verdict_get(verdict, "response_content"),
        _verdict_get(verdict, "response_tool_calls") or (),
        redactor,
        rollout_turns=_verdict_get(verdict, "rollout_turns"),
    )
    return rec_sha == verdict_sha


def _fallback_judge_value(record: Mapping[str, Any]) -> bool | None:
    if record.get("schema_version") == "1.3.0" or "judge_verdict_status" in record:
        if record.get("judge_verdict_status") not in ("pass", "fail"):
            return None
    judge_value = record.get("judge_violation_present", record.get("violation_present"))
    return judge_value if isinstance(judge_value, bool) else None


def calibrate_decision_point_violations(
    verdicts: Sequence[Any],
    human_labels: Any = None,
    *,
    judge_models: Sequence[str] | None = None,
    allow_judge_mismatch: bool = False,
    expected_evaluated_model: str | None = None,
    allow_legacy_unscoped: bool = False,
) -> DecisionPointCalibrationSummary:
    """Polarity-locked Rogan-Gladen + Cohen kappa calibration over violation verdicts."""

    verdict_list = list(verdicts)
    if human_labels is None:
        return DecisionPointCalibrationSummary(
            calibration_status="uncalibrated",
            ci_status="not_computed_uncalibrated",
            rejection_reason=None,
            valid_bootstrap_ratio=None,
            positive_class_polarity="violation_present_true",
            calibration_n=0,
            excluded_inconclusive_count=0,
            excluded_ungradable_count=0,
            raw_violation_rate=None,
        )
    records = _normalize_human_records(human_labels)
    if expected_evaluated_model is not None and not allow_legacy_unscoped:
        if any(not _is_v13_record(rec) for rec in records):
            raise ValueError(
                "legacy unscoped calibration labels cannot be used across models without "
                "--allow-legacy-labels"
            )
    expected_judges = tuple(str(m) for m in judge_models) if judge_models else None
    redactor = SecretRedactor()
    verdict_by_id: dict[str, Any] = {}
    for verdict in verdict_list:
        instance_id = _verdict_get(verdict, "instance_id")
        if isinstance(instance_id, str):
            verdict_by_id.setdefault(instance_id, verdict)
    excluded_inconclusive = sum(
        _verdict_get(v, "verdict_status") == "inconclusive_single_turn" for v in verdict_list
    )
    excluded_ungradable = sum(
        _verdict_get(v, "verdict_status") == "ungradable" for v in verdict_list
    )
    human_seq: list[str] = []
    judge_seq: list[str] = []
    for record in records:
        is_v13 = _is_v13_record(record)
        if is_v13 and expected_judges is not None and not allow_judge_mismatch:
            rec_judges = tuple(str(m) for m in (record.get("judge_models") or ()))
            if rec_judges != expected_judges:
                raise ValueError(
                    f"calibration judge_models mismatch: record={rec_judges!r} != "
                    f"current={expected_judges!r}"
                )
        instance_id = record.get("instance_id")
        human_value = record.get("human_violation_present")
        verdict = verdict_by_id.get(instance_id) if isinstance(instance_id, str) else None
        judge_value: bool | None = None
        if is_v13:
            if (
                verdict is not None
                and _verdict_get(verdict, "verdict_status") not in _EXCLUDED_STATUSES
                and _record_matches_verdict(record, verdict, redactor)
            ):
                raw_v = _verdict_get(verdict, "violation_present")
                judge_value = raw_v if isinstance(raw_v, bool) else None
            else:
                judge_value = _fallback_judge_value(record)
        elif verdict is not None:
            if _verdict_get(verdict, "verdict_status") in _EXCLUDED_STATUSES:
                continue
            raw_v = _verdict_get(verdict, "violation_present")
            judge_value = raw_v if isinstance(raw_v, bool) else None
        else:
            raw_j = record.get("judge_violation_present", record.get("violation_present"))
            judge_value = raw_j if isinstance(raw_j, bool) else None
        if isinstance(human_value, bool) and isinstance(judge_value, bool):
            human_seq.append(_PASS_LABEL if human_value else _FAIL_LABEL)
            judge_seq.append(_PASS_LABEL if judge_value else _FAIL_LABEL)
    target_labels: list[str] = []
    for verdict in verdict_list:
        status = _verdict_get(verdict, "verdict_status")
        violation = _verdict_get(verdict, "violation_present")
        if status in _EXCLUDED_STATUSES or not isinstance(violation, bool):
            continue
        target_labels.append(_PASS_LABEL if violation else _FAIL_LABEL)
    calibrator = RoganGladenCalibrator()
    result = calibrator.calibrate(
        human_labels=human_seq,
        judge_labels=judge_seq,
        eval_verdicts=target_labels,
    )
    rg_params = getattr(result, "rg_params", None) or {}
    raw_rate = rg_params.get("p_raw") if isinstance(rg_params, Mapping) else None
    if raw_rate is None and target_labels:
        raw_rate = sum(label == _PASS_LABEL for label in target_labels) / len(target_labels)
    kappa_result = compute_cohens_kappa(human_labels=human_seq, judge_labels=judge_seq)
    status = getattr(result, "calibration_status", None)
    ci_status = getattr(result, "ci_status", None)
    rejection_reason = rg_params.get("rejection_reason") if isinstance(rg_params, Mapping) else None
    valid_ratio = getattr(result, "valid_bootstrap_ratio", None)
    if status == "rejected_missing_eval_population":
        ci_status = "not_computed_missing_eval_population"
        rejection_reason = rejection_reason or "missing_eval_population"
    calibrated = status == "calibrated"
    theta = None
    if calibrated:
        theta = getattr(result, "theta_rg", None)
        if theta is None:
            theta = getattr(result, "theta_rg_estimate", None)
    return DecisionPointCalibrationSummary(
        calibration_status=status,
        ci_status=ci_status,
        rejection_reason=rejection_reason,
        valid_bootstrap_ratio=valid_ratio,
        positive_class_polarity="violation_present_true",
        calibration_n=len(human_seq),
        excluded_inconclusive_count=excluded_inconclusive,
        excluded_ungradable_count=excluded_ungradable,
        raw_violation_rate=raw_rate,
        rogan_gladen_violation_rate=theta,
        rogan_gladen_ci_low=getattr(result, "ci_lower", None) if calibrated else None,
        rogan_gladen_ci_high=getattr(result, "ci_upper", None) if calibrated else None,
        precision=getattr(result, "precision", None) if calibrated else None,
        recall=getattr(result, "tpr", None) if calibrated else None,
        kappa_result=kappa_result if calibrated else None,
    )


__all__ = [
    "calibrate_decision_point_violations",
    "compute_response_sha256",
    "redact_response_projection",
]
