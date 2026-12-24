"""Polarity-safe Rogan-Gladen and Cohen kappa calibration for decision-point verdicts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agent_eval_workbench.evaluation.calibration import RoganGladenCalibrator
from agent_eval_workbench.evaluation.kappa import compute_cohens_kappa
from agent_eval_workbench.schemas.decision_point import DecisionPointCalibrationSummary

_EXCLUDED_STATUSES = ("inconclusive_single_turn", "ungradable")
_PASS_LABEL, _FAIL_LABEL = "pass", "fail"


def _verdict_get(verdict: Any, name: str, default: Any = None) -> Any:
    if isinstance(verdict, Mapping):
        return verdict.get(name, default)
    return getattr(verdict, name, default)


def _normalize_human_records(human_labels: Any) -> list[dict[str, Any]]:
    if isinstance(human_labels, Mapping):
        return [
            dict(value, instance_id=key)
            if isinstance(value, Mapping)
            else {"instance_id": key, "human_violation_present": value}
            for key, value in human_labels.items()
        ]
    if isinstance(human_labels, (list, tuple)):
        return [
            dict(entry) if isinstance(entry, Mapping) else {"human_violation_present": entry}
            for entry in human_labels
        ]
    return []


def calibrate_decision_point_violations(
    verdicts: Sequence[Any], human_labels: Any = None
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
        instance_id = record.get("instance_id")
        human_value = record.get("human_violation_present")
        verdict = verdict_by_id.get(instance_id) if isinstance(instance_id, str) else None
        if verdict is not None:
            if _verdict_get(verdict, "verdict_status") in _EXCLUDED_STATUSES:
                continue
            judge_value = _verdict_get(verdict, "violation_present")
        else:
            judge_value = record.get("judge_violation_present", record.get("violation_present"))
            if not isinstance(judge_value, bool) and not isinstance(human_value, bool):
                continue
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


__all__ = ["calibrate_decision_point_violations"]
