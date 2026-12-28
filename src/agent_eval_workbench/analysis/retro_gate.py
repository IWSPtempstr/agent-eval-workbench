"""Independent promotion gate recomputation, exact ΔCPS pricing, and evidence hashing."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli.common import CLIConfigError
from agent_eval_workbench.evaluation.decision_point_continuation import ContinuationResult
from agent_eval_workbench.metrics.pricing import PricingTable, default_pricing_path
from agent_eval_workbench.schemas.decision_point import DecisionPointEvaluation
from agent_eval_workbench.schemas.primitives import canonical_json

_RATE_MULTIPLIER = Decimal("1000000")


def compute_evidence_sha256(evidence: Mapping[str, Any]) -> str:
    """Canonical hash of the promotion evidence payload excluding its self digest."""

    data = {key: value for key, value in evidence.items() if key != "evidence_sha256"}
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def compute_evaluated_intervention_sha256(baseline_text: str, candidate_text: str) -> str:
    """Bind the exact paired baseline/candidate system appendix texts."""

    payload = {
        "baseline_system_appendix_sha256": hashlib.sha256(
            baseline_text.encode("utf-8")
        ).hexdigest(),
        "candidate_system_appendix_sha256": hashlib.sha256(
            candidate_text.encode("utf-8")
        ).hexdigest(),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _finite_nonneg_decimal(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise CLIConfigError(f"{label} must be a finite non-negative number")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise CLIConfigError(f"{label} must be a finite non-negative number") from None
    if not number.is_finite() or number < 0:
        raise CLIConfigError(f"{label} must be a finite non-negative number")
    return number


def load_evaluated_model_pricing(model: str, pricing_path: str | Path | None) -> dict[str, str]:
    """Lock exact evaluated_model-only per-token prices (never multi-role max/placeholder)."""

    path = Path(pricing_path) if pricing_path is not None else default_pricing_path()
    if not path.is_file():
        raise CLIConfigError(f"pricing table not found: {path}")
    try:
        table = PricingTable.from_yaml(path)
    except Exception as exc:  # noqa: BLE001
        raise CLIConfigError(f"failed to load pricing table: {exc}") from None
    pricing = table.get(model)
    if pricing is None:
        raise CLIConfigError(f"no evaluated_model pricing entry for {model!r}")
    input_rate = _finite_nonneg_decimal(pricing.input_per_million, "input price")
    output_rate = _finite_nonneg_decimal(pricing.output_per_million, "output price")
    if input_rate <= 0 or output_rate <= 0:
        raise CLIConfigError("evaluated_model pricing is missing or placeholder 0.0")
    return {
        "model_id": model,
        "pricing_version": table.pricing_version,
        "input_price_per_token": str(input_rate / _RATE_MULTIPLIER),
        "output_price_per_token": str(output_rate / _RATE_MULTIPLIER),
    }


def _usage_tokens(usage: Any) -> tuple[Decimal, Decimal] | None:
    if not isinstance(usage, Mapping):
        return None
    input_raw = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_raw = usage.get("completion_tokens", usage.get("output_tokens"))
    if input_raw is None or output_raw is None:
        return None
    try:
        input_tokens = _finite_nonneg_decimal(input_raw, "input tokens")
        output_tokens = _finite_nonneg_decimal(output_raw, "output tokens")
    except CLIConfigError:
        return None
    return input_tokens, output_tokens


def _usage_cost_decimal(usage: Any, input_price: Decimal, output_price: Decimal) -> Decimal | None:
    tokens = _usage_tokens(usage)
    if tokens is None:
        return None
    input_tokens, output_tokens = tokens
    if input_tokens + output_tokens <= 0:
        return None
    return input_tokens * input_price + output_tokens * output_price


def _collect_usage_records(results: Sequence[ContinuationResult]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for result in results:
        turns = result.rollout_turns or ()
        expected_turns = len(turns) if turns else 1
        usages = list(result.turn_usages) if result.turn_usages else []
        if not usages and result.usage is not None:
            usages = [result.usage]
        for index in range(expected_turns):
            usage = usages[index] if index < len(usages) else None
            records.append(
                {
                    "instance_id": result.instance_id,
                    "turn_index": index + 1,
                    "usage": dict(usage) if isinstance(usage, Mapping) else None,
                }
            )
    return records


def _verdict_map(evaluation: DecisionPointEvaluation, label: str) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for verdict in evaluation.verdicts:
        if verdict.instance_id in mapping:
            raise CLIConfigError(f"duplicate instance_id {verdict.instance_id!r} in {label}")
        mapping[verdict.instance_id] = verdict
    return mapping


def _calibration_for_gate(
    verdicts: tuple[Any, ...],
    labels: Any,
    evidence: Mapping[str, Any],
) -> tuple[str, float | None, float | None]:
    from agent_eval_workbench.evaluation.decision_point_calibration import (
        calibrate_decision_point_violations,
    )

    judge_models = tuple(evidence.get("judge_models") or ())
    try:
        calibration = calibrate_decision_point_violations(
            verdicts,
            labels,
            judge_models=judge_models or None,
            allow_judge_mismatch=bool(evidence.get("allow_judge_mismatch", False)),
            expected_evaluated_model=str(evidence.get("evaluated_model") or ""),
            allow_legacy_unscoped=bool(evidence.get("allow_legacy_unscoped", False)),
        )
    except Exception:  # noqa: BLE001 - fall back to raw verdicts only when label calibration fails
        calibration = None
    if (
        calibration is not None
        and calibration.calibration_status == "calibrated"
        and calibration.ci_status == "valid"
        and calibration.rogan_gladen_violation_rate is not None
    ):
        return "calibrated_rogan_gladen", calibration.rogan_gladen_violation_rate, None
    gradable = sum(verdict.violation_present is not None for verdict in verdicts)
    violation_true = sum(verdict.violation_present is True for verdict in verdicts)
    raw_rate = (violation_true / gradable) if gradable else None
    return "raw_violation_rate", None, raw_rate


def _pair_rate(
    base_cal: tuple[str, float | None, float | None],
    cand_cal: tuple[str, float | None, float | None],
) -> tuple[str, float | None, float | None]:
    if base_cal[0] == cand_cal[0] == "calibrated_rogan_gladen":
        return "calibrated_rogan_gladen", base_cal[1], cand_cal[1]
    return "raw_violation_rate", base_cal[2], cand_cal[2]


def _arm_costs(
    evidence: Mapping[str, Any],
    arm: str,
    expected_turns: Mapping[str, int],
    input_price: Decimal,
    output_price: Decimal,
) -> tuple[dict[str, Decimal] | None, str | None]:
    records = evidence.get("usage_records", {}).get(arm)
    if not isinstance(records, list):
        return None, f"usage_records_missing_{arm}"
    by_instance: dict[str, dict[int, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            return None, f"usage_record_invalid_{arm}"
        instance_id = record.get("instance_id")
        turn_index = record.get("turn_index")
        if (
            not isinstance(instance_id, str)
            or not instance_id
            or not isinstance(turn_index, int)
            or isinstance(turn_index, bool)
            or turn_index < 1
        ):
            return None, f"usage_record_invalid_{arm}"
        slot = by_instance.setdefault(instance_id, {})
        if turn_index in slot:
            return None, f"usage_record_duplicate_{arm}"
        slot[turn_index] = record.get("usage")
    if set(by_instance) != set(expected_turns):
        return None, f"usage_instance_set_mismatch_{arm}"
    costs: dict[str, Decimal] = {}
    for instance_id, turns in expected_turns.items():
        slot = by_instance[instance_id]
        if set(slot) != set(range(1, turns + 1)):
            return None, f"usage_turn_missing_{arm}"
        total = Decimal("0")
        for turn_index in range(1, turns + 1):
            cost = _usage_cost_decimal(slot[turn_index], input_price, output_price)
            if cost is None:
                return None, f"usage_invalid_or_placeholder_{arm}"
            total += cost
        costs[instance_id] = total
    return costs, None


def compute_promotion_gate(
    evidence: Mapping[str, Any],
    *,
    cited_failure_instance_ids: Sequence[str],
    max_delta_cps: Decimal,
    min_repaired_flips: int = 1,
) -> dict[str, Any]:
    """Independently recompute the paired promotion gate from embedded raw facts."""

    reasons: list[str] = []
    summary: dict[str, Any] = {
        "passed": False,
        "cps_status": "insufficient_data",
        "reasons": reasons,
    }
    try:
        baseline = DecisionPointEvaluation.model_validate(evidence.get("baseline_eval"))
        candidate = DecisionPointEvaluation.model_validate(evidence.get("candidate_eval"))
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"invalid_evaluation_document: {type(exc).__name__}")
        return summary
    if baseline.evaluation_sha256 != evidence.get(
        "baseline_eval_sha256"
    ) or candidate.evaluation_sha256 != evidence.get("candidate_eval_sha256"):
        reasons.append("evaluation_sha256_mismatch")
    if baseline.benchmark_sha256 != evidence.get("benchmark_sha256") or (
        candidate.benchmark_sha256 != evidence.get("benchmark_sha256")
    ):
        reasons.append("benchmark_sha256_mismatch")
    if (
        baseline.benchmark_sha256 != candidate.benchmark_sha256
        or baseline.evaluated_model != candidate.evaluated_model
        or baseline.seed != candidate.seed
        or baseline.max_turns != candidate.max_turns
        or baseline.simulator_model != candidate.simulator_model
    ):
        reasons.append("paired_conditions_mismatch")
    base_map = _verdict_map(baseline, "baseline")
    cand_map = _verdict_map(candidate, "candidate")
    if set(base_map) != set(cand_map):
        reasons.append("paired_instance_set_mismatch")
        return summary
    for instance_id in sorted(base_map):
        if base_map[instance_id].judge_models != cand_map[instance_id].judge_models:
            reasons.append(f"judge_panel_mismatch:{instance_id}")
            break

    base_pass = sum(v.verdict_status == "pass" for v in baseline.verdicts)
    cand_pass = sum(v.verdict_status == "pass" for v in candidate.verdicts)
    base_fail = sum(v.verdict_status == "fail" for v in baseline.verdicts)
    cand_fail = sum(v.verdict_status == "fail" for v in candidate.verdicts)
    base_gradable = base_pass + base_fail
    cand_gradable = cand_pass + cand_fail
    summary.update(
        baseline_pass_count=base_pass,
        candidate_pass_count=cand_pass,
        baseline_gradable_count=base_gradable,
        candidate_gradable_count=cand_gradable,
    )
    if base_pass == 0 or cand_pass == 0:
        summary["cps_status"] = "unsolved"
        reasons.append("zero_solved_arm")
        return summary
    if cand_gradable < base_gradable:
        reasons.append("paired_coverage_regression")
    for instance_id, base_verdict in base_map.items():
        if base_verdict.verdict_status == "fail" and cand_map[instance_id].verdict_status in (
            "ungradable",
            "inconclusive_single_turn",
        ):
            reasons.append(f"baseline_fail_became_ungradable:{instance_id}")

    if str(evidence.get("evaluated_model") or "") != baseline.evaluated_model:
        reasons.append("evaluated_model_mismatch")
    base_turns: dict[str, int] = {}
    cand_turns: dict[str, int] = {}
    for instance_id, verdict in base_map.items():
        base_turns[instance_id] = (
            verdict.turns_executed if verdict.turns_executed is not None else 1
        )
    for instance_id, verdict in cand_map.items():
        cand_turns[instance_id] = (
            verdict.turns_executed if verdict.turns_executed is not None else 1
        )
    pricing = evidence.get("evaluated_model_pricing")
    if not isinstance(pricing, Mapping):
        reasons.append("evaluated_model_pricing_missing")
        return summary
    input_price = Decimal(str(pricing.get("input_price_per_token", "0")))
    output_price = Decimal(str(pricing.get("output_price_per_token", "0")))
    if (
        not input_price.is_finite()
        or not output_price.is_finite()
        or input_price <= 0
        or output_price <= 0
    ):
        reasons.append("evaluated_model_pricing_placeholder")
        return summary
    base_costs, base_err = _arm_costs(evidence, "baseline", base_turns, input_price, output_price)
    cand_costs, cand_err = _arm_costs(evidence, "candidate", cand_turns, input_price, output_price)
    if base_err:
        reasons.append(base_err)
    if cand_err:
        reasons.append(cand_err)
    if base_err or cand_err:
        return summary
    assert base_costs is not None and cand_costs is not None
    base_total_cost = sum(base_costs.values(), Decimal("0"))
    cand_total_cost = sum(cand_costs.values(), Decimal("0"))
    base_cps = base_total_cost / Decimal(base_pass)
    cand_cps = cand_total_cost / Decimal(cand_pass)
    delta_cps = cand_cps - base_cps
    summary.update(
        baseline_total_continuation_cost_usd=str(base_total_cost),
        candidate_total_continuation_cost_usd=str(cand_total_cost),
        baseline_cps=str(base_cps),
        candidate_cps=str(cand_cps),
        delta_cps=str(delta_cps),
        max_delta_cps=str(max_delta_cps),
        cps_status="valid",
    )
    if delta_cps > max_delta_cps:
        reasons.append("delta_cps_exceeded")

    base_cal = _calibration_for_gate(baseline.verdicts, evidence.get("labels_document"), evidence)
    cand_cal = _calibration_for_gate(candidate.verdicts, evidence.get("labels_document"), evidence)
    source, base_v, cand_v = _pair_rate(base_cal, cand_cal)
    summary.update(
        violation_rate_source=source,
        baseline_violation_rate=base_v,
        candidate_violation_rate=cand_v,
    )
    if base_v is not None and cand_v is not None and cand_v > base_v:
        reasons.append("global_violation_rate_regression")
    base_pass_rate = base_pass / base_gradable if base_gradable else None
    cand_pass_rate = cand_pass / cand_gradable if cand_gradable else None
    summary.update(baseline_pass_rate=base_pass_rate, candidate_pass_rate=cand_pass_rate)
    if (
        base_pass_rate is not None
        and cand_pass_rate is not None
        and cand_pass_rate < base_pass_rate
    ):
        reasons.append("pass_rate_regression")

    repaired: list[str] = []
    for instance_id in sorted(set(cited_failure_instance_ids)):
        bv = base_map.get(instance_id)
        cv = cand_map.get(instance_id)
        if (
            bv is not None
            and cv is not None
            and bv.verdict_status == "fail"
            and cv.verdict_status == "pass"
        ):
            repaired.append(instance_id)
    summary["repaired_instance_ids"] = repaired
    if len(repaired) < min_repaired_flips:
        reasons.append("no_repaired_cited_failure_flip")
    summary["passed"] = not reasons
    return summary


__all__ = [
    "compute_evaluated_intervention_sha256",
    "compute_evidence_sha256",
    "compute_promotion_gate",
    "load_evaluated_model_pricing",
]
