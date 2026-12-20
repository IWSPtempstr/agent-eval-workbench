"""T-004 contract tests: independent derived result objects (multiple versions per trace)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from _support import _active_trajectory
from agent_eval_workbench.schemas import (
    AttributionResult,
    CalibrationResult,
    CostResult,
    EvaluationResult,
    MetricsResult,
    ReplayRun,
)


def test_multiple_judges_and_repricing_coexist_on_same_trace() -> None:
    trajectory = _active_trajectory()
    trace_id = trajectory.trace_id

    judge_a = EvaluationResult(
        source_trace_id=trace_id,
        evaluator_version="eval-v1",
        judge_model_id="judge-alpha",
        benchmark_passed=True,
        judge_usage={"input_tokens": 100, "output_tokens": 20},
    )
    judge_b = EvaluationResult(
        source_trace_id=trace_id,
        evaluator_version="eval-v1",
        judge_model_id="judge-beta",
        benchmark_passed=False,
        judge_cost=0.002,
    )
    assert judge_a.judge_model_id != judge_b.judge_model_id
    assert judge_a.source_trace_id == judge_b.source_trace_id == trace_id
    assert judge_a.judge_usage.input_tokens == 100  # type: ignore[union-attr]

    pricing_v1 = CostResult(
        source_trace_id=trace_id,
        pricing_version="prices-2026-01",
        execution_cost_usd=0.01,
        total_billed_spend=0.011,
    )
    pricing_v2 = CostResult(
        source_trace_id=trace_id,
        pricing_version="prices-2026-02",
        execution_cost_usd=0.008,
        total_billed_spend=0.009,
        currency="usd",
    )
    assert {pricing_v1.pricing_version, pricing_v2.pricing_version} == {
        "prices-2026-01",
        "prices-2026-02",
    }
    assert pricing_v2.currency == "USD"

    # Raw trajectory remains untouched and carries no derived fields.
    dumped = trajectory.model_dump(mode="json")
    for derived_key in ("judge_cost", "pricing_version", "benchmark_passed", "cost_ledgers"):
        assert derived_key not in dumped
    with pytest.raises(ValidationError):
        CostResult(source_trace_id=trace_id)  # missing pricing_version


def test_attribution_allows_inconclusive_and_rejects_unknown_status() -> None:
    attribution = AttributionResult(
        source_trace_id="b" * 32,
        attributor_version="attr-v1",
        verification_status="inconclusive",
        first_faulty_step=1,
    )
    assert attribution.verification_status == "inconclusive"
    for status in ("rule_supported", "judge_supported", "replay_supported"):
        assert (
            AttributionResult(
                source_trace_id="b" * 32, verification_status=status
            ).verification_status
            == status
        )
    with pytest.raises(ValidationError):
        AttributionResult(source_trace_id="b" * 32, verification_status="guessed")


def test_calibration_metrics_and_replay_models() -> None:
    calibration = CalibrationResult(
        calibration_dataset_id="calib-set-v1",
        eval_bundle_id="f" * 64,
        judge_version="judge-v1",
        confusion_matrix={"tp": 8, "fp": 1, "tn": 9, "fn": 2},
    )
    assert calibration.judge_version == "judge-v1"

    fixed = MetricsResult(
        eval_bundle_id="f" * 64,
        cohort_id="cohort-1",
        cohort_mode="fixed_cohort",
        k=3,
        pass_hat_k=0.5,
        task_coverage_k=0.95,
    )
    available = MetricsResult(
        eval_bundle_id="f" * 64,
        cohort_id="cohort-2",
        cohort_mode="available_case",
        k=1,
    )
    assert fixed.pass_pow_k == fixed.pass_k == 0.5
    assert fixed.task_coverage_k == fixed.coverage == 0.95
    assert available.cohort_mode == "available_case"
    with pytest.raises(ValidationError):
        MetricsResult(eval_bundle_id="f" * 64, cohort_id="c", cohort_mode="best_effort")
    with pytest.raises(ValidationError):
        MetricsResult(eval_bundle_id="f" * 64, cohort_id="c", cohort_mode="fixed_cohort", k=0)

    replay = ReplayRun(
        parent_trace_id="b" * 32,
        replay_trace_id="c" * 32,
        mode="counterfactual_replay",
        replay_from_step=1,
        checkpoint_ref="ckpt://retail-002/1",
    )
    assert replay.source_trace_id == "b" * 32
    assert replay.replay_mode == "counterfactual_replay"
    with pytest.raises(ValidationError):
        ReplayRun(replay_mode="teleport")


def test_evaluation_result_three_state_verdict_and_metrics_gradable_fields() -> None:
    passed = EvaluationResult(
        source_trace_id="a" * 32,
        evaluator_version="eval-v2",
        judge_model_id="judge-alpha",
        workbench_passed=True,
        verdict="pass",
        score_label_source="workbench_passed",
    )
    assert passed.verdict == "pass"

    failed = EvaluationResult(
        source_trace_id="a" * 32,
        evaluator_version="eval-v2",
        judge_model_id="judge-alpha",
        workbench_passed=False,
        verdict="fail",
    )
    assert failed.verdict == "fail"

    ungradable = EvaluationResult(
        source_trace_id="a" * 32,
        evaluator_version="eval-v2",
        judge_model_id="judge-alpha",
        verdict="ungradable",
        ungradable_reason="missing_tool_observation",
    )
    assert ungradable.verdict == "ungradable"
    assert ungradable.workbench_passed is None

    with pytest.raises(ValidationError, match="ungradable_reason"):
        EvaluationResult(
            source_trace_id="a" * 32,
            evaluator_version="eval-v2",
            judge_model_id="judge-alpha",
            verdict="ungradable",
        )
    with pytest.raises(ValidationError, match="workbench_passed"):
        EvaluationResult(
            source_trace_id="a" * 32,
            evaluator_version="eval-v2",
            judge_model_id="judge-alpha",
            verdict="ungradable",
            ungradable_reason="judge_parse_error",
            workbench_passed=False,
        )
    with pytest.raises(ValidationError, match="contradicts"):
        EvaluationResult(
            source_trace_id="a" * 32,
            evaluator_version="eval-v2",
            judge_model_id="judge-alpha",
            verdict="pass",
            workbench_passed=False,
        )

    metrics = MetricsResult(
        eval_bundle_id="f" * 64,
        cohort_id="cohort-3state",
        cohort_mode="fixed_cohort",
        k=3,
        gradable_rate=0.92,
        ungradable_rate=0.08,
        score_label_source="workbench_passed",
        cps_status="unsolved",
    )
    assert metrics.gradable_rate == 0.92
    assert metrics.cps_status == "unsolved"
