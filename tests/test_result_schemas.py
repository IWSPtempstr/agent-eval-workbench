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
                source_trace_id="b" * 32,
                attributor_version="attr-v1",
                verification_status=status,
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
        metric_version="metrics-v1",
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
        metric_version="metrics-v1",
        cohort_mode="fixed_cohort",
        k=3,
        gradable_rate=0.92,
        ungradable_rate=0.08,
        score_label_source="workbench_passed",
        cps_status="unsolved",
    )
    assert metrics.gradable_rate == 0.92
    assert metrics.cps_status == "unsolved"


_METRICS_BASE = {
    "eval_bundle_id": "f" * 64,
    "cohort_id": "cohort-regression",
    "cohort_mode": "available_case",
    "k": 1,
    "metric_version": "metrics-v1",
}


@pytest.mark.parametrize(
    ("verdict", "source", "fields"),
    [
        ("pass", "benchmark_passed", {}),
        ("pass", "benchmark_passed", {"benchmark_passed": False}),
        ("pass", "benchmark_passed", {"workbench_passed": True}),
        ("fail", "workbench_passed", {}),
        ("fail", "workbench_passed", {"workbench_passed": True}),
        ("fail", "benchmark_passed", {"benchmark_passed": True}),
    ],
)
def test_evaluation_result_score_label_source_requires_matching_label(
    verdict: str, source: str, fields: dict[str, bool]
) -> None:
    base = {
        "source_trace_id": "a" * 32,
        "evaluator_version": "eval-v2",
        "judge_model_id": "judge-alpha",
        "verdict": verdict,
        "score_label_source": source,
    }
    with pytest.raises(ValidationError, match="score_label_source|contradicts"):
        EvaluationResult(**base, **fields)


def test_evaluation_result_score_label_source_accepts_matching_labels() -> None:
    passed = EvaluationResult(
        source_trace_id="a" * 32,
        evaluator_version="eval-v2",
        judge_model_id="judge-alpha",
        benchmark_passed=True,
        verdict="pass",
        score_label_source="benchmark_passed",
    )
    failed = EvaluationResult(
        source_trace_id="a" * 32,
        evaluator_version="eval-v2",
        judge_model_id="judge-alpha",
        workbench_passed=False,
        verdict="fail",
        score_label_source="workbench_passed",
    )
    assert passed.benchmark_passed is True
    assert failed.workbench_passed is False


@pytest.mark.parametrize("verdict", [None, "pass", "fail"])
def test_evaluation_result_forbids_ungradable_reason_without_ungradable_verdict(
    verdict: str | None,
) -> None:
    with pytest.raises(ValidationError, match="ungradable_reason"):
        EvaluationResult(
            source_trace_id="a" * 32,
            evaluator_version="eval-v2",
            judge_model_id="judge-alpha",
            verdict=verdict,
            ungradable_reason="judge_parse_error",
        )


@pytest.mark.parametrize(
    "field",
    [
        "pass_at_k",
        "pass_hat_k",
        "task_coverage_k",
        "coverage",
        "progress_score",
        "efficiency_score",
    ],
)
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_metrics_result_bounded_scores_reject_out_of_range(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        MetricsResult(**_METRICS_BASE, **{field: value})


@pytest.mark.parametrize(
    ("gradable", "ungradable"),
    [(0.9, 0.2), (0.4, 0.4), (0.0, 0.999)],
)
def test_metrics_result_gradable_and_ungradable_rates_must_sum_to_one(
    gradable: float, ungradable: float
) -> None:
    with pytest.raises(ValidationError, match=r"gradable_rate \+ ungradable_rate"):
        MetricsResult(**_METRICS_BASE, gradable_rate=gradable, ungradable_rate=ungradable)


def test_metrics_result_gradable_rate_sum_tolerates_float_epsilon() -> None:
    accepted = MetricsResult(**_METRICS_BASE, gradable_rate=0.5, ungradable_rate=0.5000005)
    assert accepted.gradable_rate == 0.5


@pytest.mark.parametrize("status", ["unsolved", "insufficient_data"])
def test_metrics_result_non_valid_cps_status_forbids_raw_cps(status: str) -> None:
    with pytest.raises(ValidationError, match="raw_cps must be None"):
        MetricsResult(**_METRICS_BASE, cps_status=status, raw_cps=0.42)


def test_metrics_result_valid_cps_status_allows_raw_cps() -> None:
    accepted = MetricsResult(**_METRICS_BASE, cps_status="valid", raw_cps=0.42)
    assert accepted.raw_cps == 0.42
    with pytest.raises(ValidationError, match="cps_status must be 'valid'"):
        MetricsResult(**_METRICS_BASE, raw_cps=2.0)
    with pytest.raises(ValidationError, match="raw_cps is required"):
        MetricsResult(**_METRICS_BASE, cps_status="valid")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_coverage", -0.1),
        ("min_coverage", 2.0),
        ("infra_error_rate", -0.1),
        ("infra_error_rate", 4.0),
        ("simulator_fault_rate", -1.0),
        ("simulator_fault_rate", 1.1),
        ("wasted_spend_pct", -1.0),
        ("wasted_spend_pct", 120.0),
        ("raw_cps", -0.5),
        ("cost_per_run", -0.1),
    ],
)
def test_metrics_result_rate_and_threshold_bounds(field: str, value: float) -> None:
    kwargs: dict[str, object] = {field: value}
    if field == "raw_cps":
        kwargs["cps_status"] = "valid"
    with pytest.raises(ValidationError):
        MetricsResult(**_METRICS_BASE, **kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pass_at_k", 0.5),
        ("pass_hat_k", 0.5),
        ("coverage", 0.9),
        ("gradable_rate", 0.9),
        ("ungradable_rate", 0.1),
        ("raw_cps", 1.2),
        ("calibrated_est_cps", 1.1),
        ("progress_score", 0.5),
        ("efficiency_score", 0.5),
        ("ci_lower", 0.1),
        ("task_latency_ms", 12.0),
    ],
)
def test_metrics_result_metric_values_require_metric_version(field: str, value: float) -> None:
    base = {key: item for key, item in _METRICS_BASE.items() if key != "metric_version"}
    extra = {"cps_status": "valid"} if field == "raw_cps" else {}
    with pytest.raises(ValidationError, match="metric_version"):
        MetricsResult(**base, **extra, **{field: value})


@pytest.mark.parametrize("field", ["eval_cost_usd", "judge_cost_usd", "judge_cost"])
def test_cost_result_eval_costs_require_eval_id(field: str) -> None:
    with pytest.raises(ValidationError, match="eval_id"):
        CostResult(
            source_trace_id="a" * 32,
            pricing_version="prices-2026-01",
            **{field: 0.01},
        )
    accepted = CostResult(
        source_trace_id="a" * 32,
        eval_id="eval-1",
        pricing_version="prices-2026-01",
        **{field: 0.01},
    )
    assert getattr(accepted, field) == 0.01


@pytest.mark.parametrize("status", ["rule_supported", "judge_supported", "replay_supported"])
def test_attribution_non_inconclusive_requires_attributor_version(status: str) -> None:
    with pytest.raises(ValidationError, match="attributor_version"):
        AttributionResult(source_trace_id="b" * 32, verification_status=status)
    accepted = AttributionResult(
        source_trace_id="b" * 32,
        attributor_version="attr-v1",
        verification_status=status,
    )
    assert accepted.attributor_version == "attr-v1"


def test_attribution_inconclusive_allows_missing_attributor_version() -> None:
    assert AttributionResult(source_trace_id="b" * 32).verification_status == "inconclusive"


def test_replay_run_source_and_parent_trace_ids_must_match() -> None:
    with pytest.raises(ValidationError, match="source_trace_id and parent_trace_id"):
        ReplayRun(
            source_trace_id="a" * 32,
            parent_trace_id="b" * 32,
            replay_trace_id="c" * 32,
            replay_mode="exact_replay",
        )
    equal = ReplayRun(
        source_trace_id="a" * 32,
        parent_trace_id="a" * 32,
        replay_trace_id="c" * 32,
        replay_mode="exact_replay",
    )
    assert equal.source_trace_id == equal.parent_trace_id
