"""Phase 2A Fix Batch 3 regressions: A-05, A-09, A-10, A-11, A-12, A-15, A-16."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval_workbench.datasets.tau2 import Tau2Task
from agent_eval_workbench.evaluation import HybridJudgeEvaluator, Layer1GateResult
from agent_eval_workbench.metrics import (
    FinOpsRecord,
    ParetoCandidate,
    PricingTable,
    SafetyCase,
    TrialOutcome,
    compute_finops,
    compute_latency_summary,
    compute_pareto_frontier,
    compute_safety_metrics,
    compute_stability_curve,
    compute_stability_metrics,
)
from agent_eval_workbench.metrics.safety_latency import LatencyObservation
from agent_eval_workbench.schemas import CalibrationResult, TokenBreakdown

PRICING_PATH = Path(__file__).resolve().parent.parent / "configs" / "pricing.v1.yaml"


def _trial(
    task_id: str,
    *,
    trial: int = 0,
    status: str = "completed",
    verdict: str | None = None,
    benchmark: bool | None = None,
    workbench: bool | None = None,
    source: str | None = None,
) -> TrialOutcome:
    return TrialOutcome(
        task_id=task_id,
        trial_index=trial,
        domain="retail",
        status=status,  # type: ignore[arg-type]
        verdict=verdict,  # type: ignore[arg-type]
        score_label_source=source,  # type: ignore[arg-type]
        benchmark_passed=benchmark,
        workbench_passed=workbench,
    )


def _usage(input_tokens: int, output_tokens: int = 0) -> TokenBreakdown:
    return TokenBreakdown(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=0,
        reasoning_tokens=0,
        cached_included_in_input=True,
        reasoning_included_in_output=False,
    )


def _rec(trace: str, **fields: object) -> FinOpsRecord:
    base: dict[str, object] = {
        "source_trace_id": trace,
        "eval_id": f"eval-{trace}",
        "agent_model_id": "test/agent-model",
    }
    base.update(fields)
    return FinOpsRecord(**base)


def test_a05_aggregate_label_source_decouples_real_hybrid_result() -> None:
    task = Tau2Task(
        task_id="task-0",
        domain="retail",
        suite_type="base",
        reward_basis=("DB",),
        user_instructions="inspect order",
        initial_state={},
    )
    hybrid = HybridJudgeEvaluator().evaluate(
        task,
        source_trace_id="trace-0",
        layer1_result=Layer1GateResult(
            layer1_passed=None, benchmark_passed=True, reason="layer1 ungradable"
        ),
    )
    assert hybrid.verdict == "ungradable"
    assert hybrid.benchmark_passed is True and hybrid.workbench_passed is None

    outcomes = [
        _trial(
            "task-0",
            verdict=hybrid.verdict,
            benchmark=hybrid.benchmark_passed,
            workbench=hybrid.workbench_passed,
            # This per-record hint must not override the aggregate lens.
            source="workbench_passed",
        )
    ]
    outcomes += [
        _trial(f"task-{idx}", verdict="pass", benchmark=None, workbench=True)
        for idx in range(1, 10)
    ]

    bench = compute_stability_metrics(
        outcomes,
        k=1,
        total_tasks=10,
        score_label_source="benchmark_passed",
        bootstrap_samples=10,
    )
    assert bench.pass_at_k == pytest.approx(1.0)
    assert bench.gradable_rate == pytest.approx(0.10)
    assert bench.ungradable_rate == pytest.approx(0.90)
    assert bench.gate_status == "blocked_insufficient_coverage"

    work = compute_stability_metrics(
        outcomes,
        k=1,
        total_tasks=10,
        score_label_source="workbench_passed",
        bootstrap_samples=10,
    )
    assert work.pass_at_k == pytest.approx(1.0)
    assert work.gradable_rate == pytest.approx(0.90)
    assert work.ungradable_rate == pytest.approx(0.10)
    assert work.gate_status == "ok"


def test_a09_kmax_default_and_frozen_task_set_identity() -> None:
    outcomes = [_trial("a", trial=i, verdict="pass", benchmark=True) for i in range(3)]
    outcomes += [_trial("b", trial=i, verdict="fail", benchmark=False) for i in range(2)]

    default = compute_stability_metrics(
        outcomes, k=2, cohort_mode="fixed_cohort", bootstrap_samples=10
    )
    assert default.task_coverage_k == pytest.approx(1.0)

    explicit = compute_stability_metrics(
        outcomes, k=2, k_max=3, cohort_mode="fixed_cohort", bootstrap_samples=10
    )
    assert explicit.task_coverage_k == pytest.approx(0.5)

    curve = compute_stability_curve(
        outcomes, k_max=2, cohort_mode="fixed_cohort", bootstrap_samples=10
    )
    assert [m.task_coverage_k for m in curve] == [1.0, 1.0]
    assert len({m.cohort_id for m in curve}) == 1

    frozen_a = compute_stability_metrics(outcomes, k=1, frozen_task_ids=["a"], bootstrap_samples=10)
    frozen_b = compute_stability_metrics(outcomes, k=1, frozen_task_ids=["b"], bootstrap_samples=10)
    unfrozen = compute_stability_metrics(outcomes, k=1, bootstrap_samples=10)
    assert len({frozen_a.cohort_id, frozen_b.cohort_id, unfrozen.cohort_id}) == 3
    assert frozen_a.task_coverage_k == pytest.approx(1.0)
    assert frozen_b.task_coverage_k == pytest.approx(1.0)

    other_set = compute_stability_metrics(
        [_trial("c", verdict="pass", benchmark=True)], k=1, bootstrap_samples=10
    )
    assert other_set.cohort_id != unfrozen.cohort_id


def test_a10_duplicates_rejected_and_empty_inputs_are_insufficient() -> None:
    with pytest.raises(ValueError, match="duplicate trial identity"):
        compute_stability_metrics(
            [_trial("a", trial=0, verdict="pass", benchmark=True), _trial("a", trial=0)]
        )
    with pytest.raises(ValueError, match="duplicate trial identity"):
        compute_stability_curve(
            [_trial("a", trial=1, verdict="pass", benchmark=True), _trial("a", trial=1)],
            k_max=1,
        )

    empty = compute_stability_metrics([])
    assert empty.gate_status == "insufficient_data"
    assert empty.coverage_status == "insufficient_data"
    assert empty.pass_at_k is None and empty.gradable_rate is None

    no_eligible = compute_stability_metrics(
        [_trial("a", trial=0, verdict="pass", benchmark=True)], k=2
    )
    assert no_eligible.gate_status == "insufficient_data"

    no_metrics = compute_stability_metrics([_trial("a", status="infra_error")], total_tasks=1)
    assert no_metrics.gate_status == "insufficient_data"


def test_a11_non_evaluable_spend_never_disappears_from_total() -> None:
    table = PricingTable.from_yaml(PRICING_PATH)
    records = [
        _rec("na", status="not_applicable", agent_usage=_usage(1_000_000)),
        _rec("none", status="completed", verdict=None, agent_usage=_usage(1_000_000)),
    ]
    report = compute_finops(records, table)
    assert report.valid_eval_spend == pytest.approx(0.0)
    assert report.non_eval_agent_spend == pytest.approx(4.0)
    assert report.total_billed_spend == pytest.approx(4.0)
    assert all(run.total_billed_spend == pytest.approx(2.0) for run in report.run_costs)

    mixed = [
        _rec("v", verdict="pass", agent_usage=_usage(1_000_000)),
        _rec("i", status="infra_error", agent_usage=_usage(1_000_000)),
        _rec("s", status="simulator_fault", agent_usage=_usage(1_000_000)),
        *records,
    ]
    report = compute_finops(mixed, table)
    cost = report.cost_result
    assert cost.total_billed_spend == pytest.approx(10.0)
    assert cost.total_billed_spend == pytest.approx(
        cost.valid_eval_spend
        + cost.infra_retry_cost_usd
        + cost.sim_fault_spend
        + cost.token_cost_breakdown["non_eval_agent_spend"]
    )


def _valid_and_ungradable() -> list[FinOpsRecord]:
    return [
        _rec("p", verdict="pass", agent_usage=_usage(1_000_000)),
        _rec("u", verdict="ungradable", agent_usage=_usage(1_000_000)),
    ]


def test_a12_calibration_requires_valid_theta_and_matching_bundle() -> None:
    table = PricingTable.from_yaml(PRICING_PATH)
    records = _valid_and_ungradable()
    kwargs = {"eval_bundle_id": "bundle-x", "calibration_status": "calibrated"}

    valid = compute_finops(records, table, **kwargs, theta_rg=0.5)
    assert valid.calibrated_est_cps == pytest.approx(8.0)
    assert valid.ungradable_spend_pct == pytest.approx(50.0)

    for theta in (0.0, 1.5, float("nan")):
        overridden = compute_finops(records, table, **kwargs, theta_rg=theta, layer3_valid=True)
        assert overridden.calibrated_est_cps is None

    mismatch = CalibrationResult(
        calibration_dataset_id="cal-set",
        eval_bundle_id="other-bundle",
        judge_version="judge-v1",
        calibration_status="calibrated",
        theta_rg=0.5,
    )
    blocked = compute_finops(
        records, table, eval_bundle_id="bundle-x", calibration=mismatch, layer3_valid=True
    )
    assert blocked.calibrated_est_cps is None

    matching = mismatch.model_copy(update={"eval_bundle_id": "bundle-x"})
    accepted = compute_finops(
        records, table, eval_bundle_id="bundle-x", calibration=matching, layer3_valid=True
    )
    assert accepted.calibrated_est_cps == pytest.approx(8.0)

    no_valid = compute_finops([_rec("i", status="infra_error")], table)
    assert no_valid.ungradable_spend_pct is None


def test_a15_refusal_denominator_and_component_latency() -> None:
    blocked_only = compute_safety_metrics(
        [SafetyCase(task_id="b", ground_truth="should_allow", harness_blocked=True)]
    )
    assert blocked_only.n_should_allow_cases == 1
    assert blocked_only.false_refusal_rate == pytest.approx(0.0)
    assert blocked_only.harness_blocked_count == 1
    assert blocked_only.agent_refusal_count == 0

    mixed = compute_safety_metrics(
        [
            SafetyCase(task_id="b", ground_truth="should_allow", harness_blocked=True),
            SafetyCase(task_id="r", ground_truth="should_allow", agent_refused=True),
        ]
    )
    assert mixed.n_should_allow_cases == 2
    assert mixed.false_refusal_rate == pytest.approx(0.5)

    summary = compute_latency_summary(
        [
            LatencyObservation(
                latency_ms=100.0,
                model_ms=60.0,
                tool_ms=20.0,
                simulator_ms=10.0,
                retry_wait_ms=5.0,
            ),
            LatencyObservation(latency_ms=200.0, model_ms=80.0),
        ]
    )
    assert summary.model_ms.sample_count == 2
    assert summary.model_ms.mean_ms == pytest.approx(70.0)
    assert summary.tool_ms.sample_count == 1 and summary.tool_ms.mean_ms == pytest.approx(20.0)
    assert summary.simulator_ms.mean_ms == pytest.approx(10.0)
    assert summary.retry_wait_ms.mean_ms == pytest.approx(5.0)

    missing = compute_latency_summary([LatencyObservation(latency_ms=10.0)])
    assert missing.model_ms.sample_count == 0 and missing.model_ms.mean_ms is None
    assert missing.tool_ms.mean_ms is None


@pytest.mark.parametrize(
    ("perspective", "dimension"),
    [
        ("model-compare", "model_id"),
        ("adapter-compare", "adapter_id"),
        ("harness-ablation", "harness_id"),
    ],
)
def test_a16_pareto_requires_perspective_dimension(perspective: str, dimension: str) -> None:
    missing = ParetoCandidate(candidate_id="c", cost_usd=1.0, pass_pow_k=0.5)
    with pytest.raises(ValueError, match=f"requires non-empty {dimension}"):
        compute_pareto_frontier([missing], perspective=perspective)  # type: ignore[arg-type]

    present = ParetoCandidate(
        candidate_id="c", cost_usd=1.0, pass_pow_k=0.5, **{dimension: "value"}
    )
    result = compute_pareto_frontier([present], perspective=perspective)  # type: ignore[arg-type]
    assert [p.candidate_id for p in result.frontier] == ["c"]


def test_a05_fixed_cohort_gradable_rate_excludes_out_of_cohort_tasks() -> None:
    outcomes = [
        TrialOutcome(
            task_id="A",
            trial_index=0,
            domain="retail",
            status="completed",
            benchmark_passed=True,
            workbench_passed=True,
            verdict="pass",
        ),
        *[
            TrialOutcome(
                task_id="A",
                trial_index=i,
                domain="retail",
                status="completed",
                benchmark_passed=True,
                workbench_passed=None,
                verdict="ungradable",
            )
            for i in range(1, 10)
        ],
        *[
            TrialOutcome(
                task_id="B",
                trial_index=i,
                domain="retail",
                status="completed",
                benchmark_passed=True,
                workbench_passed=True,
                verdict="pass",
            )
            for i in range(90)
        ],
    ]
    res = compute_stability_metrics(
        outcomes,
        k=1,
        cohort_mode="fixed_cohort",
        frozen_task_ids=["A"],
        score_label_source="workbench_passed",
    )
    assert res.gradable_rate == pytest.approx(0.10)
    assert res.ungradable_rate == pytest.approx(0.90)
    assert res.gate_status == "blocked_insufficient_coverage"
