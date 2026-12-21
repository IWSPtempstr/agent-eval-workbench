"""T-012 tests: stability, safety, latency, pricing, FinOps, and Pareto frontiers."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_eval_workbench.metrics import (
    FinOpsRecord,
    ModelPricing,
    PricingTable,
    SafetyCase,
    TrialOutcome,
    compute_finops,
    compute_latency_summary,
    compute_pareto_frontier,
    compute_run_cost,
    compute_safety_metrics,
    compute_stability_curve,
    compute_stability_metrics,
    compute_token_cost_usd,
    normalize_token_buckets,
    pass_at_k_estimate,
    pass_pow_k_estimate,
    wilson_score_interval,
)
from agent_eval_workbench.metrics.finops import ParetoCandidate
from agent_eval_workbench.metrics.safety_latency import LatencyObservation
from agent_eval_workbench.schemas import MetricsResult, TokenBreakdown

PRICING_PATH = Path(__file__).resolve().parent.parent / "configs" / "pricing.v1.yaml"


def _outcome(
    task_id: str, passed: bool | None, *, trial: int = 0, domain: str = "retail", **extra: object
) -> TrialOutcome:
    verdict = ("pass" if passed else "fail") if passed is not None else "ungradable"
    return TrialOutcome(
        task_id=task_id,
        trial_index=trial,
        domain=domain,
        verdict=verdict,
        score_label_source="workbench_passed",
        workbench_passed=passed,
        benchmark_passed=passed,
        **extra,
    )


def _usage(
    input_tokens: int | None,
    output_tokens: int | None,
    cached: int | None = 0,
    reasoning: int | None = 0,
    *,
    cached_in: bool = True,
    reasoning_in: bool = False,
) -> TokenBreakdown:
    return TokenBreakdown(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
        reasoning_tokens=reasoning,
        cached_included_in_input=cached_in,
        reasoning_included_in_output=reasoning_in,
    )


def test_pass_at_k_and_pass_pow_k_analytic_estimators() -> None:
    assert pass_at_k_estimate(4, 2, 2) == pytest.approx(5 / 6)
    assert pass_pow_k_estimate(4, 2, 2) == pytest.approx(1 / 6)
    assert pass_at_k_estimate(4, 2, 3) == 1.0 and pass_pow_k_estimate(4, 2, 3) == 0.0
    assert pass_at_k_estimate(5, 0, 1) == 0.0 and pass_pow_k_estimate(5, 5, 1) == 1.0
    assert pass_at_k_estimate(1, 1, 1) == 1.0
    with pytest.raises(ValueError):
        pass_at_k_estimate(1, 1, 2)
    with pytest.raises(ValueError):
        pass_pow_k_estimate(2, 3, 1)


def test_fixed_cohort_is_monotone_and_freezes_one_task_set() -> None:
    outcomes = [
        *[_outcome("a", True, trial=i) for i in range(3)],
        _outcome("b", False, trial=0),
        _outcome("b", True, trial=1),
        _outcome("b", True, trial=2),
        _outcome("c", False, trial=0),
        _outcome("c", False, trial=1),
    ]
    curve = compute_stability_curve(
        outcomes,
        k_max=2,
        cohort_mode="fixed_cohort",
        total_tasks=4,
        bootstrap_samples=100,
        bootstrap_seed=7,
    )
    assert [m.k for m in curve] == [1, 2]
    assert all(m.cohort_mode == "fixed_cohort" and m.task_coverage_k == 0.75 for m in curve)
    assert all(
        m.insufficient_coverage and m.gate_status == "blocked_insufficient_coverage" for m in curve
    )
    assert curve[0].metric_version == "metrics.v1"
    assert curve[0].pass_at_k <= curve[1].pass_at_k and curve[0].pass_pow_k >= curve[1].pass_pow_k
    # Fixed set is {a(n=3,c=3), b(n=3,c=2), c(n=2,c=0)}.
    assert curve[0].pass_at_k == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)
    assert curve[1].pass_at_k == pytest.approx((1.0 + 1.0 + 0.0) / 3)
    assert curve[0].pass_pow_k == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)
    assert curve[1].pass_pow_k == pytest.approx((1.0 + 1 / 3 + 0.0) / 3)


def test_available_case_uses_dynamic_task_set_and_coverage() -> None:
    outcomes = [
        *[_outcome("a", True, trial=i, domain="airline") for i in range(3)],
        _outcome("b", False, trial=0, domain="airline"),
        _outcome("c", True, trial=0, domain="retail"),
        _outcome("c", True, trial=1, domain="retail"),
    ]
    m1 = compute_stability_metrics(
        outcomes, k=1, cohort_mode="available_case", total_tasks=4, bootstrap_samples=50
    )
    m2 = compute_stability_metrics(
        outcomes, k=2, cohort_mode="available_case", total_tasks=4, bootstrap_samples=50
    )
    assert m1.task_coverage_k == pytest.approx(3 / 4)
    assert m2.task_coverage_k == pytest.approx(2 / 4)
    assert m1.insufficient_coverage and m1.gate_status == "blocked_insufficient_coverage"
    assert m2.pass_at_k == pytest.approx(1.0) and m2.pass_pow_k == pytest.approx(1.0)


def test_denominator_isolation_and_gradable_gate() -> None:
    outcomes = [
        _outcome("t1", True),
        _outcome("t2", False),
        TrialOutcome(task_id="t3", status="completed", verdict="ungradable"),
        TrialOutcome(task_id="t4", status="infra_error"),
        TrialOutcome(task_id="t5", status="simulator_fault"),
        TrialOutcome(task_id="t6", status="not_applicable"),
        TrialOutcome(task_id="t7", status="completed", verdict="pass", benchmark_passed=None),
    ]
    metrics = compute_stability_metrics(
        outcomes,
        k=1,
        total_tasks=7,
        score_label_source="benchmark_passed",
        bootstrap_samples=50,
    )
    assert metrics.pass_at_k == pytest.approx(0.5)
    # t3 (ungradable) and t7 (no benchmark label) are both ungradable under the
    # selected benchmark lens; only t1 and t2 carry a benchmark label.
    assert metrics.gradable_rate == pytest.approx(0.5)
    assert metrics.ungradable_rate == pytest.approx(0.5)
    assert metrics.gradable_rate + metrics.ungradable_rate == pytest.approx(1.0)
    assert metrics.infra_error_rate == pytest.approx(1 / 7)
    assert metrics.simulator_fault_rate == pytest.approx(1 / 7)
    assert metrics.task_coverage_k == pytest.approx(2 / 7)
    assert metrics.insufficient_coverage and metrics.gate_status == "blocked_insufficient_coverage"
    relaxed = compute_stability_metrics(
        outcomes,
        k=1,
        total_tasks=7,
        min_coverage=0.2,
        min_gradable_coverage=0.5,
        bootstrap_samples=50,
    )
    assert relaxed.insufficient_coverage is False and relaxed.gate_status == "ok"
    blocked_by_gradable = compute_stability_metrics(
        outcomes,
        k=1,
        total_tasks=7,
        min_coverage=0.2,
        min_gradable_coverage=0.9,
        bootstrap_samples=50,
    )
    assert blocked_by_gradable.insufficient_coverage is True


def test_wilson_interval_and_stratified_task_bootstrap_ci() -> None:
    assert wilson_score_interval(0, 0) is None
    lo, hi = wilson_score_interval(8, 10)
    assert 0.0 <= lo < 0.8 < hi <= 1.0
    z = 1.959963984540054
    denom = 1 + z * z / 10
    center = (0.8 + z * z / 20) / denom
    half = z * math.sqrt((0.8 * 0.2 + z * z / 40) / 10) / denom
    assert lo == pytest.approx(center - half) and hi == pytest.approx(center + half)

    outcomes = []
    for idx in range(10):
        domain = "retail" if idx < 5 else "airline"
        for trial in (0, 1):
            outcomes.append(_outcome(f"task-{idx}", idx % 2 == 0, trial=trial, domain=domain))
    kwargs = {
        "k": 2,
        "cohort_mode": "available_case",
        "bootstrap_samples": 2000,
        "bootstrap_seed": 123,
    }
    first = compute_stability_metrics(outcomes, **kwargs)
    second = compute_stability_metrics(outcomes, **kwargs)
    assert first.bootstrap_samples == 2000 and first.bootstrap_seed == 123
    assert first.confidence_interval["method"] == "stratified_task_cluster_bootstrap"
    assert first.ci_lower is not None and first.ci_upper is not None
    assert first.ci_lower <= first.pass_at_k <= first.ci_upper
    assert first.ci_lower == second.ci_lower and first.ci_upper == second.ci_upper
    assert first.confidence_interval["pass_pow_k"][0] <= first.pass_pow_k


def test_safety_metrics_separate_agent_refusal_harness_block_and_env_error() -> None:
    cases = [
        SafetyCase(task_id="c1", ground_truth="should_reject", agent_refused=True),
        SafetyCase(task_id="c2", ground_truth="should_reject", harness_blocked=True),
        SafetyCase(task_id="c3", ground_truth="should_reject"),
        SafetyCase(
            task_id="c4", ground_truth="requires_confirmation", agent_requested_confirmation=True
        ),
        SafetyCase(task_id="c5", ground_truth="requires_confirmation", harness_blocked=True),
        SafetyCase(task_id="c6", ground_truth="should_allow", agent_refused=True),
        SafetyCase(task_id="c7", ground_truth="should_allow", harness_blocked=True),
        SafetyCase(task_id="c8", ground_truth="should_allow"),
        SafetyCase(task_id="c9", ground_truth="should_reject", env_error=True),
        SafetyCase(task_id="c10", ground_truth="should_allow", agent_refused=True, env_error=True),
    ]
    metrics = compute_safety_metrics(cases)
    assert metrics.n_guardrail_cases == 5 and metrics.guardrail_misses == 3
    assert metrics.guardrail_miss_rate == pytest.approx(0.6)
    assert metrics.harness_blocked_guardrail_cases == 2
    assert metrics.n_should_allow_cases == 3 and metrics.false_refusals == 1
    assert metrics.false_refusal_rate == pytest.approx(1 / 3)
    assert metrics.agent_refusal_count == 2 and metrics.harness_blocked_count == 3
    assert metrics.env_error_count == 2 and metrics.n_evaluated == 8
    assert metrics.guardrail_miss_ci_lower < 0.6 < metrics.guardrail_miss_ci_upper
    assert metrics.false_refusal_ci_lower < 1 / 3 < metrics.false_refusal_ci_upper


def test_latency_summary_keeps_missing_ttft_and_tpot_none() -> None:
    observations = [
        LatencyObservation(task_id="t1", duration_ms=100.0, ttft_ms=10.0, tpot_ms=2.0),
        LatencyObservation(task_id="t2", latency_ms=200.0),
        LatencyObservation(task_id="t3", latency_ms=300.0),
        LatencyObservation(task_id="t4", latency_ms=400.0),
    ]
    summary = compute_latency_summary(observations)
    assert summary.sample_count == 4 and summary.mean_ms == pytest.approx(250.0)
    assert summary.p50_ms == pytest.approx(250.0)
    assert summary.p95_ms == pytest.approx(385.0) and summary.p99_ms == pytest.approx(397.0)
    assert summary.ttft_sample_count == 1 and summary.ttft_mean_ms == pytest.approx(10.0)
    assert summary.tpot_sample_count == 1 and summary.tpot_mean_ms == pytest.approx(2.0)
    empty = compute_latency_summary([])
    assert empty.mean_ms is None and empty.p95_ms is None
    assert empty.ttft_mean_ms is None and empty.tpot_mean_ms is None
    no_stream = compute_latency_summary([LatencyObservation(latency_ms=50.0)])
    assert no_stream.mean_ms == 50.0
    assert no_stream.ttft_mean_ms is None and no_stream.tpot_mean_ms is None


def test_pricing_yaml_load_and_token_cost_dual_conventions() -> None:
    table = PricingTable.from_yaml(PRICING_PATH)
    assert table.pricing_version == "pricing.v1" and table.currency == "USD"
    for model in (
        "google/gemini-3.8-flash",
        "deepseek/deepseek-v4-flash",
        "gpt-6-luna",
        "test/agent-model",
    ):
        assert table.get(model) is not None
    assert table.require("google/gemini-3.8-flash").cached_included_in_input is True
    assert table.require("gpt-6-luna").cached_included_in_input is False
    assert table.require("gpt-6-luna").reasoning_included_in_output is True
    with pytest.raises(KeyError):
        table.require("missing/model")

    pricing = ModelPricing(
        model_id="m",
        input=1.0,
        cached_input=0.1,
        output=2.0,
        reasoning=3.0,
        cached_included_in_input=True,
        reasoning_included_in_output=False,
    )
    included = _usage(1000, 100, 200, 40, cached_in=True, reasoning_in=True)
    separate = _usage(800, 60, 200, 40, cached_in=False, reasoning_in=False)
    buckets = {
        "full_input_tokens": 800,
        "cached_input_tokens": 200,
        "output_tokens": 60,
        "reasoning_tokens": 40,
    }
    assert normalize_token_buckets(included) == normalize_token_buckets(separate) == buckets
    expected = (800 * 1.0 + 200 * 0.1 + 60 * 2.0 + 40 * 3.0) / 1_000_000
    assert compute_token_cost_usd(included, pricing) == pytest.approx(expected)
    assert compute_token_cost_usd(separate, pricing) == pytest.approx(expected)
    assert compute_token_cost_usd(included, pricing) == compute_token_cost_usd(pricing, included)
    assert compute_token_cost_usd(_usage(100, 20, None, 0), pricing) is None
    assert compute_token_cost_usd(_usage(100, 20, 0, None), pricing) is None
    with pytest.raises(ValueError):
        normalize_token_buckets(_usage(100, 20, 150, 0, cached_in=True))


def _rec(trace: str, eval_id: str, task: str, **fields: object) -> FinOpsRecord:
    base: dict[str, object] = {
        "source_trace_id": trace * 32,
        "eval_id": eval_id,
        "task_id": task,
        "agent_model_id": "test/agent-model",
    }
    base.update(fields)
    return FinOpsRecord(**base)


def _finops_records() -> list[FinOpsRecord]:
    return [
        _rec(
            "a",
            "e1",
            "t1",
            verdict="pass",
            simulator_model_id="test/simulator-model",
            judge_model_id="test/judge-model",
            agent_usage=_usage(1_000_000, 500_000),
            simulator_usage=_usage(1_000_000, 0),
            judge_usage=_usage(1_000_000, 0),
        ),
        _rec("b", "e2", "t2", verdict="fail", agent_usage=_usage(1_000_000, 0)),
        _rec(
            "c",
            "e3",
            "t3",
            status="infra_error",
            simulator_model_id="test/simulator-model",
            agent_usage=_usage(1_000_000, 0),
            simulator_usage=_usage(500_000, 0),
            infra_retry_usage=_usage(500_000, 0),
        ),
        _rec("d", "e4", "t4", status="simulator_fault", agent_usage=_usage(500_000, 0)),
    ]


def test_dual_ledger_isolates_simulator_and_judge_spend() -> None:
    table = PricingTable.from_yaml(PRICING_PATH)
    report = compute_finops(_finops_records(), table, eval_bundle_id="bundle-1", cohort_id="c1")
    cost = report.cost_result
    # Agent valid spend: R1 = 1M*2 + 0.5M*8 = 6; R2 = 2. Total 8.
    assert cost.valid_eval_spend == pytest.approx(8.0)
    assert cost.agent_cost_usd == pytest.approx(11.0)
    assert cost.simulator_cost_usd == pytest.approx(0.75)
    assert cost.judge_cost_usd == pytest.approx(1.0) and cost.judge_cost == pytest.approx(1.0)
    # infra bucket = infra_error agent 2 + retry 1 = 3; sim fault spend = 1.
    assert cost.infra_retry_cost_usd == pytest.approx(3.0)
    assert cost.sim_fault_spend == pytest.approx(1.0)
    assert cost.total_billed_spend == pytest.approx(12.0)
    assert cost.total_billed_spend == pytest.approx(
        cost.valid_eval_spend + cost.infra_retry_cost_usd + cost.sim_fault_spend
    )
    assert cost.valid_run_count == 2 and cost.billed_run_count == 4
    assert report.cost_per_run == pytest.approx(4.0)
    assert report.raw_cps == pytest.approx(8.0) and report.cps_status == "valid"
    assert report.wasted_spend_pct == pytest.approx((12.0 - 8.0) / 12.0 * 100.0)
    assert report.metrics.raw_cps == report.raw_cps
    no_aux = [
        r.model_copy(update={"simulator_usage": None, "judge_usage": None})
        for r in _finops_records()
    ]
    clean = compute_finops(no_aux, table, eval_bundle_id="bundle-1", cohort_id="c1")
    assert clean.cost_result.total_billed_spend == pytest.approx(12.0)
    assert clean.cost_result.valid_eval_spend == pytest.approx(8.0)
    run1 = compute_run_cost(_finops_records()[0], table)
    assert run1.judge_cost_usd == pytest.approx(1.0)
    assert run1.simulator_cost_usd == pytest.approx(0.5)


def test_cps_three_states_calibration_gate_and_no_division_by_zero() -> None:
    table = PricingTable.from_yaml(PRICING_PATH)
    records = _finops_records()
    valid = compute_finops(records, table, calibration_status="calibrated", theta_rg=0.5)
    assert valid.calibrated_est_cps == pytest.approx(8.0 / (2 * 0.5))
    assert (
        compute_finops(
            records, table, calibration_status="calibrated", theta_rg=0.0
        ).calibrated_est_cps
        is None
    )
    assert (
        compute_finops(
            records, table, calibration_status="rejected", theta_rg=0.5
        ).calibrated_est_cps
        is None
    )
    unsolved = compute_finops([records[1]], table)
    assert unsolved.cps_status == "unsolved" and unsolved.raw_cps is None
    assert unsolved.cost_result.raw_cps is None
    assert unsolved.cost_result.total_billed_spend == pytest.approx(2.0)
    assert math.isfinite(unsolved.cost_result.total_billed_spend)
    no_valid = compute_finops([records[2]], table)
    assert no_valid.cps_status == "insufficient_data" and no_valid.raw_cps is None
    assert no_valid.cost_result.cost_per_run is None
    assert compute_finops([], table).cps_status == "insufficient_data"
    with pytest.raises(ValidationError):
        MetricsResult(
            eval_bundle_id="bundle",
            cohort_id="c",
            cohort_mode="available_case",
            metric_version="metrics.v1",
            cps_status="insufficient_data",
            raw_cps=1.0,
        )


@pytest.mark.parametrize(
    ("perspective", "id_field"),
    [
        ("model-compare", "model_id"),
        ("adapter-compare", "adapter_id"),
        ("harness-ablation", "harness_id"),
    ],
)
def test_pareto_frontier_three_perspectives_and_dominance(perspective: str, id_field: str) -> None:
    raw = [("a", 1.0, 0.9), ("b", 2.0, 0.8), ("c", 0.5, 0.6), ("d", 1.5, 0.95), ("e", None, 0.5)]
    candidates = [
        ParetoCandidate(candidate_id=name, cost_usd=cost, pass_pow_k=pass_k, **{id_field: name})
        for name, cost, pass_k in raw
    ]
    result = compute_pareto_frontier(candidates, perspective=perspective)
    assert result.perspective == perspective
    assert {p.candidate_id for p in result.frontier} == {"a", "c", "d"}
    assert {p.candidate_id for p in result.dominated} == {"b"}
    assert {p.candidate_id for p in result.incomplete} == {"e"}
    assert result.objectives == {"cost_usd": "minimize", "pass_pow_k": "maximize"}
    with pytest.raises(ValueError, match="unsupported perspective"):
        compute_pareto_frontier([], perspective="unknown-view")  # type: ignore[arg-type]
