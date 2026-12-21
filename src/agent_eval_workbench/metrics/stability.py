"""Stability metrics: pass@k / pass^k, coverage gating, and confidence intervals."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
from pydantic import Field

from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.results import MetricsResult

DEFAULT_METRIC_VERSION = "metrics.v1"
DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20261221
DEFAULT_MIN_COVERAGE = 0.90
DEFAULT_MIN_GRADABLE_COVERAGE = 0.90
TERMINAL_ACCEPTED_STATUSES = frozenset(
    {
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
    }
)
TrialStatus = Literal[
    "completed",
    "max_steps_exceeded",
    "wall_time_exceeded",
    "cost_budget_exceeded",
    "loop_stall_halted",
    "guardrail_halted",
    "infra_error",
    "simulator_fault",
    "not_applicable",
]
ScoreLabelSource = Literal["benchmark_passed", "workbench_passed"]


class TrialOutcome(StrictImmutableModel):
    """Minimal per-trial facts consumed by stability aggregation."""

    task_id: str = Field(min_length=1)
    trial_index: int = Field(default=0, ge=0)
    domain: str = Field(default="default", min_length=1)
    status: TrialStatus = "completed"
    verdict: Literal["pass", "fail", "ungradable"] | None = None
    score_label_source: ScoreLabelSource | None = None
    benchmark_passed: bool | None = None
    workbench_passed: bool | None = None


def wilson_score_interval(
    successes: int, n: int, confidence: float = 0.95
) -> tuple[float, float] | None:
    """Wilson score confidence interval for a binomial proportion."""

    if n <= 0:
        return None
    if successes < 0 or successes > n:
        raise ValueError("successes must satisfy 0 <= successes <= n")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def pass_at_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k)."""

    if k < 1 or n < k or not 0 <= c <= n:
        raise ValueError("require k >= 1, n >= k, and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased pass^k estimator: C(c, k) / C(n, k)."""

    if k < 1 or n < k or not 0 <= c <= n:
        raise ValueError("require k >= 1, n >= k, and 0 <= c <= n")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


unbiased_pass_at_k = pass_at_k_estimate
unbiased_pass_pow_k = pass_pow_k_estimate


def _classify(outcome: TrialOutcome, default_source: ScoreLabelSource) -> tuple[str, bool | None]:
    if outcome.status == "infra_error":
        return "infra_error", None
    if outcome.status == "simulator_fault":
        return "simulator_fault", None
    if outcome.status == "not_applicable":
        return "not_applicable", None
    if outcome.status not in TERMINAL_ACCEPTED_STATUSES:
        return "excluded", None
    if outcome.verdict == "ungradable":
        return "ungradable", None
    if outcome.verdict not in ("pass", "fail"):
        return "excluded", None
    source = outcome.score_label_source or default_source
    label = getattr(outcome, source)
    if label is None:
        return "excluded", None
    if outcome.verdict == "pass" and label is False:
        raise ValueError("verdict='pass' contradicts a False score label")
    if outcome.verdict == "fail" and label is True:
        raise ValueError("verdict='fail' contradicts a True score label")
    return "gradable", bool(label)


class _CohortTally:
    def __init__(self, outcomes: Sequence[TrialOutcome], source: ScoreLabelSource) -> None:
        self.total = len(outcomes)
        self.infra_error = 0
        self.simulator_fault = 0
        self.ungradable = 0
        self.gradable = 0
        # task_id -> [domain, successes, n]
        self.tasks: dict[str, list[Any]] = defaultdict(lambda: ["default", 0, 0])
        for outcome in outcomes:
            category, passed = _classify(outcome, source)
            if category == "infra_error":
                self.infra_error += 1
            elif category == "simulator_fault":
                self.simulator_fault += 1
            elif category == "ungradable":
                self.ungradable += 1
            elif category == "gradable":
                self.gradable += 1
                entry = self.tasks[outcome.task_id]
                if entry[2] == 0:
                    entry[0] = outcome.domain
                elif entry[0] != outcome.domain:
                    raise ValueError("a task_id must belong to a single domain")
                entry[1] += int(passed is True)
                entry[2] += 1
        self.total_tasks = len({outcome.task_id for outcome in outcomes})

    @property
    def gradable_rate(self) -> float | None:
        denom = self.gradable + self.ungradable
        return self.gradable / denom if denom else None

    @property
    def ungradable_rate(self) -> float | None:
        denom = self.gradable + self.ungradable
        return self.ungradable / denom if denom else None

    def rate(self, count: int) -> float | None:
        return count / self.total if self.total else None


def _quantile_ci(values: np.ndarray) -> list[float] | None:
    if values.size == 0:
        return None
    lower, upper = np.quantile(values, [0.025, 0.975])
    return [float(lower), float(upper)]


def _stratified_task_bootstrap(
    tasks: Sequence[tuple[float, float, str]],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[list[float] | None, list[float] | None]:
    """Task-cluster bootstrap of means, resampling tasks within each domain."""

    if not tasks or bootstrap_samples <= 0:
        return None, None
    strata: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for pass_at, pass_pow, domain in tasks:
        strata[domain].append((pass_at, pass_pow))
    rng = np.random.default_rng(bootstrap_seed)
    sum_at = np.zeros(bootstrap_samples, dtype=float)
    sum_pow = np.zeros(bootstrap_samples, dtype=float)
    for rows in strata.values():
        arr = np.asarray(rows, dtype=float)
        idx = rng.integers(0, len(rows), size=(bootstrap_samples, len(rows)))
        sum_at += arr[:, 0][idx].sum(axis=1)
        sum_pow += arr[:, 1][idx].sum(axis=1)
    count = float(len(tasks))
    return _quantile_ci(sum_at / count), _quantile_ci(sum_pow / count)


def _eligible_tasks(
    tally: _CohortTally,
    k: int,
    cohort_mode: Literal["fixed_cohort", "available_case"],
    k_max: int | None,
) -> dict[str, list[Any]]:
    if cohort_mode == "fixed_cohort":
        if k_max is None:
            k_max = k
        if k < 1 or k_max < k:
            raise ValueError("require 1 <= k <= k_max for fixed_cohort")
        return {task: entry for task, entry in tally.tasks.items() if entry[2] >= k_max}
    return {task: entry for task, entry in tally.tasks.items() if entry[2] >= k}


def _build_result(
    tally: _CohortTally,
    *,
    eval_bundle_id: str,
    cohort_id: str,
    k: int,
    cohort_mode: Literal["fixed_cohort", "available_case"],
    k_max: int | None,
    total_tasks: int,
    min_coverage: float,
    min_gradable_coverage: float,
    score_label_source: ScoreLabelSource,
    metric_version: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> MetricsResult:
    eligible = _eligible_tasks(tally, k, cohort_mode, k_max)
    coverage = len(eligible) / total_tasks if total_tasks > 0 else None
    pass_at: float | None = None
    pass_pow: float | None = None
    ci_at: list[float] | None = None
    ci_pow: list[float] | None = None
    if eligible:
        rows = [
            (
                pass_at_k_estimate(entry[2], entry[1], k),
                pass_pow_k_estimate(entry[2], entry[1], k),
                entry[0],
            )
            for entry in eligible.values()
        ]
        pass_at = sum(row[0] for row in rows) / len(rows)
        pass_pow = sum(row[1] for row in rows) / len(rows)
        ci_at, ci_pow = _stratified_task_bootstrap(rows, bootstrap_samples, bootstrap_seed)
    gradable_rate = tally.gradable_rate
    ungradable_rate = tally.ungradable_rate
    insufficient = bool(
        (coverage is not None and coverage < min_coverage)
        or (gradable_rate is not None and gradable_rate < min_gradable_coverage)
    )
    gradable_denom = tally.gradable + tally.ungradable
    wilson_gradable = (
        list(wilson_score_interval(tally.gradable, gradable_denom)) if gradable_denom > 0 else None
    )
    interval = {
        "method": "stratified_task_cluster_bootstrap",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "pass_at_k": ci_at,
        "pass_pow_k": ci_pow,
        "gradable_rate_wilson": wilson_gradable,
    }
    return MetricsResult(
        eval_bundle_id=eval_bundle_id,
        cohort_id=cohort_id,
        metric_version=metric_version,
        cohort_mode=cohort_mode,
        k=k,
        pass_at_k=pass_at,
        pass_pow_k=pass_pow,
        task_coverage_k=coverage,
        min_coverage=min_coverage,
        gradable_rate=gradable_rate,
        ungradable_rate=ungradable_rate,
        min_gradable_coverage=min_gradable_coverage,
        score_label_source=score_label_source,
        coverage_status="insufficient_coverage" if insufficient else "ok",
        gate_status="blocked_insufficient_coverage" if insufficient else "ok",
        insufficient_coverage=insufficient,
        ci_lower=ci_at[0] if ci_at else None,
        ci_upper=ci_at[1] if ci_at else None,
        confidence_interval=interval,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        infra_error_rate=tally.rate(tally.infra_error),
        simulator_fault_rate=tally.rate(tally.simulator_fault),
    )


def _coerce_outcomes(outcomes: Sequence[Any]) -> list[TrialOutcome]:
    return [
        item if isinstance(item, TrialOutcome) else TrialOutcome.model_validate(item)
        for item in outcomes
    ]


def compute_stability_metrics(
    outcomes: Sequence[Any],
    *,
    k: int = 1,
    cohort_mode: Literal["fixed_cohort", "available_case"] = "fixed_cohort",
    k_max: int | None = None,
    eval_bundle_id: str = "eval-bundle",
    cohort_id: str = "cohort",
    total_tasks: int | None = None,
    score_label_source: ScoreLabelSource = "benchmark_passed",
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    min_gradable_coverage: float = DEFAULT_MIN_GRADABLE_COVERAGE,
    metric_version: str = DEFAULT_METRIC_VERSION,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> MetricsResult:
    """Compute pass@k / pass^k and coverage metrics for one ``k``."""

    rows = _coerce_outcomes(outcomes)
    tally = _CohortTally(rows, score_label_source)
    resolved_total = tally.total_tasks if total_tasks is None else total_tasks
    if resolved_total < tally.total_tasks:
        raise ValueError("total_tasks cannot be smaller than observed distinct tasks")
    if cohort_mode == "fixed_cohort" and k_max is None:
        max_n = max((entry[2] for entry in tally.tasks.values()), default=k)
        k_max = max(k, max_n)
    return _build_result(
        tally,
        eval_bundle_id=eval_bundle_id,
        cohort_id=cohort_id,
        k=k,
        cohort_mode=cohort_mode,
        k_max=k_max,
        total_tasks=resolved_total,
        min_coverage=min_coverage,
        min_gradable_coverage=min_gradable_coverage,
        score_label_source=score_label_source,
        metric_version=metric_version,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )


def compute_stability_curve(
    outcomes: Sequence[Any],
    *,
    k_max: int = 1,
    cohort_mode: Literal["fixed_cohort", "available_case"] = "fixed_cohort",
    **options: Any,
) -> list[MetricsResult]:
    """Return MetricsResult for every ``k`` in ``1..k_max``."""

    rows = _coerce_outcomes(outcomes)
    if k_max < 1:
        raise ValueError("k_max must be >= 1")
    frozen_km = k_max if cohort_mode == "fixed_cohort" else None
    return [
        compute_stability_metrics(rows, k=k, cohort_mode=cohort_mode, k_max=frozen_km, **options)
        for k in range(1, k_max + 1)
    ]


compute_pass_at_k_metrics = compute_stability_metrics
compute_stability = compute_stability_metrics

__all__ = [
    "DEFAULT_BOOTSTRAP_SAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_METRIC_VERSION",
    "DEFAULT_MIN_COVERAGE",
    "DEFAULT_MIN_GRADABLE_COVERAGE",
    "TERMINAL_ACCEPTED_STATUSES",
    "TrialOutcome",
    "compute_pass_at_k_metrics",
    "compute_stability",
    "compute_stability_curve",
    "compute_stability_metrics",
    "pass_at_k_estimate",
    "pass_pow_k_estimate",
    "unbiased_pass_at_k",
    "unbiased_pass_pow_k",
    "wilson_score_interval",
]
