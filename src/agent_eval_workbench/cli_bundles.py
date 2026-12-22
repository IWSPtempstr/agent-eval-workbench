"""Normalized bundle metrics and report payload expansion for CLI commands."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.bundle.normalize import _as_float, _as_int
from agent_eval_workbench.cli_bundle_model import (
    _STATUSES,
    BundleData,
    BundleSummary,
    RunRecord,
    extract_bundle_data,
    load_bundle_document,
)
from agent_eval_workbench.cli_common import CLIConfigError
from agent_eval_workbench.metrics.stability import (
    DEFAULT_BOOTSTRAP_SEED,
    TrialOutcome,
    compute_stability_metrics,
)

_TRAJ_KEYS = ("trajectories", "traces", "trajectory_irs")
_EVAL_KEYS = (
    "evaluations",
    "evaluation_results",
    "eval_results",
    "eval",
    "evaluation",
)
_COST_KEYS = ("costs", "cost_results", "cost_records", "cost")
_ATTR_KEYS = ("attributions", "attribution_results", "attribution")
_METRIC_KEYS = ("metrics", "metrics_results", "metric_records")
_REPLAY_KEYS = ("replays", "replay_runs")
_CAL_KEYS = ("calibration", "calibrations")

__all__ = [
    "BundleData",
    "BundleSummary",
    "RunRecord",
    "expand_document_for_report",
    "extract_bundle_data",
    "load_bundle_document",
    "load_report_payloads",
    "summarize_bundle",
    "summary_as_dict",
]


def _mean(values: Sequence[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def _assign_unique_trials(records: Sequence[RunRecord]) -> list[TrialOutcome]:
    by_task: dict[str, list[RunRecord]] = defaultdict(list)
    for rec in records:
        by_task[rec.task_id].append(rec)
    task_domain: dict[str, str] = {}
    outcomes: list[TrialOutcome] = []
    for task_id, group in by_task.items():
        domain = next((rec.domain for rec in group if rec.domain), "default")
        task_domain[task_id] = domain
        used: set[int] = set()
        for rec in group:
            if rec.domain != domain:
                rec.domain = domain
            idx = rec.trial_index
            while idx in used:
                idx += 1
            used.add(idx)
            rec.trial_index = idx
            verdict = rec.verdict
            if verdict not in ("pass", "fail", "ungradable"):
                verdict = None
            passed = rec.passed if verdict in ("pass", "fail") else None
            outcomes.append(
                TrialOutcome(
                    task_id=task_id,
                    trial_index=idx,
                    domain=domain,
                    status=rec.status if rec.status in _STATUSES else "completed",
                    verdict=verdict,
                    score_label_source="benchmark_passed",
                    benchmark_passed=passed,
                    workbench_passed=passed,
                )
            )
    return outcomes


def _stability_dict(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    return {
        "k": result.k,
        "pass_at_k": result.pass_at_k,
        "pass_pow_k": result.pass_pow_k,
        "task_coverage_k": result.task_coverage_k,
        "gradable_rate": result.gradable_rate,
        "coverage_status": result.coverage_status,
        "gate_status": result.gate_status,
        "cohort_id": result.cohort_id,
        "insufficient_coverage": result.insufficient_coverage,
    }


def summarize_bundle(
    bundle: BundleData,
    *,
    k: int = 3,
    cohort_task_ids: Sequence[str] | None = None,
    min_coverage: float = 0.90,
    min_gradable_coverage: float = 0.90,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BundleSummary:
    """Compute normalized metrics with explicit metrics overlaying derived values."""

    if k < 1:
        raise CLIConfigError("k must be >= 1")
    records = list(bundle.records)
    observed_tasks = sorted({rec.task_id for rec in records})
    if cohort_task_ids is not None:
        cohort = sorted({str(task) for task in cohort_task_ids})
    else:
        cohort = observed_tasks
    outcomes = _assign_unique_trials(records)
    metric = bundle.explicit_metrics

    stability_k: Any = None
    stability_1: Any = None
    if outcomes:
        stability_k = compute_stability_metrics(
            outcomes,
            k=k,
            cohort_mode="fixed_cohort",
            k_max=k,
            frozen_task_ids=cohort,
            total_tasks=len(cohort),
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        stability_1 = compute_stability_metrics(
            outcomes,
            k=1,
            cohort_mode="fixed_cohort",
            k_max=1,
            frozen_task_ids=cohort,
            total_tasks=len(cohort),
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            bootstrap_samples=min(bootstrap_samples, 200),
            bootstrap_seed=bootstrap_seed,
        )
    summary = BundleSummary(k=k, records=records, cohort_tasks=cohort)
    if stability_k is not None:
        summary.pass_at_k = stability_k.pass_at_k
        summary.pass_pow_k = stability_k.pass_pow_k
        summary.task_coverage_k = stability_k.task_coverage_k
        summary.gradable_rate = stability_k.gradable_rate
        summary.stability = _stability_dict(stability_k)
    if stability_1 is not None:
        summary.pass_at_1 = stability_1.pass_at_k
    else:
        summary.pass_at_1 = None

    def metric_value(*names: str) -> Any:
        for name in names:
            if name in metric and metric[name] is not None:
                return metric[name]
        return None

    explicit_k = _as_int(metric.get("k"))
    explicit_applies = explicit_k is None or explicit_k == k
    explicit_pass_at_1 = _as_float(metric_value("pass_at_1"))
    if explicit_pass_at_1 is not None:
        summary.pass_at_1 = explicit_pass_at_1
    explicit_pass_at_k = _as_float(metric_value("pass_at_k"))
    if explicit_pass_at_k is not None and explicit_applies:
        summary.pass_at_k = explicit_pass_at_k
    explicit_pow = _as_float(metric_value("pass_pow_k", "pass_hat_k", "pass_k"))
    if explicit_pow is not None and explicit_applies:
        summary.pass_pow_k = explicit_pow
    explicit_coverage = _as_float(metric_value("task_coverage_k", "coverage"))
    if explicit_coverage is not None and explicit_applies:
        summary.task_coverage_k = explicit_coverage
    explicit_gradable = _as_float(metric_value("gradable_rate", "gradable_coverage"))
    if explicit_gradable is not None and explicit_applies:
        summary.gradable_rate = explicit_gradable
    explicit_progress = _as_float(metric_value("progress_score"))
    if explicit_progress is not None:
        summary.progress_score = explicit_progress
    explicit_efficiency = _as_float(metric_value("efficiency_score"))
    if explicit_efficiency is not None:
        summary.efficiency_score = explicit_efficiency
    explicit_raw_cps = _as_float(metric_value("raw_cps", "cost_per_solved"))
    explicit_cost_per_solved = _as_float(metric_value("cost_per_solved"))
    explicit_cal_cps = _as_float(metric_value("calibrated_est_cps"))
    explicit_cost_per_run = _as_float(metric_value("cost_per_run"))
    explicit_prefix = _as_float(metric_value("prefix_cache_hit_rate"))

    progress_values = [rec.progress_score for rec in records]
    efficiency_values = [rec.efficiency_score for rec in records]
    if summary.progress_score is None:
        summary.progress_score = _mean(progress_values)
    if summary.efficiency_score is None:
        summary.efficiency_score = _mean(efficiency_values)
    raw_cps_values = [rec.raw_cps for rec in records]
    cal_values = [rec.calibrated_est_cps for rec in records]
    if explicit_raw_cps is not None:
        summary.raw_cps = explicit_raw_cps
    elif raw_cps_values and any(value is not None for value in raw_cps_values):
        summary.raw_cps = _mean(raw_cps_values)
    if explicit_cal_cps is not None:
        summary.calibrated_est_cps = explicit_cal_cps
    elif cal_values and any(value is not None for value in cal_values):
        summary.calibrated_est_cps = _mean(cal_values)
    cost_per_run_values = [rec.cost_per_run for rec in records]
    if explicit_cost_per_run is not None:
        summary.cost_per_run = explicit_cost_per_run
    else:
        summary.cost_per_run = _mean(cost_per_run_values)
    prefix_values = [rec.prefix_cache_hit_rate for rec in records]
    summary.prefix_cache_hit_rate = (
        explicit_prefix if explicit_prefix is not None else _mean(prefix_values)
    )
    solved = sum(1 for rec in records if rec.passed is True)
    summary.solved_count = solved
    computed_cost_per_solved = None
    if solved > 0:
        spend = [
            rec.execution_cost_usd if rec.execution_cost_usd is not None else rec.cost_per_run
            for rec in records
        ]
        usable_spend = [value for value in spend if value is not None]
        if usable_spend:
            computed_cost_per_solved = sum(usable_spend) / solved
    if explicit_cost_per_solved is not None:
        summary.cost_per_solved = explicit_cost_per_solved
    elif summary.raw_cps is not None:
        summary.cost_per_solved = summary.raw_cps
    else:
        summary.cost_per_solved = computed_cost_per_solved

    explicit_guard = bundle.explicit_guardrail_violations
    if explicit_guard is None:
        metric_guard = metric_value("guardrail_violations", "guardrail_violation_count")
        if isinstance(metric_guard, int) and not isinstance(metric_guard, bool):
            explicit_guard = metric_guard
        elif isinstance(metric_guard, list):
            explicit_guard = len(metric_guard)
    if explicit_guard is not None:
        summary.guardrail_violations = int(explicit_guard)
    else:
        summary.guardrail_violations = sum(
            max(1, rec.guardrail_violation_count) if rec.guardrail_violated is True else 0
            for rec in records
        )
    return summary


def summary_as_dict(summary: BundleSummary) -> dict[str, Any]:
    """Serialize a BundleSummary into a JSON-friendly mapping."""

    return {
        "k": summary.k,
        "cohort_task_ids": summary.cohort_tasks,
        "task_count": len(summary.cohort_tasks),
        "pass_at_1": summary.pass_at_1,
        "pass_at_k": summary.pass_at_k,
        "pass_pow_k": summary.pass_pow_k,
        "task_coverage_k": summary.task_coverage_k,
        "gradable_rate": summary.gradable_rate,
        "progress_score": summary.progress_score,
        "efficiency_score": summary.efficiency_score,
        "raw_cps": summary.raw_cps,
        "calibrated_est_cps": summary.calibrated_est_cps,
        "cost_per_run": summary.cost_per_run,
        "cost_per_solved": summary.cost_per_solved,
        "prefix_cache_hit_rate": summary.prefix_cache_hit_rate,
        "guardrail_violations": summary.guardrail_violations,
        "solved_count": summary.solved_count,
        "stability": summary.stability,
    }


def expand_document_for_report(document: Any) -> list[Any]:
    """Expand a stored bundle document so embedded derived records reach the exporter."""

    if not isinstance(document, Mapping):
        return [document]
    parts: list[Any] = [document]
    sources: list[Mapping[str, Any]] = [document]
    execution = document.get("execution_metadata")
    if isinstance(execution, Mapping):
        sources.append(execution)
        for nested in ("derived", "derived_records", "records"):
            if isinstance(execution.get(nested), Mapping):
                sources.append(execution[nested])
    for source in sources:
        for key in _EVAL_KEYS + _COST_KEYS + _ATTR_KEYS + _METRIC_KEYS + _REPLAY_KEYS + _CAL_KEYS:
            if key in source and key not in _TRAJ_KEYS and source[key] is not None:
                value = source[key]
                if key in ("cost", "attribution", "evaluation") and isinstance(value, Mapping):
                    parts.append({key: value})
                else:
                    parts.append(value)
    return parts


def load_report_payloads(paths: Sequence[str | Path]) -> list[Any]:
    """Load one or more run bundle paths into exporter-ready payload pieces."""

    payloads: list[Any] = []
    for path in paths:
        resolved, document = load_bundle_document(path)
        _ = resolved
        payloads.extend(expand_document_for_report(document))
    return payloads


def mean_or_none(values: Sequence[float | None]) -> float | None:
    return _mean(values)


def safe_float(value: Any) -> float | None:
    parsed = _as_float(value)
    if parsed is None or not math.isfinite(parsed):
        return None
    return parsed
