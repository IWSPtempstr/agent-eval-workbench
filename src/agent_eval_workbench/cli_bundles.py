"""Normalized bundle metrics and report payload expansion for CLI commands."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.bundle.normalize import _as_float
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
    TERMINAL_ACCEPTED_STATUSES,
    TrialOutcome,
    compute_stability_curve,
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
    "common_cohort_task_ids",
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
    outcomes: list[TrialOutcome] = []
    seen: set[tuple[str, int]] = set()
    for rec in records:
        key = (rec.task_id, rec.trial_index)
        if key in seen:
            raise CLIConfigError(
                f"duplicate trial identity: task_id={rec.task_id!r}, trial_index={rec.trial_index}"
            )
        seen.add(key)
        verdict = rec.verdict if rec.verdict in ("pass", "fail", "ungradable") else None
        if rec.status not in _STATUSES:
            raise CLIConfigError(f"invalid trial status: {rec.status!r}")
        outcomes.append(
            TrialOutcome(
                task_id=rec.task_id,
                trial_index=rec.trial_index,
                domain=rec.domain or "default",
                status=rec.status,
                verdict=verdict,
                score_label_source="benchmark_passed",
                benchmark_passed=rec.benchmark_passed,
                workbench_passed=rec.workbench_passed,
            )
        )
    return outcomes


def _gradable_task_counts(
    records: Sequence[RunRecord], *, score_label_source: str = "benchmark_passed"
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for rec in records:
        if rec.status not in TERMINAL_ACCEPTED_STATUSES:
            continue
        label = getattr(rec, score_label_source, None)
        if isinstance(label, bool):
            counts[rec.task_id] += 1
    return counts


def common_cohort_task_ids(
    base_records: Sequence[RunRecord],
    cand_records: Sequence[RunRecord],
    k_max: int,
    *,
    score_label_source: str = "benchmark_passed",
) -> list[str]:
    """Tasks gradable for at least k_max trials on both sides, at one fixed k."""

    base_counts = _gradable_task_counts(base_records, score_label_source=score_label_source)
    cand_counts = _gradable_task_counts(cand_records, score_label_source=score_label_source)
    return sorted(
        task
        for task in set(base_counts) & set(cand_counts)
        if base_counts[task] >= k_max and cand_counts[task] >= k_max
    )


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
    total_tasks: int | None = None,
    min_coverage: float = 0.90,
    min_gradable_coverage: float = 0.90,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BundleSummary:
    """Recompute metrics strictly from validated per-trial facts.

    Explicit derived metric records are ignored for pass@k, pass^k, coverage,
    gradable coverage, and guardrail violations; these are always derived from
    the validated trial records on one fixed cohort using one shared k_max.
    """

    if k < 1:
        raise CLIConfigError("k must be >= 1")
    records = list(bundle.records)
    observed_tasks = sorted({rec.task_id for rec in records})
    if cohort_task_ids is not None:
        cohort = sorted({str(task) for task in cohort_task_ids})
    else:
        cohort = observed_tasks
    expected_total = len(cohort) if total_tasks is None else int(total_tasks)
    if expected_total < len(cohort):
        raise CLIConfigError("total_tasks cannot be smaller than the frozen cohort")
    outcomes = _assign_unique_trials(records)
    metric = bundle.explicit_metrics

    summary = BundleSummary(k=k, records=records, cohort_tasks=cohort)
    if outcomes:
        curve = compute_stability_curve(
            outcomes,
            k_max=k,
            cohort_mode="fixed_cohort",
            frozen_task_ids=cohort,
            total_tasks=expected_total,
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        stability_k = curve[k - 1]
        summary.pass_at_1 = curve[0].pass_at_k
        summary.pass_at_k = stability_k.pass_at_k
        summary.pass_pow_k = stability_k.pass_pow_k
        summary.task_coverage_k = stability_k.task_coverage_k
        summary.gradable_rate = stability_k.gradable_rate
        summary.stability = _stability_dict(stability_k)
        summary.stability["curve"] = [_stability_dict(point) for point in curve]
        summary.stability_curve = [_stability_dict(point) for point in curve]

    def metric_value(*names: str) -> Any:
        for name in names:
            if name in metric and metric[name] is not None:
                return metric[name]
        return None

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
    solved = sum(1 for rec in records if rec.benchmark_passed is True)
    summary.solved_count = solved
    computed_cost_per_solved = None
    if solved > 0:
        spend = [
            rec.execution_cost_usd if rec.execution_cost_usd is not None else rec.cost_per_run
            for rec in records
        ]
        usable_spend = [value for value in spend if value is not None]
        if usable_spend and len(usable_spend) == len(records):
            computed_cost_per_solved = sum(usable_spend) / solved
    if explicit_cost_per_solved is not None:
        summary.cost_per_solved = explicit_cost_per_solved
    elif summary.raw_cps is not None:
        summary.cost_per_solved = summary.raw_cps
    else:
        summary.cost_per_solved = computed_cost_per_solved

    summary.guardrail_violations = sum(
        max(0, int(rec.guardrail_violation_count)) for rec in records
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
        "stability_curve": getattr(summary, "stability_curve", []),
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
