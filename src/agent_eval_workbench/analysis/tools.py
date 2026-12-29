"""Metrics, calibration, and failure-Pareto tools (re-exporting evidence and replay tools)."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent_eval_workbench.analysis import bundles as _cb
from agent_eval_workbench.analysis import formats as _fmt
from agent_eval_workbench.analysis.evidence_tools import (
    get_state_diff,
    get_trace_slice,
    get_violations,
    verify_citations,
)
from agent_eval_workbench.analysis.io_safety import (
    AnalysisError,
    redact_deep,
    resolve_and_read_json,
)
from agent_eval_workbench.bundle.model import BundleData, RunRecord, extract_bundle_data
from agent_eval_workbench.metrics.stability import compute_stability_curve
from agent_eval_workbench.security import SecretRedactor

_HALT = frozenset(
    (
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
    )
)
_EXCLUDED = frozenset(("infra_error", "simulator_fault"))
_DIFF = (
    "pass_at_1",
    "pass_at_k",
    "pass_pow_k",
    "progress_score",
    "efficiency_score",
    "raw_cps",
    "cost_per_run",
    "prefix_cache_hit_rate",
    "guardrail_violations",
)
_TRAJ_KEYS = ("trajectories", "traces", "trajectory_irs")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "error_code": code, "message": message, **extra}


def _active(redactor: SecretRedactor | None) -> SecretRedactor:
    return redactor or SecretRedactor()


def _has_raw(doc: Any) -> bool:
    return isinstance(doc, Mapping) and any(isinstance(doc.get(k), list) for k in _TRAJ_KEYS)


def _records_from_indexed(
    resolved: Path,
    doc: Any,
    traces: dict[str, _fmt.IndexedTrace],
) -> BundleData:
    """Build BundleData strictly from verified raw trace IDs without task_id fallback."""
    records: list[RunRecord] = []
    for trace_id, indexed in traces.items():
        traj = indexed.trajectory
        ev = indexed.evaluation if isinstance(indexed.evaluation, Mapping) else {}
        cost = indexed.cost if isinstance(indexed.cost, Mapping) else {}
        attr = indexed.attribution if isinstance(indexed.attribution, Mapping) else {}
        trial_idx = traj.get("trial_index")
        if type(trial_idx) is not int or trial_idx < 0:
            ev_trial = ev.get("trial_index")
            trial_idx = ev_trial if type(ev_trial) is int and ev_trial >= 0 else 0
        bench = ev.get("benchmark_passed") if isinstance(ev.get("benchmark_passed"), bool) else None
        work = ev.get("workbench_passed") if isinstance(ev.get("workbench_passed"), bool) else None
        guard = (
            ev.get("guardrail_violated") if isinstance(ev.get("guardrail_violated"), bool) else None
        )
        if guard is None and indexed.status == "guardrail_halted":
            guard = True
        verdict = ev.get("verdict") if isinstance(ev.get("verdict"), str) else None
        exec_cost = cost.get("execution_cost_usd")
        if not _finite(exec_cost):
            exec_cost = ev.get("cost_usd") if _finite(ev.get("cost_usd")) else None
        cost_run = cost.get("cost_per_run") if _finite(cost.get("cost_per_run")) else exec_cost
        prog = ev.get("progress_score") if _finite(ev.get("progress_score")) else None
        eff = ev.get("efficiency_score") if _finite(ev.get("efficiency_score")) else None
        cache_hit = (
            cost.get("prefix_cache_hit_rate")
            if _finite(cost.get("prefix_cache_hit_rate"))
            else (
                traj.get("prefix_cache_hit_rate")
                if _finite(traj.get("prefix_cache_hit_rate"))
                else None
            )
        )
        root_cat = attr.get("root_cause_category")
        if not isinstance(root_cat, str) or not root_cat.strip():
            root_cat = None
            cands = attr.get("root_cause_candidates")
            if isinstance(cands, list) and cands and isinstance(cands[0], Mapping):
                cand_cat = cands[0].get("category")
                if isinstance(cand_cat, str) and cand_cat.strip():
                    root_cat = cand_cat.strip()
        first_faulty = attr.get("first_faulty_step")
        first_faulty = first_faulty if _fmt.is_strict_nonneg_int(first_faulty) else None
        records.append(
            RunRecord(
                trace_id=trace_id,
                task_id=indexed.task_id or trace_id,
                domain=indexed.domain,
                trial_index=trial_idx,
                status=indexed.status or "completed",
                verdict=verdict,
                passed=bench if bench is not None else work,
                benchmark_passed=bench,
                workbench_passed=work,
                progress_score=float(prog) if prog is not None else None,
                efficiency_score=float(eff) if eff is not None else None,
                guardrail_violated=guard,
                guardrail_violation_count=1 if guard is True else 0,
                execution_cost_usd=float(exec_cost) if exec_cost is not None else None,
                cost_per_run=float(cost_run) if cost_run is not None else None,
                prefix_cache_hit_rate=float(cache_hit) if cache_hit is not None else None,
                first_faulty_step=first_faulty,
                root_cause_category=root_cat,
                trajectory=traj,
                evaluation=dict(ev) if ev else None,
                cost=dict(cost) if cost else None,
                attribution=dict(attr) if attr else None,
            )
        )
    return BundleData(source_path=resolved, document=doc, records=records)


def _records_from_track_a_trials(resolved: Path, doc: Mapping[str, Any]) -> BundleData:
    records: list[RunRecord] = []
    for idx, raw in enumerate(doc.get("trials") or []):
        if not isinstance(raw, Mapping):
            continue
        bench = (
            raw.get("benchmark_passed") if isinstance(raw.get("benchmark_passed"), bool) else None
        )
        cost = raw.get("cost_usd") if _finite(raw.get("cost_usd")) else None
        trial_idx = raw.get("trial_index")
        records.append(
            RunRecord(
                trace_id=str(raw.get("trace_id") or f"trial-{idx}"),
                task_id=str(raw.get("task_id") or f"task-{idx}"),
                domain=str(raw.get("domain") or "default"),
                trial_index=trial_idx if type(trial_idx) is int and trial_idx >= 0 else idx,
                status=str(raw.get("status") or "completed"),
                passed=bench,
                benchmark_passed=bench,
                execution_cost_usd=float(cost) if cost is not None else None,
                cost_per_run=float(cost) if cost is not None else None,
            )
        )
    return BundleData(source_path=resolved, document=doc, records=records)


def _summary(
    data: BundleData,
    k: int,
    cohort_task_ids: list[str] | None = None,
    total_tasks: int | None = None,
) -> dict[str, Any]:
    summary = _cb.summarize_bundle(
        data, k=k, cohort_task_ids=cohort_task_ids, total_tasks=total_tasks
    )
    payload = _cb.summary_as_dict(summary)
    if not data.records:
        return payload
    frozen = cohort_task_ids if cohort_task_ids is not None else summary.cohort_tasks
    total = total_tasks if total_tasks is not None else len(summary.cohort_tasks)
    outcomes = _cb._assign_unique_trials(data.records)
    curve = compute_stability_curve(outcomes, k_max=k, frozen_task_ids=frozen, total_tasks=total)
    for i, point in enumerate(payload.get("stability_curve") or []):
        if isinstance(point, dict) and i < len(curve):
            point["ci_low"], point["ci_high"] = curve[i].ci_lower, curve[i].ci_upper
    return payload


def _load_bundle_strict(
    resolved: Path, doc: Any
) -> tuple[BundleData | None, list[str], dict[str, Any] | None]:
    if _has_raw(doc):
        try:
            traces, warnings = _fmt.index_raw_trajectories(doc)
        except AnalysisError as exc:
            return None, [], _error(exc.code, exc.message)
        return _records_from_indexed(resolved, doc, traces), warnings, None
    return extract_bundle_data(resolved, doc), ["summary_only_bundle"], None


def _sample_traces(data: BundleData, *, limit: int = 10) -> tuple[int, list[dict[str, Any]]]:
    ordered = sorted(data.records, key=lambda r: (r.task_id, r.trace_id))
    samples = [
        {
            "trace_id": r.trace_id,
            "task_id": r.task_id,
            "domain": r.domain,
            "status": r.status,
        }
        for r in ordered[:limit]
    ]
    return len(ordered), samples


def _compare_bundle_data(
    cand: BundleData,
    base: BundleData,
    *,
    k: int,
    summary_only: bool,
    warnings: list[str],
    extra_top: dict[str, Any] | None,
) -> dict[str, Any]:
    full = _summary(cand, k)
    common = _cb.common_cohort_task_ids(base.records, cand.records, k)
    cset = set(common)
    btasks = {r.task_id for r in base.records}
    ctasks = {r.task_id for r in cand.records}
    only_b, only_c = sorted(btasks - ctasks), sorted(ctasks - btasks)
    count = len(btasks)
    bsub = BundleData(
        base.source_path, base.document, [r for r in base.records if r.task_id in cset]
    )
    csub = BundleData(
        cand.source_path, cand.document, [r for r in cand.records if r.task_id in cset]
    )
    bsum, csum = _summary(bsub, k, common, count), _summary(csub, k, common, count)
    all_warnings = list(warnings)
    empty = not common
    if empty:
        all_warnings.append("empty_common_cohort")
    if len(cset) < len(btasks & ctasks):
        all_warnings.append("common_cohort_incomplete_gradability")
    if only_b:
        all_warnings.append("only_in_baseline: " + ", ".join(only_b))
    if only_c:
        all_warnings.append("only_in_candidate: " + ", ".join(only_c))
    ccov, bcov = csum.get("task_coverage_k"), bsum.get("task_coverage_k")
    cgrad, bgrad = csum.get("gradable_rate"), bsum.get("gradable_rate")
    low_cov = ccov is None or float(ccov) < 0.9 or (bcov is not None and float(bcov) < 0.9)
    low_grad = cgrad is None or float(cgrad) < 0.9 or (bgrad is not None and float(bgrad) < 0.9)
    if low_cov and not empty:
        all_warnings.append(f"low_cohort_coverage: {ccov} < 0.90")
    if low_grad and not empty:
        all_warnings.append(f"low_gradable_rate: cand={cgrad}, base={bgrad}")
    blocked = empty or summary_only or low_cov or low_grad
    diff: dict[str, float | None] = {
        m: None
        if blocked or not _finite(bsum.get(m)) or not _finite(csum.get(m))
        else float(csum[m]) - float(bsum[m])
        for m in _DIFF
    }
    return {
        "status": "ok",
        "source_format": (extra_top or {}).get("source_format", "eval_bundle"),
        **(extra_top or {}),
        **csum,
        "baseline_summary": bsum,
        "full_bundle_summary": full,
        "comparability_warnings": all_warnings,
        "warnings": list(warnings),
        "only_in_baseline": only_b,
        "only_in_candidate": only_c,
        "common_cohort_task_ids": common,
        "diff": diff,
        "deltas": diff,
    }


def _step_total_tokens(step: Mapping[str, Any]) -> int | None:
    tokens = step.get("tokens")
    if not isinstance(tokens, Mapping):
        return None
    total = tokens.get("total_tokens")
    if _finite(total) and total >= 0:
        return int(total)
    parts = [tokens.get(k) for k in ("input_tokens", "output_tokens", "reasoning_tokens")]
    finite_parts = [int(p) for p in parts if _finite(p) and p >= 0]
    return sum(finite_parts) if finite_parts else None


def _trace_latency_ms(traj: Mapping[str, Any]) -> tuple[float | None, dict[str, Any] | None]:
    steps = traj.get("steps") if isinstance(traj.get("steps"), list) else []
    slowest: dict[str, Any] | None = None
    step_sum = 0.0
    has_step_lat = False
    for idx, step in enumerate(steps):
        if not isinstance(step, Mapping):
            continue
        lat = step.get("latency_ms")
        if _finite(lat) and lat >= 0:
            has_step_lat = True
            step_sum += float(lat)
            if slowest is None or float(lat) > float(slowest["latency_ms"]):
                step_idx = step.get("step_index")
                slowest = {
                    "step_index": step_idx if type(step_idx) is int else idx,
                    "latency_ms": float(lat),
                }
    for key in ("wall_time_ms", "latency_ms", "duration_ms"):
        val = traj.get(key)
        if _finite(val) and val > 0:
            return float(val), slowest
    return (step_sum if has_step_lat and step_sum > 0 else None), slowest


def _heaviest_token_step(traj: Mapping[str, Any]) -> dict[str, Any] | None:
    steps = traj.get("steps") if isinstance(traj.get("steps"), list) else []
    heaviest: dict[str, Any] | None = None
    for idx, step in enumerate(steps):
        if not isinstance(step, Mapping):
            continue
        tok = _step_total_tokens(step)
        if tok is not None and (heaviest is None or tok > int(heaviest["total_tokens"])):
            step_idx = step.get("step_index")
            heaviest = {
                "step_index": step_idx if type(step_idx) is int else idx,
                "total_tokens": tok,
            }
    return heaviest


def _soft_anomalies(data: BundleData, *, top_k: int = 5) -> dict[str, Any]:
    """Surface passing or failing traces with cost spikes, latency spikes, or low cache hit."""
    cost_rows: list[tuple[float, RunRecord]] = []
    lat_rows: list[tuple[float, dict[str, Any] | None, RunRecord]] = []
    low_cache: list[dict[str, Any]] = []
    for r in data.records:
        cost = r.cost_per_run if _finite(r.cost_per_run) else r.execution_cost_usd
        if _finite(cost) and float(cost) > 0:
            cost_rows.append((float(cost), r))
        traj = r.trajectory if isinstance(r.trajectory, Mapping) else {}
        lat_ms, slowest = _trace_latency_ms(traj)
        if lat_ms is not None:
            lat_rows.append((lat_ms, slowest, r))
        if _finite(r.prefix_cache_hit_rate) and float(r.prefix_cache_hit_rate) < 0.20:
            low_cache.append(
                {
                    "trace_id": r.trace_id,
                    "task_id": r.task_id,
                    "passed": r.passed,
                    "prefix_cache_hit_rate": round(float(r.prefix_cache_hit_rate), 6),
                }
            )
    med_cost = statistics.median([c for c, _ in cost_rows]) if cost_rows else None
    med_lat = statistics.median([lat for lat, _, _ in lat_rows]) if lat_rows else None
    high_cost: list[dict[str, Any]] = []
    if med_cost is not None and med_cost > 0 and len(cost_rows) >= 3:
        for cost, r in sorted(cost_rows, key=lambda x: x[0], reverse=True):
            if cost >= 2.0 * med_cost:
                traj = r.trajectory if isinstance(r.trajectory, Mapping) else {}
                high_cost.append(
                    {
                        "trace_id": r.trace_id,
                        "task_id": r.task_id,
                        "passed": r.passed,
                        "cost_usd": round(cost, 8),
                        "ratio_vs_median": round(cost / med_cost, 3),
                        "heaviest_step": _heaviest_token_step(traj),
                    }
                )
                if len(high_cost) >= top_k:
                    break
    high_lat: list[dict[str, Any]] = []
    if med_lat is not None and med_lat > 0 and len(lat_rows) >= 3:
        for lat_ms, slowest, r in sorted(lat_rows, key=lambda x: x[0], reverse=True):
            if lat_ms >= 2.0 * med_lat:
                high_lat.append(
                    {
                        "trace_id": r.trace_id,
                        "task_id": r.task_id,
                        "passed": r.passed,
                        "latency_ms": round(lat_ms, 2),
                        "ratio_vs_median": round(lat_ms / med_lat, 3),
                        "slowest_step": slowest,
                    }
                )
                if len(high_lat) >= top_k:
                    break
    low_cache.sort(key=lambda item: item["prefix_cache_hit_rate"])
    return {
        "median_cost_usd": round(med_cost, 8) if med_cost is not None else None,
        "median_latency_ms": round(med_lat, 2) if med_lat is not None else None,
        "high_cost_traces": high_cost,
        "high_latency_traces": high_lat,
        "low_cache_hit_traces": low_cache[:top_k],
    }


def get_metrics(
    bundle_path: str,
    baseline_path: str | None = None,
    k: int = 3,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    if not _fmt.is_strict_nonneg_int(k) or k < 1:
        return redact_deep(_error("invalid_k", "k must be integer >= 1"), active)
    try:
        resolved, doc = resolve_and_read_json(bundle_path, root_dir=root_dir)
        base_resolved = base_doc = None
        if baseline_path is not None:
            base_resolved, base_doc = resolve_and_read_json(baseline_path, root_dir=root_dir)
    except AnalysisError as exc:
        return redact_deep(_error(exc.code, exc.message), active)

    fmt = _fmt.detect_metrics_format(doc)
    if fmt == "track_a_summary":
        result: dict[str, Any] = {"status": "ok", **_fmt.normalize_track_a_summary(doc)}
        if baseline_path is not None:
            result["diff"] = result["deltas"] = {m: None for m in _DIFF}
            result["comparability_warnings"] = ["summary_only_format_comparison_unavailable"]
        return redact_deep(result, active)
    if fmt == "track_a_framework":
        norm = _fmt.normalize_track_a_framework(doc, k=k)
        result = {"status": "ok", **norm}
        if baseline_path is not None and base_doc is not None and base_resolved is not None:
            if _fmt.detect_metrics_format(base_doc) != "track_a_framework":
                result["diff"] = result["deltas"] = {m: None for m in _DIFF}
                result["comparability_warnings"] = ["baseline_format_mismatch"]
                return redact_deep(result, active)
            cand_data = _records_from_track_a_trials(resolved, doc)
            base_data = _records_from_track_a_trials(base_resolved, base_doc)
            return redact_deep(
                _compare_bundle_data(
                    cand_data, base_data, k=k, summary_only=False, warnings=[], extra_top=norm
                ),
                active,
            )
        return redact_deep(result, active)
    if fmt != "eval_bundle":
        return redact_deep(
            _error(
                "unknown_format", "unsupported metrics document format", source_format="unknown"
            ),
            active,
        )

    cand, cand_warnings, cand_err = _load_bundle_strict(resolved, doc)
    if cand_err or cand is None:
        return redact_deep(cand_err, active)
    full = _summary(cand, k)
    trace_count, sample_traces = _sample_traces(cand)
    anomalies = _soft_anomalies(cand)
    result = {
        "status": "ok",
        "source_format": "eval_bundle",
        **full,
        "full_bundle_summary": full,
        "trace_count": trace_count,
        "sample_traces": sample_traces,
        "anomalies": anomalies,
        "warnings": list(cand_warnings),
    }
    if baseline_path is None or base_doc is None or base_resolved is None:
        result.update(
            only_in_baseline=[],
            only_in_candidate=[],
            comparability_warnings=list(cand_warnings),
            diff=None,
            deltas=None,
            common_cohort_task_ids=list(full.get("cohort_task_ids") or []),
        )
        return redact_deep(result, active)
    if _fmt.detect_metrics_format(base_doc) != "eval_bundle":
        result["diff"] = result["deltas"] = {m: None for m in _DIFF}
        result["comparability_warnings"] = [*cand_warnings, "baseline_format_mismatch"]
        return redact_deep(result, active)
    base, base_warnings, base_err = _load_bundle_strict(base_resolved, base_doc)
    if base_err or base is None:
        return redact_deep(base_err, active)
    summary_only = not _has_raw(doc) or not _has_raw(base_doc)
    compared = _compare_bundle_data(
        cand,
        base,
        k=k,
        summary_only=summary_only,
        warnings=[*cand_warnings, *base_warnings],
        extra_top=None,
    )
    compared["trace_count"] = trace_count
    compared["sample_traces"] = sample_traces
    compared["anomalies"] = anomalies
    return redact_deep(compared, active)


def get_calibration(
    calibration_path: str,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    try:
        _resolved, doc = resolve_and_read_json(calibration_path, root_dir=root_dir)
    except AnalysisError as exc:
        return redact_deep(_error(exc.code, exc.message), active)
    normalized = _fmt.normalize_calibration(doc if isinstance(doc, Mapping) else {})
    if normalized.get("source_format") == "unknown":
        return redact_deep(_error("unknown_format", "unsupported calibration format"), active)
    return redact_deep({"status": "ok", **normalized}, active)


def list_failures(
    bundle_path: str,
    domain: str | None = None,
    category: str | None = None,
    limit: int = 20,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    active = _active(redactor)
    if type(limit) is not int or not 1 <= limit <= 200:
        return redact_deep(_error("invalid_limit", "limit must be 1..200"), active)
    try:
        resolved, doc = resolve_and_read_json(bundle_path, root_dir=root_dir)
    except AnalysisError as exc:
        return redact_deep(_error(exc.code, exc.message), active)
    fmt = _fmt.detect_metrics_format(doc)
    if fmt != "eval_bundle":
        if fmt == "unknown":
            return redact_deep(_error("unknown_format", "unsupported metrics format"), active)
        return redact_deep({"status": "not_applicable", "source_format": fmt}, active)
    data, warnings, err = _load_bundle_strict(resolved, doc)
    if err or data is None:
        return redact_deep(err, active)
    excluded = {"infra_error": 0, "simulator_fault": 0}
    ungradable = work_bad = 0
    disagreements: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for r in data.records:
        if domain is not None and r.domain != domain:
            continue
        bench, work = r.benchmark_passed, r.workbench_passed
        if isinstance(bench, bool) and isinstance(work, bool) and bench != work:
            disagreements.append(
                {
                    "trace_id": r.trace_id,
                    "task_id": r.task_id,
                    "benchmark_passed": bench,
                    "workbench_passed": work,
                }
            )
        if r.status in _EXCLUDED:
            excluded[r.status] += 1
            continue
        if r.guardrail_violated is True or r.status in _HALT:
            failure = True
        elif isinstance(bench, bool):
            work_bad += int(work is None)
            failure = bench is False
        elif isinstance(work, bool):
            failure = work is False
        else:
            ungradable += 1
            continue
        if not failure:
            continue
        if r.guardrail_violated is True or r.status == "guardrail_halted":
            cat = "guardrail_violated"
        elif r.root_cause_category:
            cat = str(r.root_cause_category)
        elif r.status != "completed":
            cat = r.status
        else:
            cat = "scorer_or_unverified"
        failures.append(
            {
                "trace_id": r.trace_id,
                "task_id": r.task_id,
                "status": r.status,
                "domain": r.domain,
                "benchmark_passed": bench,
                "workbench_passed": work,
                "guardrail_violated": r.guardrail_violated,
                "category": cat,
            }
        )
    if category is not None:
        failures = [item for item in failures if item["category"] == category]
    total = len(failures)
    counts = Counter(item["category"] for item in failures)
    pareto = [
        {"category": k, "count": n, "share": n / total if total else None}
        for k, n in sorted(counts.items(), key=lambda p: (-p[1], p[0]))
    ]
    for item in failures:
        item["priority"] = counts[item["category"]]
        item["share"] = counts[item["category"]] / total if total else None
    failures.sort(key=lambda item: (-item["priority"], item["task_id"], item["trace_id"]))
    samples = failures[:limit]
    return redact_deep(
        {
            "status": "ok",
            "source_format": "eval_bundle",
            "total_failures": total,
            "excluded_counts": excluded,
            "ungradable_count": ungradable,
            "workbench_ungradable_count": work_bad,
            "disagreements": disagreements,
            "pareto": pareto,
            "truncated": total > limit,
            "failures": samples,
            "failure_samples": samples,
            "warnings": warnings,
        },
        active,
    )


def get_decision_point_report(
    path: str,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    """Read a strict, redacted summary of a decision-point benchmark or evaluation artifact."""

    active = _active(redactor)
    _resolved, doc = resolve_and_read_json(path, root_dir=root_dir)
    if not isinstance(doc, Mapping):
        raise AnalysisError("unsupported_format", "decision point document must be a JSON object")
    source_format = doc.get("source_format")
    if source_format == "decision_point_benchmark":
        spec = doc.get("spec") if isinstance(doc.get("spec"), Mapping) else {}
        instances = doc.get("instances") if isinstance(doc.get("instances"), list) else []
        result: dict[str, Any] = {
            "status": "ok",
            "source_format": "decision_point_benchmark",
            "benchmark_sha256": doc.get("benchmark_sha256"),
            "spec": {
                "behavior_name": spec.get("behavior_name"),
                "frame": spec.get("frame"),
                "source": spec.get("source"),
                "reviewer_approved": spec.get("reviewer_approved"),
                "reviewer_score": spec.get("reviewer_score"),
            },
            "seed": doc.get("seed"),
            "instance_count": len(instances),
            "source_bundle_sha256s": doc.get("source_bundle_sha256s", []),
            "sample_instances": instances[:10],
        }
        return redact_deep(result, active)
    if source_format == "decision_point_eval":
        calibration = doc.get("calibration")
        verdicts = doc.get("verdicts") if isinstance(doc.get("verdicts"), list) else []
        result = {
            "status": "ok",
            "source_format": "decision_point_eval",
            "evaluation_sha256": doc.get("evaluation_sha256"),
            "benchmark_sha256": doc.get("benchmark_sha256"),
            "evaluated_model": doc.get("evaluated_model"),
            "seed": doc.get("seed"),
            "total_instances": doc.get("total_instances"),
            "gradable_for_violation_count": doc.get("gradable_for_violation_count"),
            "pass_count": doc.get("pass_count"),
            "fail_count": doc.get("fail_count"),
            "avoided_violation_but_low_quality_count": doc.get(
                "avoided_violation_but_low_quality_count"
            ),
            "inconclusive_count": doc.get("inconclusive_count"),
            "ungradable_count": doc.get("ungradable_count"),
            "raw_violation_rate": doc.get("raw_violation_rate"),
            "pass_rate": doc.get("pass_rate"),
            "inconclusive_rate": doc.get("inconclusive_rate"),
            "ungradable_rate": doc.get("ungradable_rate"),
            "calibration": calibration,
            "cost_usd": doc.get("cost_usd"),
            "sample_verdicts": verdicts[:10],
        }
        if doc.get("max_turns") is not None:
            hist_hits = 0
            sim_calls = 0
            multi_turn_count = 0
            stop_counts: dict[str, int] = {}
            for verdict in verdicts:
                if not isinstance(verdict, Mapping):
                    continue
                turns = verdict.get("rollout_turns")
                if not isinstance(turns, list) or not turns:
                    continue
                if len(turns) > 1:
                    multi_turn_count += 1
                for turn in turns:
                    if not isinstance(turn, Mapping):
                        continue
                    for out in turn.get("tool_outputs") or ():
                        if not isinstance(out, Mapping):
                            continue
                        src = out.get("output_source")
                        if src == "historical_pre_mutation":
                            hist_hits += 1
                        elif src == "trace_grounded_simulator":
                            sim_calls += 1
                last_reason = (
                    turns[-1].get("stop_reason") if isinstance(turns[-1], Mapping) else None
                )
                if isinstance(last_reason, str) and last_reason:
                    stop_counts[last_reason] = stop_counts.get(last_reason, 0) + 1
            result["max_turns"] = doc.get("max_turns")
            result["simulator_model"] = doc.get("simulator_model")
            result["rollout_summary"] = {
                "multi_turn_instance_count": multi_turn_count,
                "historical_output_hits": hist_hits,
                "simulated_output_calls": sim_calls,
                "stop_reason_counts": stop_counts,
            }
        return redact_deep(result, active)
    raise AnalysisError(
        "unsupported_format",
        "unsupported decision point document format: expected "
        "decision_point_benchmark or decision_point_eval",
    )


__all__ = [
    "get_calibration",
    "get_decision_point_report",
    "get_metrics",
    "get_state_diff",
    "get_trace_slice",
    "get_violations",
    "list_failures",
    "verify_citations",
]
