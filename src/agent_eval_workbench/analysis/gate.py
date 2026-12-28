"""Diff and CI gate command logic with regression, coverage, cost, and safety checks."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from agent_eval_workbench.analysis.bundles import (
    BundleData,
    BundleSummary,
    common_cohort_task_ids,
    extract_bundle_data,
    load_bundle_document,
    summarize_bundle,
    summary_as_dict,
)
from agent_eval_workbench.analysis.gate_decision_point import execute_decision_point_gate
from agent_eval_workbench.analysis.gate_v15 import (
    PR_COMMENT_MARKER,
    append_bundle_pr_attribution,
    compute_p95_latency_ms,
    compute_trial_cohort_diff,
    render_gate_markdown,
    render_gate_table,
    write_pr_comment_file,
)
from agent_eval_workbench.cli.common import CLIConfigError, parse_json_document
from agent_eval_workbench.storage.cassette_gate import metadata_mismatch as _metadata_mismatch
from agent_eval_workbench.storage.cassette_source import (
    bundle_cli_metadata,
    load_cassette_source,
)

console = Console()


def _fmt(value: Any, *, pp: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value * 100:+.2f}pp" if pp else f"{value:.4f}"
    return str(value)


def _metric_entry(base: Any, candidate: Any, *, pp: bool = False) -> dict[str, Any]:
    delta = None
    if base is not None and candidate is not None:
        delta = candidate - base
    return {
        "base": base,
        "candidate": candidate,
        "delta": delta,
        "delta_pp": None if delta is None else delta * 100.0,
        "delta_label": _fmt(delta, pp=pp) if delta is not None else "n/a",
    }


def _task_pass_rates(records: Sequence[Any]) -> dict[str, tuple[int, int]]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for rec in records:
        if rec.passed is None:
            continue
        counts[rec.task_id][1] += 1
        counts[rec.task_id][0] += int(rec.passed is True)
    return {task: (values[0], values[1]) for task, values in counts.items()}


def _newly_failing(base: BundleData, candidate: BundleData) -> list[dict[str, Any]]:
    base_rates = _task_pass_rates(base.records)
    cand_rates = _task_pass_rates(candidate.records)
    failing: list[dict[str, Any]] = []
    tasks = sorted(set(base_rates) | set(cand_rates))
    base_by_task: dict[str, list[Any]] = defaultdict(list)
    cand_by_task: dict[str, list[Any]] = defaultdict(list)
    for rec in base.records:
        base_by_task[rec.task_id].append(rec)
    for rec in candidate.records:
        cand_by_task[rec.task_id].append(rec)
    for task in tasks:
        if task not in base_rates or task not in cand_rates:
            continue
        base_pass, base_grad = base_rates[task]
        cand_pass, cand_grad = cand_rates[task]
        if base_grad == 0 or cand_grad == 0:
            continue
        base_rate = base_pass / base_grad
        cand_rate = cand_pass / cand_grad
        if cand_rate >= base_rate:
            continue
        cand_failures = [rec for rec in cand_by_task[task] if rec.passed is False]
        if not cand_failures:
            continue
        base_ff = next(
            (
                rec.first_faulty_step
                for rec in base_by_task[task]
                if rec.first_faulty_step is not None
            ),
            None,
        )
        cand_ff = next(
            (rec.first_faulty_step for rec in cand_failures if rec.first_faulty_step is not None),
            next(
                (
                    rec.first_faulty_step
                    for rec in cand_by_task[task]
                    if rec.first_faulty_step is not None
                ),
                None,
            ),
        )
        failing.append(
            {
                "task_id": task,
                "base_pass_rate": base_rate,
                "candidate_pass_rate": cand_rate,
                "base_first_faulty_step": base_ff,
                "candidate_first_faulty_step": cand_ff,
                "first_faulty_step": cand_ff,
            }
        )
    return failing


def _regression_pp(base: BundleSummary, candidate: BundleSummary) -> float | None:
    deltas: list[float] = []
    for base_value, cand_value in (
        (base.pass_at_1, candidate.pass_at_1),
        (base.pass_pow_k, candidate.pass_pow_k),
    ):
        if base_value is not None and cand_value is not None:
            deltas.append((base_value - cand_value) * 100.0)
    if not deltas:
        return None
    return max(0.0, max(deltas))


def execute_diff(
    base_bundle: str | Path,
    cand_bundle: str | Path,
    *,
    mode: str = "model-compare",
    k: int = 3,
    min_coverage: float = 0.90,
    min_gradable_coverage: float = 0.90,
    max_regression_pp: float = 5.0,
    output_format: str = "table",
    fail_on_regression: bool = False,
) -> int:
    """Compare aligned cohort metrics between two evaluation bundles."""

    if mode not in {"model-compare", "adapter-compare", "harness-ablation"}:
        raise CLIConfigError(f"unsupported --mode: {mode}")
    if output_format not in {"table", "json", "markdown"}:
        raise CLIConfigError(f"unsupported --format: {output_format}")
    if k < 1:
        raise CLIConfigError("--k must be >= 1")
    base_path, base_doc = load_bundle_document(base_bundle)
    cand_path, cand_doc = load_bundle_document(cand_bundle)
    base_data = extract_bundle_data(base_path, base_doc)
    cand_data = extract_bundle_data(cand_path, cand_doc)
    base_tasks = sorted({rec.task_id for rec in base_data.records})
    cand_tasks = sorted({rec.task_id for rec in cand_data.records})
    common_cohort = common_cohort_task_ids(base_data.records, cand_data.records, k)
    cohort = common_cohort
    expected_total = len(base_tasks)
    base_summary = summarize_bundle(
        base_data,
        k=k,
        cohort_task_ids=cohort,
        total_tasks=expected_total,
        min_coverage=min_coverage,
        min_gradable_coverage=min_gradable_coverage,
    )
    cand_summary = summarize_bundle(
        cand_data,
        k=k,
        cohort_task_ids=cohort,
        total_tasks=expected_total,
        min_coverage=min_coverage,
        min_gradable_coverage=min_gradable_coverage,
    )
    metrics = {
        "pass_at_1": _metric_entry(base_summary.pass_at_1, cand_summary.pass_at_1, pp=True),
        "pass_pow_k": _metric_entry(base_summary.pass_pow_k, cand_summary.pass_pow_k, pp=True),
        "progress_score": _metric_entry(base_summary.progress_score, cand_summary.progress_score),
        "raw_cps": _metric_entry(base_summary.raw_cps, cand_summary.raw_cps),
        "calibrated_est_cps": _metric_entry(
            base_summary.calibrated_est_cps, cand_summary.calibrated_est_cps
        ),
        "prefix_cache_hit_rate": _metric_entry(
            base_summary.prefix_cache_hit_rate, cand_summary.prefix_cache_hit_rate
        ),
    }
    newly_failing = _newly_failing(base_data, cand_data)
    regression_pp = _regression_pp(base_summary, cand_summary)
    failures: list[str] = []
    if cand_summary.task_coverage_k is None or cand_summary.task_coverage_k < min_coverage:
        failures.append(
            f"task coverage {_fmt(cand_summary.task_coverage_k)} < min_coverage {min_coverage:.2f}"
        )
    if cand_summary.gradable_rate is None or cand_summary.gradable_rate < min_gradable_coverage:
        failures.append(
            "gradable coverage "
            f"{_fmt(cand_summary.gradable_rate)} < min_gradable_coverage "
            f"{min_gradable_coverage:.2f}"
        )
    if regression_pp is not None and regression_pp > max_regression_pp:
        failures.append(
            f"regression {regression_pp:.2f}pp > max_regression_pp {max_regression_pp:.2f}"
        )
    nonempty = bool(
        base_data.records
        or cand_data.records
        or base_data.explicit_metrics
        or cand_data.explicit_metrics
    )
    computable = any(
        value is not None
        for value in (
            base_summary.pass_at_1,
            base_summary.pass_pow_k,
            cand_summary.pass_at_1,
            cand_summary.pass_pow_k,
        )
    )
    if nonempty and not computable:
        failures.append("no computable metric on nonempty bundle mismatch")
    payload: dict[str, Any] = {
        "mode": mode,
        "k": k,
        "base_bundle": str(base_path),
        "candidate_bundle": str(cand_path),
        "cohort": {
            "cohort_id": base_summary.stability.get("cohort_id")
            or cand_summary.stability.get("cohort_id"),
            "task_ids": cohort,
            "task_count": len(cohort),
            "expected_task_count": expected_total,
            "common_tasks": common_cohort,
            "base_only_tasks": sorted(set(base_tasks) - set(cand_tasks)),
            "candidate_only_tasks": sorted(set(cand_tasks) - set(base_tasks)),
        },
        "base": summary_as_dict(base_summary),
        "candidate": summary_as_dict(cand_summary),
        "metrics": metrics,
        "newly_failing_first_faulty_steps": newly_failing,
        "regression_pp": regression_pp,
        "max_regression_pp": max_regression_pp,
        "coverage": {
            "task_coverage_k": cand_summary.task_coverage_k,
            "min_coverage": min_coverage,
            "gradable_rate": cand_summary.gradable_rate,
            "min_gradable_coverage": min_gradable_coverage,
        },
        "failures": failures,
        "status": "fail" if failures else "pass",
    }
    payload.update(
        {
            "pass_at_1": metrics["pass_at_1"],
            "pass_pow_k": metrics["pass_pow_k"],
            "pass_k": metrics["pass_pow_k"],
            "pass_hat_k": metrics["pass_pow_k"],
            "progress_score": metrics["progress_score"],
            "raw_cps": metrics["raw_cps"],
            "calibrated_est_cps": metrics["calibrated_est_cps"],
            "prefix_cache_hit_rate": metrics["prefix_cache_hit_rate"],
            "newly_failing": newly_failing,
        }
    )
    if output_format == "json":
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    elif output_format == "markdown":
        typer.echo(_diff_markdown(payload, k=k))
    else:
        console.print(_diff_table(payload, k=k))
        _print_diff_table_extras(payload)
    if fail_on_regression and failures:
        if output_format != "json":
            typer.echo("regression_failure: " + "; ".join(failures), err=True)
        return 1
    return 0


def _diff_rows(payload: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    labels = (
        ("pass@1", "pass_at_1"),
        ("progress_score", "progress_score"),
        ("raw_cps", "raw_cps"),
        ("calibrated_est_cps", "calibrated_est_cps"),
        ("prefix_cache_hit_rate", "prefix_cache_hit_rate"),
    )
    rows = []
    for label, key in labels:
        entry = payload["metrics"][key]
        rows.append((label, _fmt(entry["base"]), _fmt(entry["candidate"]), entry["delta_label"]))
    pow_entry = payload["metrics"]["pass_pow_k"]
    rows.insert(
        1,
        (
            f"pass^{payload['k']}",
            _fmt(pow_entry["base"]),
            _fmt(pow_entry["candidate"]),
            pow_entry["delta_label"],
        ),
    )
    return rows


def _print_diff_table_extras(payload: Mapping[str, Any]) -> None:
    failures = payload.get("failures") or []
    if failures:
        console.print("Failures: " + "; ".join(str(item) for item in failures))
    newly = payload.get("newly_failing_first_faulty_steps") or []
    if newly:
        console.print("Newly failing First Faulty Steps:")
        for item in newly:
            console.print(
                f"  {item['task_id']}: base pass rate={_fmt(item['base_pass_rate'])}, "
                f"candidate pass rate={_fmt(item['candidate_pass_rate'])}, "
                f"base FFS={_fmt(item['base_first_faulty_step'])}, "
                f"candidate FFS={_fmt(item['candidate_first_faulty_step'])}"
            )


def _diff_markdown(payload: Mapping[str, Any], *, k: int) -> str:
    lines = [
        f"## Diff ({payload['mode']}, k={k}, pass^{k} / pass^k)",
        "",
        "| Metric | Base | Candidate | Delta |",
        "| --- | --- | --- | --- |",
    ]
    for label, base, cand, delta in _diff_rows(payload):
        lines.append(f"| {label} | {base} | {cand} | {delta} |")
    failures = payload.get("failures") or []
    status = payload.get("status", "pass")
    lines.extend(["", f"Status: **{status.upper()}**"])
    if failures:
        lines.append("")
        lines.append("Failures:")
        for failure in failures:
            lines.append(f"- {failure}")
    newly = payload.get("newly_failing_first_faulty_steps") or []
    if newly:
        lines.extend(["", "Newly failing First Faulty Steps:", ""])
        lines.append("| Task | Base pass rate | Candidate pass rate | Base FFS | Candidate FFS |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in newly:
            lines.append(
                f"| {item['task_id']} | {_fmt(item['base_pass_rate'])} | "
                f"{_fmt(item['candidate_pass_rate'])} | "
                f"{_fmt(item['base_first_faulty_step'])} | "
                f"{_fmt(item['candidate_first_faulty_step'])} |"
            )
    return "\n".join(lines)


def _diff_table(payload: Mapping[str, Any], *, k: int) -> Table:
    table = Table(title=f"Diff ({payload['mode']}, k={k}, pass^k)")
    table.add_column("Metric")
    table.add_column("Base")
    table.add_column("Candidate")
    table.add_column("Delta")
    for label, base, cand, delta in _diff_rows(payload):
        table.add_row(label, base, cand, delta)
    table.add_row("Status", str(payload.get("status", "pass")), "", "")
    return table


def _trajectory_identities(document: Any) -> list[tuple[str, int]]:
    if not isinstance(document, Mapping):
        return []
    trajectories: Any = None
    for key in ("trajectories", "traces", "trajectory_irs"):
        if isinstance(document.get(key), (list, tuple)):
            trajectories = document[key]
            break
    if trajectories is None and isinstance(document.get("runs"), (list, tuple)):
        trajectories = []
        for item in document["runs"]:
            if isinstance(item, Mapping):
                traj = item.get("trajectory") or item.get("trace") or item.get("trajectory_ir")
                if isinstance(traj, Mapping):
                    trajectories.append(traj)
    if not isinstance(trajectories, (list, tuple)):
        return []
    identities: list[tuple[str, int]] = []
    for item in trajectories:
        if not isinstance(item, Mapping):
            continue
        task_id = item.get("task_id") or item.get("taskId")
        trial_index = item.get("trial_index", 0)
        if task_id is None:
            continue
        try:
            trial = int(trial_index)
        except (TypeError, ValueError):
            trial = 0
        identities.append((str(task_id), trial))
    return sorted(identities)


def _response_cassette_tasks(source: Any) -> list[str]:
    candidate = Path(source.path)
    directory = candidate if candidate.is_dir() else candidate.parent
    tasks_path = directory / "tasks.json"
    if tasks_path.is_file():
        try:
            document = parse_json_document(tasks_path)
        except CLIConfigError:
            document = None
        if isinstance(document, Mapping) and isinstance(document.get("tasks"), list):
            ids = [
                str(item.get("task_id") or item.get("id"))
                for item in document["tasks"]
                if isinstance(item, Mapping) and (item.get("task_id") or item.get("id"))
            ]
            if ids:
                return sorted(set(ids))
        if isinstance(document, list):
            ids = [
                str(item.get("task_id") or item.get("id"))
                for item in document
                if isinstance(item, Mapping) and (item.get("task_id") or item.get("id"))
            ]
            if ids:
                return sorted(set(ids))
    return sorted({str(key[0]) for key in source.task_responses})


def _verify_cassette_gate(path: str | Path, candidate_doc: Any) -> tuple[bool, str]:
    try:
        source = load_cassette_source(path)
    except Exception as exc:  # noqa: BLE001 - all cassette load failures are mismatch gates
        return False, f"cassette_mismatch: {exc}"
    candidate_meta = bundle_cli_metadata(candidate_doc)
    candidate_identities = _trajectory_identities(candidate_doc)
    if source.is_response_cassette:
        if not candidate_identities:
            return False, "cassette_mismatch: candidate bundle has no trajectories"
        if source.response_metadata:
            if not candidate_meta:
                return False, "cassette_mismatch: candidate has no request metadata"
            mismatch = _metadata_mismatch(source.response_metadata, candidate_meta)
            if mismatch is not None:
                return False, f"cassette_mismatch: {mismatch}"
        expected_cassette_sha = source.fingerprint
        candidate_cassette_sha = candidate_meta.get("cassette_sha256")
        if (
            expected_cassette_sha is not None
            and candidate_cassette_sha is not None
            and candidate_cassette_sha != expected_cassette_sha
        ):
            return False, "cassette_mismatch: candidate was produced from a different cassette"
        task_ids = _response_cassette_tasks(source)
        trials_value = source.response_metadata.get("trials")
        try:
            trials = int(trials_value) if trials_value is not None else None
        except (TypeError, ValueError):
            trials = None
        if task_ids and trials is not None:
            expected = sorted(
                (task_id, trial_index)
                for task_id in task_ids
                for trial_index in range(max(1, trials))
            )
            if sorted(set(candidate_identities)) != expected:
                return (
                    False,
                    "cassette_mismatch: candidate tasks/trials do not match cassette dataset",
                )
        return True, "candidate request/task metadata matches recorded response cassette"
    if not source.bundles:
        return False, "cassette_mismatch: cassette contains no EvalBundle recording"
    if not candidate_identities:
        return False, "cassette_mismatch: candidate bundle has no trajectories"
    reasons: list[str] = []
    for bundle in source.bundles:
        stored_meta = bundle_cli_metadata(bundle)
        if stored_meta:
            mismatch = _metadata_mismatch(stored_meta, candidate_meta)
            if mismatch is not None:
                reasons.append(mismatch)
                continue
        stored_identities = sorted(set(_trajectory_identities(bundle)))
        if stored_identities == sorted(set(candidate_identities)):
            return True, "candidate request/tasks match recorded cassette bundle"
        reasons.append("recorded trajectory task/trial identities differ from candidate")
    detail = reasons[0] if reasons else "no matching cassette recording"
    return False, f"cassette_mismatch: {detail}"


def execute_gate(
    candidate_bundle: str | Path,
    *,
    baseline: str | Path | None = None,
    cassette: str | Path | None = None,
    offline: bool = False,
    min_pass_hat_k: float = 0.60,
    k: int = 3,
    min_coverage: float = 0.90,
    min_gradable_coverage: float = 0.90,
    max_regression_pp: float = 5.0,
    max_cost_per_solved: float = 0.05,
    max_guardrail_violations: int = 0,
    markdown: bool = False,
    max_violation_rate: float | None = None,
    min_pass_rate: float | None = None,
    max_inconclusive_rate: float | None = None,
    max_ungradable_rate: float | None = None,
    max_dp_violation_regression: float | None = 0.05,
    max_p95_latency_ms: float | None = None,
    pr_comment_out: str | Path | None = None,
    baseline_branch: str | None = None,
    registry: str | Path | None = None,
    calibration_labels: str | Path | None = None,
) -> int:
    """Run absolute thresholds plus optional baseline regression diff gate."""

    del offline  # cassette verification is always deterministic/offline
    if k < 1:
        raise CLIConfigError("--k must be >= 1")
    if baseline is not None and baseline_branch is not None:
        raise CLIConfigError("--baseline and --baseline-branch are mutually exclusive")
    if baseline_branch is not None and registry is None:
        raise CLIConfigError("--baseline-branch requires --registry")
    if max_p95_latency_ms is not None and (
        isinstance(max_p95_latency_ms, bool) or max_p95_latency_ms <= 0
    ):
        raise CLIConfigError("--max-p95-latency-ms must be positive")
    pr_out_path = Path(pr_comment_out) if pr_comment_out is not None else None
    cand_path, cand_doc = load_bundle_document(candidate_bundle)
    from agent_eval_workbench.analysis.formats import detect_metrics_format

    candidate_format = detect_metrics_format(cand_doc)
    if candidate_format == "decision_point_eval":
        base_doc = None
        if baseline_branch is not None and registry is not None:
            from agent_eval_workbench.analysis.baseline_registry import resolve_baseline_artifact

            resolved = resolve_baseline_artifact(
                Path(registry),
                candidate_path=cand_path,
                candidate_doc=cand_doc,
                artifact_type="decision_point_eval",
                git_branch=baseline_branch,
                k=k,
            )
            _, base_doc = load_bundle_document(resolved)
        elif baseline is not None:
            _, base_doc = load_bundle_document(baseline)
        label_records = None
        if calibration_labels is not None:
            labels_doc = parse_json_document(calibration_labels)
            if isinstance(labels_doc, Mapping) and isinstance(labels_doc.get("records"), list):
                label_records = [
                    item for item in labels_doc["records"] if isinstance(item, Mapping)
                ]
            elif isinstance(labels_doc, list):
                label_records = [item for item in labels_doc if isinstance(item, Mapping)]
            else:
                raise CLIConfigError(
                    "calibration labels must be a JSON list or object with 'records' list"
                )
        return execute_decision_point_gate(
            cand_doc,
            baseline_doc=base_doc,
            max_violation_rate=max_violation_rate,
            min_pass_rate=min_pass_rate,
            max_inconclusive_rate=max_inconclusive_rate,
            max_ungradable_rate=max_ungradable_rate,
            max_dp_violation_regression=max_dp_violation_regression,
            markdown=markdown,
            pr_comment_out=pr_out_path,
            label_records=label_records,
        )
    if candidate_format == "decision_point_benchmark":
        raise CLIConfigError(
            "gate expects decision_point_eval input, received decision_point_benchmark"
        )
    cand_data = extract_bundle_data(cand_path, cand_doc)
    if baseline_branch is not None and registry is not None:
        from agent_eval_workbench.analysis.baseline_registry import resolve_baseline_artifact

        baseline = resolve_baseline_artifact(
            Path(registry),
            candidate_path=cand_path,
            candidate_doc=cand_doc,
            artifact_type="eval_bundle",
            git_branch=baseline_branch,
            k=k,
        )
    baseline_data: BundleData | None = None
    cohort_diff: dict[str, Any] | None = None
    if baseline is not None:
        base_path, base_doc = load_bundle_document(baseline)
        baseline_data = extract_bundle_data(base_path, base_doc)
        baseline_tasks = sorted({rec.task_id for rec in baseline_data.records})
        cohort = common_cohort_task_ids(baseline_data.records, cand_data.records, k)
        expected_total = len(baseline_tasks)
        cohort_diff = compute_trial_cohort_diff(baseline_data.records, cand_data.records)
    else:
        cohort = sorted({rec.task_id for rec in cand_data.records})
        expected_total = len(cohort)
    cand_summary = summarize_bundle(
        cand_data,
        k=k,
        cohort_task_ids=cohort,
        total_tasks=expected_total,
        min_coverage=min_coverage,
        min_gradable_coverage=min_gradable_coverage,
    )
    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        value: Any,
        threshold: Any,
        ok: bool,
        detail: str,
        operator: str,
    ) -> None:
        checks.append(
            {
                "name": name,
                "value": value,
                "threshold": threshold,
                "operator": operator,
                "status": "pass" if ok else "fail",
                "detail": detail,
            }
        )

    if cassette is not None:
        matched, detail = _verify_cassette_gate(cassette, cand_doc)
        add_check(
            "cassette_match", "match" if matched else "mismatch", "match", matched, detail, "=="
        )
    pass_value = cand_summary.pass_pow_k
    pass_ok = pass_value is not None and pass_value >= min_pass_hat_k
    add_check(
        "pass_hat_k",
        pass_value,
        min_pass_hat_k,
        pass_ok,
        (
            f"pass^{k} (pass^k)={_fmt(pass_value)} >= {min_pass_hat_k:.2f}"
            if pass_value is not None
            else f"pass^{k} (pass^k) unavailable"
        ),
        ">=",
    )
    cov_value = cand_summary.task_coverage_k
    cov_ok = cov_value is not None and cov_value >= min_coverage
    add_check(
        "task_coverage",
        cov_value,
        min_coverage,
        cov_ok,
        (
            f"coverage={_fmt(cov_value)} >= {min_coverage:.2f}"
            if cov_value is not None
            else "coverage unavailable"
        ),
        ">=",
    )
    grad_value = cand_summary.gradable_rate
    grad_ok = grad_value is not None and grad_value >= min_gradable_coverage
    add_check(
        "gradable_coverage",
        grad_value,
        min_gradable_coverage,
        grad_ok,
        (
            f"gradable_rate={_fmt(grad_value)} >= {min_gradable_coverage:.2f}"
            if grad_value is not None
            else "gradable coverage unavailable"
        ),
        ">=",
    )
    cost_value = cand_summary.cost_per_solved
    cost_ok = cost_value is not None and cost_value <= max_cost_per_solved
    add_check(
        "cost_per_solved",
        cost_value,
        max_cost_per_solved,
        cost_ok,
        (
            f"cost/solved={_fmt(cost_value)} <= {max_cost_per_solved:.4f}"
            if cost_value is not None
            else "cost/solved UNCOMPUTABLE: missing cost on non-empty cohort"
        ),
        "<=",
    )
    guard_value = cand_summary.guardrail_violations
    guard_ok = guard_value <= max_guardrail_violations
    add_check(
        "guardrail_violations",
        guard_value,
        max_guardrail_violations,
        guard_ok,
        f"guardrail violations={guard_value} <= {max_guardrail_violations}",
        "<=",
    )
    regression_pp: float | None = None
    if baseline_data is not None:
        base_summary = summarize_bundle(
            baseline_data,
            k=k,
            cohort_task_ids=cohort,
            total_tasks=expected_total,
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
        )
        regression_pp = _regression_pp(base_summary, cand_summary)
        if regression_pp is None:
            add_check(
                "baseline_regression_pp",
                None,
                max_regression_pp,
                False,
                "no computable metric for baseline regression diff",
                "<=",
            )
        else:
            add_check(
                "baseline_regression_pp",
                regression_pp,
                max_regression_pp,
                regression_pp <= max_regression_pp,
                f"regression={regression_pp:.2f}pp <= {max_regression_pp:.2f}pp",
                "<=",
            )
    if max_p95_latency_ms is not None:
        p95_ms, valid_n, total_n = compute_p95_latency_ms(cand_data.records)
        if p95_ms is None:
            add_check(
                "p95_latency_ms",
                None,
                max_p95_latency_ms,
                False,
                f"p95_latency_ms unavailable (valid_latency_trials=0/{total_n})",
                "<=",
            )
        else:
            add_check(
                "p95_latency_ms",
                p95_ms,
                max_p95_latency_ms,
                p95_ms <= max_p95_latency_ms,
                f"p95_latency_ms={p95_ms:.2f} <= {max_p95_latency_ms:.2f} "
                f"(valid_latency_trials={valid_n}/{total_n})",
                "<=",
            )
    passed = all(item["status"] == "pass" for item in checks)
    failures = [item for item in checks if item["status"] != "pass"]
    payload = {
        "status": "pass" if passed else "fail",
        "k": k,
        "checks": checks,
        "candidate": summary_as_dict(cand_summary),
        "regression_pp": regression_pp,
        "thresholds": {
            "min_pass_hat_k": min_pass_hat_k,
            "min_coverage": min_coverage,
            "min_gradable_coverage": min_gradable_coverage,
            "max_regression_pp": max_regression_pp,
            "max_cost_per_solved": max_cost_per_solved,
            "max_guardrail_violations": max_guardrail_violations,
            "max_p95_latency_ms": max_p95_latency_ms,
        },
    }
    if markdown or pr_out_path is not None:
        md_text = render_gate_markdown(payload, _fmt)
        if cohort_diff is not None:
            md_lines = md_text.splitlines()
            append_bundle_pr_attribution(md_lines, cohort_diff)
            md_text = "\n".join(md_lines)
        if pr_out_path is not None:
            write_pr_comment_file(pr_out_path, f"{PR_COMMENT_MARKER}\n{md_text}")
        if markdown:
            typer.echo(md_text)
    else:
        console.print(render_gate_table(payload, _fmt))
        typer.echo("GATE PASS" if passed else "GATE FAIL")
        if failures:
            typer.echo("gate_failure: " + "; ".join(i["detail"] for i in failures), err=True)
    if markdown and failures:
        typer.echo("gate_failure: " + "; ".join(i["detail"] for i in failures), err=True)
    return 0 if passed else 1
