"""Payload assembly mixin for :class:`ReportPayloadBuilder`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from agent_eval_workbench.bundle.normalize import (
    DEFAULT_TITLE,
    SCHEMA_VERSION,
    _as_float,
    _as_int,
    _build_cross_tab,
    _legacy_eval_passed,
    _normalize_milestone_dag,
    _normalize_suite,
    _normalize_who_and_when,
    _sanitize_function_arguments,
    evaluation_labels_explicitly_null,
    resolve_evaluation_labels,
)
from agent_eval_workbench.metrics.stability import (
    TERMINAL_ACCEPTED_STATUSES,
    TrialOutcome,
    compute_stability_metrics,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_CURVE_MAX_K = 5
_TRIAL_STATUSES = frozenset(TERMINAL_ACCEPTED_STATUSES) | frozenset(
    {"infra_error", "simulator_fault", "not_applicable"}
)


class _AssemblyMixin:
    # -------------------------------------------------------------------- build
    def build(self, *, redactor: SecretRedactor | None = None) -> dict[str, Any]:
        active = redactor or SecretRedactor()
        payload = self._build_payload()
        redacted = active.redact_obj(payload)
        redacted = _sanitize_function_arguments(redacted, active)
        redacted["title"] = active.redact_text(str(redacted.get("title") or DEFAULT_TITLE))
        serialized = canonical_json(redacted)
        active.assert_no_secrets(serialized, context="report payload")
        return redacted

    def _build_payload(self) -> dict[str, Any]:
        trajectories = [self._trajectories[tid] for tid in self._trajectory_order]

        eval_by_trace: dict[str, dict[str, Any]] = {}
        for record in self._evaluations:
            trace_id = str(record.get("source_trace_id") or "")
            clean = {k: v for k, v in record.items() if k != "_context"}
            eval_by_trace[trace_id] = clean
        cost_by_trace: dict[str, dict[str, Any]] = {}
        for record in self._costs:
            trace_id = str(record.get("source_trace_id") or "")
            clean = {k: v for k, v in record.items() if k != "_context"}
            cost_by_trace[trace_id] = clean
        attribution_by_trace: dict[str, dict[str, Any]] = {}
        for record in self._attributions:
            trace_id = str(record.get("source_trace_id") or "")
            clean = {k: v for k, v in record.items() if k != "_context"}
            attribution_by_trace[trace_id] = clean

        for trace in trajectories:
            trace_id = trace["trace_id"]
            if trace_id in eval_by_trace:
                trace["evaluation"] = eval_by_trace[trace_id]
                evaluation = trace["evaluation"]
                if (
                    trace.get("state_diff") is None
                    and evaluation.get("terminal_state_diff") is not None
                ):
                    trace["state_diff"] = evaluation["terminal_state_diff"]
                if not trace["milestone_dag"]["nodes"]:
                    rubric = evaluation.get("rubric_results")
                    if isinstance(evaluation.get("milestone_dag"), Mapping):
                        trace["milestone_dag"] = _normalize_milestone_dag(
                            evaluation["milestone_dag"]
                        )
                    elif isinstance(rubric, list) and rubric:
                        trace["milestone_dag"] = _normalize_milestone_dag(rubric)
            if trace_id in cost_by_trace:
                trace["cost"] = cost_by_trace[trace_id]
            if trace_id in attribution_by_trace:
                attribution = attribution_by_trace[trace_id]
                trace["attribution"] = attribution
                if trace.get("first_faulty_step") is None:
                    trace["first_faulty_step"] = attribution.get("first_faulty_step")
                if trace.get("faulty_actor_id") is None:
                    trace["faulty_actor_id"] = attribution.get("faulty_actor_id")
                if trace.get("root_cause_category") is None:
                    trace["root_cause_category"] = attribution.get("category")
                if trace.get("terminal_symptom") is None:
                    trace["terminal_symptom"] = attribution.get("terminal_symptom")
            elif trace.get("root_cause_category") is None:
                trace["root_cause_category"] = None

        # Normalize calibration records and enrich attribution records with trace context.
        calibrations = self._normalize_calibrations()
        attribution_records = self._build_attribution_records(trajectories)
        metrics_rows = self._build_metrics_rows(trajectories, calibrations)
        models = self._build_models(metrics_rows, trajectories)
        suite_split = {"base": 0, "stress": 0}
        for trace in trajectories:
            suite = trace.get("suite")
            if suite == "stress":
                suite_split["stress"] += 1
            else:
                suite_split["base"] += 1
        replays = self._finalize_replays(trajectories)
        comparability = self._build_comparability(trajectories, metrics_rows, calibrations, replays)

        attribution = {
            "records": attribution_records,
            "cross_tab": _build_cross_tab(attribution_records),
            "categories": sorted({r["category"] for r in attribution_records}),
            "symptoms": sorted({r["terminal_symptom"] for r in attribution_records}),
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "title": self.title,
            "comparability": comparability,
            "models": models,
            "metrics": metrics_rows,
            "suite_split": suite_split,
            "calibration": {
                "records": [
                    {key: value for key, value in record.items() if key != "_context"}
                    for record in calibrations
                ]
            },
            "attribution": attribution,
            "who_and_when": _normalize_who_and_when(self._who_and_when_raw),
            "trajectories": trajectories,
            "replays": replays,
        }

    def _normalize_calibrations(self) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for record in self._calibrations:
            clean = {k: v for k, v in record.items() if k != "_context"}
            clean["_context"] = record.get("_context") or {}
            normalized.append(clean)
        return normalized

    def _build_attribution_records(
        self, trajectories: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        trace_index = {trace["trace_id"]: trace for trace in trajectories}
        records: list[dict[str, Any]] = []
        for record in self._attributions:
            clean = {k: v for k, v in record.items() if k != "_context"}
            trace = trace_index.get(record.get("source_trace_id") or "")
            ctx = dict(record.get("_context") or {})
            if trace is not None:
                clean["task_id"] = trace.get("task_id")
                clean["model"] = trace.get("model")
                clean["domain"] = trace.get("domain")
                clean["suite"] = trace.get("suite")
                clean["status"] = trace.get("status")
            else:
                clean["task_id"] = clean.get("task_id") or clean.get("trace_id")
                clean["model"] = clean.get("model") or ctx.get("model") or "unknown"
                clean["domain"] = clean.get("domain") or ctx.get("domain") or "unknown"
                clean["suite"] = _normalize_suite(clean.get("suite") or ctx.get("suite"))
                clean["status"] = clean.get("status") or "unknown"
            records.append(clean)
        return records

    def _build_metrics_rows(
        self,
        trajectories: list[dict[str, Any]],
        calibrations: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        cells: dict[tuple[str, str, str], dict[str, Any]] = {}

        def new_cell(model: str, domain: str, suite: str) -> dict[str, Any]:
            return {
                "model": model,
                "domain": domain,
                "suite": suite,
                "pass_at_1": None,
                "pass_at_k": None,
                "pass_pow_k": None,
                "k": None,
                "n_trajectories": 0,
                "n_tasks": 0,
                "n_pass": 0,
                "progress_score": None,
                "efficiency_score": None,
                "rg_calibrated_rate": None,
                "rg_ci_lower": None,
                "rg_ci_upper": None,
                "raw_cps": None,
                "calibrated_est_cps": None,
                "wasted_spend_pct": None,
                "cost_per_run": None,
                "infra_error_rate": None,
                "simulator_fault_rate": None,
                "ci_lower": None,
                "ci_upper": None,
                "stability_curve": [],
                "_pass_values": [],
                "_progress": [],
                "_efficiency": [],
                "_raw_cps": [],
                "_cal_cps": [],
                "_wasted": [],
                "_cost_per_run": [],
            }

        seen_trials: set[tuple[str, str, int]] = set()
        for trace in trajectories:
            key = (trace["model"], trace["domain"], trace["suite"])
            trial_key = (
                str(trace.get("model") or "unknown"),
                str(trace.get("task_id") or ""),
                _as_int(trace.get("trial_index")) or 0,
            )
            if trial_key in seen_trials:
                raise ValueError(
                    "duplicate trial identity in report: "
                    f"model={trial_key[0]!r}, task_id={trial_key[1]!r}, "
                    f"trial_index={trial_key[2]}"
                )
            seen_trials.add(trial_key)
            cell = cells.setdefault(key, new_cell(*key))
            cell["n_trajectories"] += 1
            evaluation = trace.get("evaluation") or {}
            pass_value = _pass_value(evaluation)
            if pass_value is not None:
                cell["_pass_values"].append(pass_value)
                cell["n_pass"] += pass_value
            progress = _as_float(evaluation.get("progress_score"))
            if progress is not None:
                cell["_progress"].append(progress)
            efficiency = _as_float(evaluation.get("efficiency_score"))
            if efficiency is not None:
                cell["_efficiency"].append(efficiency)
            cell["_outcomes"] = cell.get("_outcomes", [])
            cell["_outcomes"].append(_trial_outcome(trace, evaluation, pass_value))
            cost = trace.get("cost") or {}
            for field, bucket in (
                ("raw_cps", "_raw_cps"),
                ("calibrated_est_cps", "_cal_cps"),
                ("wasted_spend_pct", "_wasted"),
                ("cost_per_run", "_cost_per_run"),
            ):
                value = _as_float(cost.get(field))
                if value is not None:
                    cell[bucket].append(value)
            if not cost and trace.get("runtime_cost_snapshot"):
                runtime_cost = trace["runtime_cost_snapshot"]
                agent_cost = _as_float(runtime_cost.get("agent_cost_usd"))
                if agent_cost is not None:
                    cell["_cost_per_run"].append(agent_cost)
            if trace.get("status") == "infra_error":
                cell["_infra"] = cell.get("_infra", 0) + 1
            if trace.get("status") == "simulator_fault":
                cell["_sim"] = cell.get("_sim", 0) + 1
            cell["_tasks"] = cell.get("_tasks", [])
            cell["_tasks"].append((trace.get("task_id"), pass_value))

        for cell in cells.values():
            values = cell.pop("_pass_values")
            if values:
                cell["pass_at_1"] = sum(values) / len(values)
                cell["n_pass"] = int(sum(values))
                cell["pass_at_k"] = cell["pass_at_1"]
                cell["pass_pow_k"] = cell["pass_at_1"]
                cell["k"] = 1
            cell["n_tasks"] = len({task_id for task_id, _ in cell.get("_tasks", [])})
            cell.pop("_tasks", None)
            progress_values = cell.pop("_progress")
            if progress_values:
                cell["progress_score"] = math.fsum(progress_values) / len(progress_values)
            outcomes = cell.pop("_outcomes", [])
            cell["stability_curve"] = _build_stability_curve(outcomes)
            means = (
                ("_efficiency", "efficiency_score"),
                ("_raw_cps", "raw_cps"),
                ("_cal_cps", "calibrated_est_cps"),
                ("_wasted", "wasted_spend_pct"),
                ("_cost_per_run", "cost_per_run"),
            )
            for bucket, field in means:
                bucket_values = cell.pop(bucket)
                if bucket_values:
                    cell[field] = math.fsum(bucket_values) / len(bucket_values)
            total = cell["n_trajectories"]
            if total:
                if cell.get("_infra") is not None:
                    cell["infra_error_rate"] = cell["_infra"] / total
                if cell.get("_sim") is not None:
                    cell["simulator_fault_rate"] = cell["_sim"] / total
            cell.pop("_infra", None)
            cell.pop("_sim", None)

        # Apply provided metrics records.
        for record in self._metrics:
            data = {k: v for k, v in record.items() if k != "_context"}
            ctx = {k: v for k, v in (record.get("_context") or {}).items() if v is not None}
            targets = _select_targets(cells, ctx, create=True)
            for cell in targets:
                _apply_metrics_record(cell, data)

        # Apply calibration RG values to matrix cells.
        context_free = [
            cal
            for cal in calibrations
            if not any((cal.get("_context") or {}).get(k) for k in ("model", "domain", "suite"))
        ]
        for cal in calibrations:
            cal_ctx = {k: v for k, v in (cal.get("_context") or {}).items() if v is not None}
            targets = _select_targets(cells, cal_ctx, create=False)
            if not targets and cal in context_free:
                targets = list(cells.values())
            for cell in targets:
                debiased = cal.get("debiased") or {}
                rate = debiased.get("rg_debiased_prevalence")
                cell["rg_calibrated_rate"] = rate
                cell["rg_ci_lower"] = debiased.get("ci_lower")
                cell["rg_ci_upper"] = debiased.get("ci_upper") or debiased.get("ci_upper")

        rows = [cells[key] for key in sorted(cells.keys())]
        return rows

    def _build_models(
        self, metrics_rows: list[dict[str, Any]], trajectories: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        index: dict[str, dict[str, Any]] = {}
        for row in metrics_rows:
            model = str(row.get("model") or "unknown")
            entry = index.setdefault(
                model, {"id": model, "label": model, "domains": set(), "suites": set()}
            )
            if row.get("domain"):
                entry["domains"].add(str(row["domain"]))
            if row.get("suite"):
                entry["suites"].add(str(row["suite"]))
        for trace in trajectories:
            model = str(trace.get("model") or "unknown")
            entry = index.setdefault(
                model, {"id": model, "label": model, "domains": set(), "suites": set()}
            )
            if trace.get("domain"):
                entry["domains"].add(str(trace["domain"]))
            if trace.get("suite"):
                entry["suites"].add(str(trace["suite"]))
        return [
            {
                "id": entry["id"],
                "label": entry["label"],
                "domains": sorted(entry["domains"]),
                "suites": sorted(entry["suites"]),
            }
            for _, entry in sorted(index.items())
        ]

    def _finalize_replays(self, trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
        trace_index = {trace["trace_id"]: trace for trace in trajectories}
        finalized: list[dict[str, Any]] = []
        for record in self._replays:
            control = dict(record.get("control") or {})
            treatment = dict(record.get("treatment") or {})
            source = trace_index.get(record.get("source_trace_id") or "")
            if source is not None and not control.get("steps"):
                control["trace_id"] = control.get("trace_id") or source["trace_id"]
                control["steps"] = source.get("steps", [])
                control["model"] = source.get("model")
                control["domain"] = source.get("domain")
            replay_trace = trace_index.get(treatment.get("trace_id") or "")
            if replay_trace is not None and not treatment.get("steps"):
                treatment["steps"] = replay_trace.get("steps", [])
                treatment["model"] = replay_trace.get("model")
                treatment["domain"] = replay_trace.get("domain")
            entry = dict(record)
            entry["control"] = control
            entry["treatment"] = treatment
            if source is not None:
                entry["model"] = source.get("model")
                entry["domain"] = source.get("domain")
                entry["suite"] = source.get("suite")
            finalized.append(entry)
        return finalized

    def _build_comparability(
        self,
        trajectories: list[dict[str, Any]],
        metrics_rows: list[dict[str, Any]],
        calibrations: list[dict[str, Any]],
        replays: list[dict[str, Any]],
    ) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        for check in self._explicit_checks:
            checks.append(check)
        checks.append(
            {
                "id": "cohort_present",
                "label": "Cohort populated",
                "status": "pass" if trajectories else "warn",
                "detail": f"{len(trajectories)} trajectories",
            }
        )
        domains = sorted({t["domain"] for t in trajectories})
        if trajectories:
            models = sorted({t["model"] for t in trajectories})
            checks.append(
                {
                    "id": "model_domain_grid",
                    "label": "Model x domain coverage",
                    "status": "pass",
                    "detail": (
                        f"{len(models)} models x {len(domains)} domains ({', '.join(domains)})"
                    ),
                }
            )
        fingerprints = {
            t.get("execution_fingerprint") for t in trajectories if t.get("execution_fingerprint")
        }
        if len(fingerprints) <= 1:
            checks.append(
                {
                    "id": "execution_fingerprint",
                    "label": "Execution fingerprint consistency",
                    "status": "pass" if fingerprints else "info",
                    "detail": "uniform" if fingerprints else "not recorded",
                }
            )
        else:
            checks.append(
                {
                    "id": "execution_fingerprint",
                    "label": "Execution fingerprint consistency",
                    "status": "warn",
                    "detail": f"{len(fingerprints)} distinct execution fingerprints",
                }
            )
        pricing_versions = {
            str((t.get("cost") or {}).get("pricing_version"))
            for t in trajectories
            if (t.get("cost") or {}).get("pricing_version")
        }
        if len(pricing_versions) > 1:
            checks.append(
                {
                    "id": "pricing_version",
                    "label": "Pricing version consistency",
                    "status": "warn",
                    "detail": f"{len(pricing_versions)} pricing versions across cohort",
                }
            )
        else:
            checks.append(
                {
                    "id": "pricing_version",
                    "label": "Pricing version consistency",
                    "status": "pass" if pricing_versions else "info",
                    "detail": ", ".join(sorted(pricing_versions))
                    if pricing_versions
                    else "not recorded",
                }
            )
        base_count = sum(1 for t in trajectories if t.get("suite") == "base")
        stress_count = sum(1 for t in trajectories if t.get("suite") == "stress")
        checks.append(
            {
                "id": "suite_split",
                "label": "Base / stress suite split",
                "status": "pass" if base_count and stress_count else "info",
                "detail": f"base={base_count}, stress={stress_count}",
            }
        )
        checks.append(
            {
                "id": "judge_calibration",
                "label": "Judge calibration evidence",
                "status": "pass" if calibrations else "warn",
                "detail": (
                    f"{len(calibrations)} calibration record(s)"
                    if calibrations
                    else "no calibration supplied"
                ),
            }
        )
        checks.append(
            {
                "id": "metric_rows",
                "label": "Metric matrix cells",
                "status": "pass" if metrics_rows else "warn",
                "detail": f"{len(metrics_rows)} model x domain x suite cells",
            }
        )
        if replays:
            checks.append(
                {
                    "id": "counterfactual_replays",
                    "label": "Counterfactual replay coverage",
                    "status": "pass",
                    "detail": f"{len(replays)} replay record(s)",
                }
            )
        checks.append(
            {
                "id": "secret_redaction",
                "label": "Secret redaction gate",
                "status": "pass",
                "detail": "payload redacted prior to canonical JSON serialization",
            }
        )
        statuses = {c["status"] for c in checks}
        overall = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
        return {"status": overall, "checks": checks}


# --------------------------------------------------------------------- helpers


def _trial_outcome(
    trace: Mapping[str, Any], evaluation: Mapping[str, Any], pass_value: int | None
) -> dict[str, Any]:
    raw_verdict = evaluation.get("verdict")
    lowered = raw_verdict.strip().lower() if isinstance(raw_verdict, str) else ""
    if lowered in ("pass", "fail", "ungradable"):
        verdict: str | None = lowered
    elif pass_value == 1:
        verdict = "pass"
    elif pass_value == 0:
        verdict = "fail"
    else:
        verdict = None
    if evaluation_labels_explicitly_null(evaluation):
        verdict = "ungradable"
    status = str(trace.get("status") or "completed")
    if status not in _TRIAL_STATUSES:
        status = "completed"
    benchmark_passed, workbench_passed = resolve_evaluation_labels(
        evaluation, _legacy_eval_passed(evaluation)
    )
    source_raw = evaluation.get("score_label_source")
    source = source_raw.strip().lower() if isinstance(source_raw, str) else None
    if source not in ("benchmark_passed", "workbench_passed"):
        source = "benchmark_passed"
    return {
        "task_id": str(trace.get("task_id") or trace.get("trace_id") or "unknown"),
        "trial_index": _as_int(trace.get("trial_index")) or 0,
        "domain": str(trace.get("domain") or "default"),
        "status": status,
        "verdict": verdict,
        "score_label_source": source,
        "benchmark_passed": benchmark_passed,
        "workbench_passed": workbench_passed,
    }


def _build_stability_curve(raw_outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outcomes: list[TrialOutcome] = []
    seen: set[tuple[str, int]] = set()
    for raw in raw_outcomes:
        task_id = str(raw["task_id"])
        index = _as_int(raw.get("trial_index")) or 0
        identity = (task_id, index)
        if identity in seen:
            raise ValueError(
                "duplicate trial identity in stability curve: "
                f"task_id={task_id!r}, trial_index={index}"
            )
        seen.add(identity)
        outcomes.append(
            TrialOutcome.model_validate({**raw, "task_id": task_id, "trial_index": index})
        )
    task_ids = sorted({outcome.task_id for outcome in outcomes})
    points: list[dict[str, Any]] = []
    for k in range(1, _CURVE_MAX_K + 1):
        pass_at: float | None = None
        pass_pow: float | None = None
        if outcomes:
            result = compute_stability_metrics(
                outcomes,
                k=k,
                cohort_mode="fixed_cohort",
                k_max=k,
                frozen_task_ids=task_ids,
                total_tasks=len(task_ids),
                bootstrap_samples=0,
            )
            pass_at = result.pass_at_k
            pass_pow = result.pass_pow_k
        points.append({"k": k, "pass_at_k": pass_at, "pass_pow_k": pass_pow})
    return points


def _pass_value(evaluation: Mapping[str, Any]) -> int | None:
    if not evaluation:
        return None
    benchmark_passed, _workbench_passed = resolve_evaluation_labels(
        evaluation, _legacy_eval_passed(evaluation)
    )
    if benchmark_passed is None:
        return None
    return 1 if benchmark_passed else 0


def _select_targets(
    cells: dict[tuple[str, str, str], dict[str, Any]],
    ctx: Mapping[str, Any],
    *,
    create: bool,
) -> list[dict[str, Any]]:
    active = {
        key: value
        for key, value in ctx.items()
        if value is not None and key in ("model", "domain", "suite")
    }
    if active:
        matches = [
            cell
            for key, cell in cells.items()
            if all(
                (key[0] if k == "model" else key[1] if k == "domain" else key[2]) == str(v)
                for k, v in active.items()
            )
        ]
        if matches:
            return matches
        if len(cells) == 1 and len(active) >= 1:
            return list(cells.values())
        if create:
            model = str(active.get("model") or "all")
            domain = str(active.get("domain") or "all")
            suite = _normalize_suite(active.get("suite"))
            cell = cells.setdefault(
                (model, domain, suite),
                {
                    "model": model,
                    "domain": domain,
                    "suite": suite,
                    "pass_at_1": None,
                    "pass_at_k": None,
                    "pass_pow_k": None,
                    "k": None,
                    "n_trajectories": 0,
                    "n_tasks": 0,
                    "n_pass": 0,
                    "progress_score": None,
                    "efficiency_score": None,
                    "rg_calibrated_rate": None,
                    "rg_ci_lower": None,
                    "rg_ci_upper": None,
                    "raw_cps": None,
                    "calibrated_est_cps": None,
                    "wasted_spend_pct": None,
                    "cost_per_run": None,
                    "infra_error_rate": None,
                    "simulator_fault_rate": None,
                    "ci_lower": None,
                    "ci_upper": None,
                    "stability_curve": [],
                },
            )
            return [cell]
        return []
    if len(cells) == 1:
        return list(cells.values())
    if create and not cells:
        cell = {
            "model": "all",
            "domain": "all",
            "suite": "base",
            "pass_at_1": None,
            "pass_at_k": None,
            "pass_pow_k": None,
            "k": None,
            "n_trajectories": 0,
            "n_tasks": 0,
            "n_pass": 0,
            "progress_score": None,
            "efficiency_score": None,
            "rg_calibrated_rate": None,
            "rg_ci_lower": None,
            "rg_ci_upper": None,
            "raw_cps": None,
            "calibrated_est_cps": None,
            "wasted_spend_pct": None,
            "cost_per_run": None,
            "infra_error_rate": None,
            "simulator_fault_rate": None,
            "ci_lower": None,
            "ci_upper": None,
            "stability_curve": [],
        }
        cells[("all", "all", "base")] = cell
        return [cell]
    return []


def _apply_metrics_record(cell: dict[str, Any], data: Mapping[str, Any]) -> None:
    direct = {
        "pass_at_1": "pass_at_1",
        "pass_at_k": "pass_at_k",
        "pass_pow_k": "pass_pow_k",
        "progress_score": "progress_score",
        "efficiency_score": "efficiency_score",
        "raw_cps": "raw_cps",
        "calibrated_est_cps": "calibrated_est_cps",
        "wasted_spend_pct": "wasted_spend_pct",
        "cost_per_run": "cost_per_run",
        "infra_error_rate": "infra_error_rate",
        "simulator_fault_rate": "simulator_fault_rate",
        "ci_lower": "ci_lower",
        "ci_upper": "ci_upper",
    }
    for source, target in direct.items():
        value = _as_float(data.get(source))
        if value is not None:
            cell[target] = value
    k = _as_int(data.get("k"))
    if k is not None:
        cell["k"] = k
    coverage = _as_float(data.get("task_coverage_k") or data.get("coverage"))
    if coverage is not None:
        cell["task_coverage_k"] = coverage
    gradable = _as_float(data.get("gradable_rate"))
    if gradable is not None:
        cell["gradable_rate"] = gradable
    ungradable = _as_float(data.get("ungradable_rate"))
    if ungradable is not None:
        cell["ungradable_rate"] = ungradable
    if cell.get("pass_at_1") is None:
        fallback = _as_float(data.get("pass_at_k"))
        if fallback is not None:
            cell["pass_at_1"] = fallback
