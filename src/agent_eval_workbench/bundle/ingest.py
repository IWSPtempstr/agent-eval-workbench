"""Record ingestion mixin for :class:`ReportPayloadBuilder`."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from agent_eval_workbench.bundle.normalize import (
    _as_dict,
    _as_float,
    _as_int,
    _as_list,
    _derive_context,
    _jsonable,
    _normalize_checks,
    _normalize_milestone_dag,
    _normalize_steps,
    _normalize_suite,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import (
    AttributionResult,
    CalibrationResult,
    CostResult,
    EvaluationResult,
    MetricsResult,
    ReplayRun,
)
from agent_eval_workbench.schemas.trajectory import EvalBundle, TrajectoryIR

if TYPE_CHECKING:
    from agent_eval_workbench.bundle.builder import ReportPayloadBuilder


def _record_key(record: Mapping[str, Any]) -> str:
    clean = {key: value for key, value in record.items() if key != "_context"}
    try:
        return canonical_json(clean)
    except (TypeError, ValueError):
        return repr(clean)


_BUNDLE_TRAJECTORY_KEYS = ("trajectories", "traces", "trajectory_irs")
_COLLECTION_KEYS = {
    "runs": "runs",
    "evaluations": "eval",
    "evaluation_results": "eval",
    "eval_results": "eval",
    "costs": "cost",
    "cost_results": "cost",
    "cost_records": "cost",
    "attributions": "attribution",
    "attribution_results": "attribution",
    "metrics": "metrics",
    "metrics_results": "metrics",
    "metric_records": "metrics",
    "replays": "replay",
    "replay_runs": "replay",
    "calibration": "calibration",
    "calibrations": "calibration",
    "who_and_when": "who_and_when",
    "comparability_checks": "checks",
}


class _IngestMixin:
    def _append_unique(self, records: list[dict[str, Any]], record: dict[str, Any]) -> None:
        key = _record_key(record)
        for existing in records:
            if _record_key(existing) == key:
                return
        records.append(record)

    # ------------------------------------------------------------------ public
    def add_runs(self, runs: Any, *, suite: str | None = None) -> ReportPayloadBuilder:
        self._add_runs(runs, fallback_suite=suite)
        return self

    def add_calibration(self, calibration: Any) -> ReportPayloadBuilder:
        self._add_calibration(calibration)
        return self

    def add_who_and_when(self, report: Any) -> ReportPayloadBuilder:
        self._who_and_when_raw = _jsonable(report)
        return self

    def add_comparability_checks(self, checks: Any) -> ReportPayloadBuilder:
        self._explicit_checks.extend(_normalize_checks(checks))
        return self

    # --------------------------------------------------------------- ingestion
    def _add_runs(
        self,
        runs: Any,
        *,
        fallback_suite: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        if runs is None:
            return
        if isinstance(runs, (str, Path)):
            path = Path(runs)
            if not path.is_file():
                raise FileNotFoundError(f"Report input file does not exist: {path}")
            parsed = json.loads(path.read_text(encoding="utf-8"))
            self._add_runs(parsed, fallback_suite=fallback_suite, context=context)
            return
        if isinstance(runs, EvalBundle):
            data = _as_dict(runs)
            ctx = _derive_context(data, fallback_suite)
            if context:
                ctx.update({k: v for k, v in context.items() if v is not None})
            self._add_bundle_data(data, ctx)
            return
        if isinstance(runs, TrajectoryIR):
            ctx = _derive_context(_as_dict(runs), fallback_suite)
            if context:
                ctx.update({k: v for k, v in context.items() if v is not None})
            self._register_trajectory(runs, ctx)
            return
        if isinstance(runs, EvaluationResult):
            self._add_evaluation(_as_dict(runs), context=context)
            return
        if isinstance(runs, CostResult):
            self._add_cost(_as_dict(runs), context=context)
            return
        if isinstance(runs, AttributionResult):
            self._add_attribution(_as_dict(runs), context=context)
            return
        if isinstance(runs, MetricsResult):
            self._add_metrics(_as_dict(runs), context=context)
            return
        if isinstance(runs, ReplayRun):
            self._add_replay(_as_dict(runs))
            return
        if isinstance(runs, CalibrationResult):
            self._add_calibration(_as_dict(runs))
            return
        if isinstance(runs, BaseModel):
            data = _as_dict(runs)
            if {"algorithm_generated", "hand_crafted", "overall"} <= data.keys():
                self._who_and_when_raw = data
                return
            if "control_runs" in data or "treatment_runs" in data:
                self._add_replay(data)
                return
            self._add_mapping(data, fallback_suite=fallback_suite, context=context)
            return
        if isinstance(runs, (list, tuple)):
            for item in runs:
                self._add_runs(item, fallback_suite=fallback_suite, context=context)
            return
        if isinstance(runs, Mapping):
            self._add_mapping(runs, fallback_suite=fallback_suite, context=context)
            return
        raise TypeError(f"Unsupported report run input type: {type(runs).__name__}")

    def _add_mapping(
        self,
        mapping: Mapping[str, Any],
        *,
        fallback_suite: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        data = _as_dict(mapping)
        ctx = _derive_context(data, fallback_suite)
        if context:
            for key in ("model", "domain", "suite"):
                if context.get(key) is not None and ctx.get(key) in (None, "base", "all"):
                    ctx[key] = context[key]

        # Replay runs and counterfactual reports may embed a trajectory; detect first.
        if (
            data.get("replay_mode") is not None
            or data.get("replay_trace_id") is not None
            or data.get("control_runs") is not None
            or data.get("treatment_runs") is not None
        ):
            self._add_replay(data)
            return

        # Bundle-like mappings with trajectories.
        if any(key in data for key in _BUNDLE_TRAJECTORY_KEYS):
            self._add_bundle_data(data, ctx)
            return

        # Base/stress suite split wrappers.
        if any(key in data for key in ("base", "stress")) and not (
            "trace_id" in data or "source_trace_id" in data or "steps" in data
        ):
            for key in ("base", "stress"):
                if key in data:
                    self._add_runs(
                        data[key],
                        fallback_suite=key,
                        context={**ctx, "suite": key},
                    )
            return

        # Generic collection wrappers.
        handled_collection = False
        for key, kind in _COLLECTION_KEYS.items():
            if key not in data:
                continue
            if key in _BUNDLE_TRAJECTORY_KEYS:
                continue
            if kind == "checks":
                self.add_comparability_checks(data[key])
            elif kind == "who_and_when":
                self._who_and_when_raw = _jsonable(data[key])
            elif kind == "calibration":
                self._add_calibration(data[key])
            elif kind == "eval":
                for item in _as_list(data[key]):
                    self._add_evaluation(item, context=ctx)
            elif kind == "cost":
                for item in _as_list(data[key]):
                    self._add_cost(item, context=ctx)
            elif kind == "attribution":
                for item in _as_list(data[key]):
                    self._add_attribution(item, context=ctx)
            elif kind == "metrics":
                for item in _as_list(data[key]):
                    self._add_metrics(item, context=ctx)
            elif kind == "replay":
                for item in _as_list(data[key]):
                    self._add_replay(_as_dict(item))
            elif kind == "runs":
                self._add_runs(
                    data[key],
                    fallback_suite=ctx.get("suite"),
                    context=ctx,
                )
            handled_collection = True
        if handled_collection:
            return

        # Wrapper around a single trajectory with sibling derived records.
        for traj_key in ("trajectory", "trajectory_ir", "trace"):
            if traj_key in data and isinstance(data[traj_key], (Mapping, BaseModel)):
                self._add_single_trajectory_entry(data[traj_key], ctx)
                for key in (
                    "evaluation",
                    "evaluation_result",
                    "cost",
                    "cost_result",
                    "attribution",
                    "attribution_result",
                    "milestone_dag",
                    "state_diff",
                    "comparability_checks",
                ):
                    if key in data and data[key] is not None:
                        if key in ("evaluation", "evaluation_result"):
                            self._add_evaluation(data[key], context=ctx)
                        elif key in ("cost", "cost_result"):
                            self._add_cost(data[key], context=ctx)
                        elif key in ("attribution", "attribution_result"):
                            self._add_attribution(data[key], context=ctx)
                        elif key == "milestone_dag":
                            trace_id = str(_as_dict(data[traj_key]).get("trace_id") or "")
                            if trace_id in self._trajectories:
                                self._trajectories[trace_id]["milestone_dag"] = (
                                    _normalize_milestone_dag(data[key])
                                )
                        elif key == "state_diff":
                            trace_id = str(_as_dict(data[traj_key]).get("trace_id") or "")
                            if trace_id in self._trajectories:
                                self._trajectories[trace_id]["state_diff"] = data[key]
                        elif key == "comparability_checks":
                            self.add_comparability_checks(data[key])
                return

        # Single derived record wrappers produced by CLI document expansion.
        has_trajectory_marker = any(
            key in data for key in ("trace_id", "source_trace_id", "steps", "agent_meta")
        )
        if not has_trajectory_marker:
            for key, kind in (
                ("evaluation", "eval"),
                ("evaluation_result", "eval"),
                ("cost", "cost"),
                ("cost_result", "cost"),
                ("attribution", "attribution"),
                ("attribution_result", "attribution"),
            ):
                if key in data and data[key] is not None:
                    self._add_collection(kind, data[key], ctx)
                    return

        # Single records.
        if "trace_id" in data and (
            "steps" in data or "agent_meta" in data or "capabilities" in data
        ):
            self._add_single_trajectory_entry(data, ctx)
            return
        if "source_trace_id" in data or "trace_id" in data:
            if any(
                key in data
                for key in (
                    "evaluator_version",
                    "verdict",
                    "benchmark_passed",
                    "workbench_passed",
                    "eval_id",
                    "judge_model_id",
                )
            ):
                self._add_evaluation(data, context=ctx)
                return
            if any(
                key in data
                for key in (
                    "pricing_version",
                    "execution_cost_usd",
                    "raw_cps",
                    "calibrated_est_cps",
                    "total_billed_spend",
                    "wasted_spend_pct",
                    "cost_per_run",
                )
            ):
                self._add_cost(data, context=ctx)
                return
            if any(
                key in data
                for key in (
                    "root_cause_candidates",
                    "first_faulty_step",
                    "verification_status",
                    "primary_mast_code",
                    "terminal_symptom",
                    "faulty_actor_id",
                )
            ):
                self._add_attribution(data, context=ctx)
                return
        if any(
            key in data
            for key in (
                "calibration_dataset_id",
                "raw_judge_confusion_matrix",
                "hybrid_judge_confusion_matrix",
                "confusion_matrix",
                "theta_rg",
                "rg_params",
                "judge_version",
            )
        ):
            self._add_calibration(data)
            return
        if any(
            key in data
            for key in (
                "cohort_id",
                "pass_at_k",
                "pass_pow_k",
                "pass_hat_k",
                "pass_k",
                "task_coverage_k",
                "cps_status",
                "gradable_rate",
            )
        ):
            self._add_metrics(data, context=ctx)
            return
        if any(
            key in data
            for key in (
                "algorithm_generated",
                "hand_crafted",
                "step_at_1",
                "step_at_3",
                "who_accuracy",
            )
        ):
            self._who_and_when_raw = data
            return
        if "trace_id" in data:
            self._add_single_trajectory_entry(data, ctx)
            return
        raise TypeError("Unrecognized report run mapping")

    def _add_bundle_data(self, data: Mapping[str, Any], ctx: Mapping[str, Any]) -> None:
        execution_meta = data.get("execution_metadata")
        if not isinstance(execution_meta, Mapping):
            execution_meta = {}
        suite_by_trace = execution_meta.get("suite_by_trace")
        task_suites = execution_meta.get("task_suites")
        task_metadata = execution_meta.get("task_metadata")
        for key in _BUNDLE_TRAJECTORY_KEYS:
            if key in data:
                for item in _as_list(data.get(key)):
                    item_ctx = dict(ctx)
                    if isinstance(item, Mapping):
                        trace_id = item.get("trace_id")
                        task_id = item.get("task_id") or item.get("taskId")
                        suite = item.get("suite") or item.get("suite_type")
                        if suite is None and isinstance(suite_by_trace, Mapping):
                            suite = suite_by_trace.get(trace_id)
                        if suite is None and isinstance(task_suites, Mapping):
                            suite = task_suites.get(task_id)
                        if suite is None and isinstance(task_metadata, Mapping):
                            meta = task_metadata.get(task_id)
                            if isinstance(meta, Mapping):
                                suite = meta.get("suite_type") or meta.get("suite")
                        if suite is not None:
                            item_ctx["suite"] = _normalize_suite(suite)
                    self._add_single_trajectory_entry(item, item_ctx)
                break
        sources: list[Mapping[str, Any]] = [data]
        execution = data.get("execution_metadata")
        if isinstance(execution, Mapping):
            sources.append(execution)
            for nested in ("derived", "derived_records", "records"):
                nested_data = execution.get(nested)
                if isinstance(nested_data, Mapping):
                    sources.append(nested_data)
        for source in sources:
            for key, kind in _COLLECTION_KEYS.items():
                if key in _BUNDLE_TRAJECTORY_KEYS:
                    continue
                if key in source and source[key] is not None:
                    self._add_collection(kind, source[key], ctx)
            for key, kind in (
                ("evaluation", "eval"),
                ("evaluation_result", "eval"),
                ("cost", "cost"),
                ("cost_result", "cost"),
                ("attribution", "attribution"),
                ("attribution_result", "attribution"),
            ):
                if key in source and source[key] is not None:
                    self._add_collection(kind, source[key], ctx)

    def _add_collection(self, kind: str, value: Any, ctx: Mapping[str, Any]) -> None:
        if kind == "checks":
            self.add_comparability_checks(value)
        elif kind == "who_and_when":
            self._who_and_when_raw = _jsonable(value)
        elif kind == "calibration":
            self._add_calibration(value)
        elif kind == "eval":
            for item in _as_list(value):
                self._add_evaluation(item, context=ctx)
        elif kind == "cost":
            for item in _as_list(value):
                self._add_cost(item, context=ctx)
        elif kind == "attribution":
            for item in _as_list(value):
                self._add_attribution(item, context=ctx)
        elif kind == "metrics":
            for item in _as_list(value):
                self._add_metrics(item, context=ctx)
        elif kind == "replay":
            for item in _as_list(value):
                self._add_replay(_as_dict(item))

    def _add_single_trajectory_entry(self, entry: Any, ctx: Mapping[str, Any]) -> None:
        if isinstance(entry, TrajectoryIR):
            self._register_trajectory(entry, ctx)
            return
        data = _as_dict(entry)
        inner_ctx = dict(ctx)
        for key in ("suite", "split", "model", "model_name", "domain"):
            if key in data and data[key] is not None:
                if key in ("suite", "split"):
                    inner_ctx["suite"] = _normalize_suite(data[key])
                elif key in ("model", "model_name"):
                    inner_ctx["model"] = str(data[key])
                else:
                    inner_ctx["domain"] = str(data[key])
        self._register_trajectory(data, inner_ctx)
        for key in ("evaluation", "evaluation_result"):
            if data.get(key) is not None:
                self._add_evaluation(data[key], context=inner_ctx)
        for key in ("cost", "cost_result"):
            if data.get(key) is not None:
                self._add_cost(data[key], context=inner_ctx)
        for key in ("attribution", "attribution_result"):
            if data.get(key) is not None:
                self._add_attribution(data[key], context=inner_ctx)

    def _register_trajectory(self, entry: Any, ctx: Mapping[str, Any]) -> None:
        data = _as_dict(entry)
        agent_meta = data.get("agent_meta") if isinstance(data.get("agent_meta"), Mapping) else {}
        trace_id = str(data.get("trace_id") or f"trace-{len(self._trajectory_order) + 1}")
        suite = _normalize_suite(
            data.get("suite")
            or data.get("split")
            or data.get("suite_type")
            or (ctx.get("suite") if ctx.get("suite") not in (None, "all") else None)
            or ("stress" if data.get("stress") is True else None)
        )
        if ctx.get("suite") in ("base", "stress"):
            explicit = data.get("suite") or data.get("split") or data.get("suite_type")
            if explicit is not None:
                suite = _normalize_suite(explicit)
            elif ctx.get("suite"):
                suite = _normalize_suite(ctx.get("suite"))
        model = (
            data.get("model")
            or (ctx.get("model") if ctx.get("model") not in (None, "all") else None)
            or data.get("model_name")
            or agent_meta.get("model_name")
            or "unknown"
        )
        domain = (
            data.get("domain")
            or (ctx.get("domain") if ctx.get("domain") not in (None, "all") else None)
            or "unknown"
        )
        normalized = {
            "trace_id": trace_id,
            "task_id": str(data.get("task_id") or trace_id),
            "benchmark": str(data.get("benchmark") or "custom"),
            "domain": str(domain),
            "suite": suite,
            "model": str(model),
            "agent_id": str(agent_meta.get("agent_id") or data.get("agent_id") or "unknown"),
            "adapter_type": agent_meta.get("adapter_type") or data.get("adapter_type"),
            "trial_index": _as_int(data.get("trial_index")) or 0,
            "seed": _as_int(data.get("seed")),
            "status": str(data.get("status") or "unknown"),
            "parent_trace_id": data.get("parent_trace_id"),
            "replay_mode": data.get("replay_mode"),
            "replay_from_step": _as_int(data.get("replay_from_step")),
            "execution_fingerprint": data.get("execution_fingerprint"),
            "capabilities": data.get("capabilities"),
            "agent_meta": agent_meta,
            "harness_telemetry": data.get("harness_telemetry"),
            "simulator_meta": data.get("simulator_meta"),
            "initial_state_hash": data.get("initial_state_hash"),
            "terminal_state_hash": data.get("terminal_state_hash"),
            "usage_ledgers": data.get("usage_ledgers"),
            "runtime_cost_snapshot": data.get("runtime_cost_snapshot"),
            "steps": _normalize_steps(data.get("steps")),
            "first_faulty_step": _as_int(data.get("first_faulty_step")),
            "faulty_actor_id": data.get("faulty_actor_id"),
            "root_cause_category": data.get("root_cause_category") or data.get("category"),
            "terminal_symptom": data.get("terminal_symptom"),
            "milestone_dag": _normalize_milestone_dag(
                data.get("milestone_dag") or (data.get("evaluation") or {}).get("milestone_dag")
                if isinstance(data.get("evaluation"), Mapping)
                else data.get("milestone_dag")
            ),
            "state_diff": data.get("state_diff") or data.get("terminal_state_diff"),
            "evaluation": None,
            "cost": None,
            "attribution": None,
        }
        if trace_id not in self._trajectories:
            self._trajectory_order.append(trace_id)
        self._trajectories[trace_id] = normalized

    def _add_evaluation(self, entry: Any, *, context: Mapping[str, Any] | None = None) -> None:
        data = _as_dict(entry)
        if isinstance(entry, BaseModel) and not data:
            data = _as_dict(entry)
        record = {
            **data,
            "source_trace_id": str(data.get("source_trace_id") or data.get("trace_id") or ""),
            "_context": dict(context or {}),
        }
        self._append_unique(self._evaluations, record)

    def _add_cost(self, entry: Any, *, context: Mapping[str, Any] | None = None) -> None:
        data = _as_dict(entry)
        record = {
            **data,
            "source_trace_id": str(data.get("source_trace_id") or data.get("trace_id") or ""),
            "_context": dict(context or {}),
        }
        self._append_unique(self._costs, record)

    def _add_attribution(self, entry: Any, *, context: Mapping[str, Any] | None = None) -> None:
        data = _as_dict(entry)
        trace_id = str(data.get("source_trace_id") or data.get("trace_id") or "")
        candidates = data.get("root_cause_candidates") or data.get("candidates") or []
        candidates = [c for c in candidates if isinstance(c, Mapping)]
        first_candidate = candidates[0] if candidates else {}
        category = (
            first_candidate.get("category")
            or data.get("root_cause_category")
            or data.get("category")
            or data.get("agent_rx_category")
            or "unclassified"
        )
        record = {
            "trace_id": trace_id,
            "source_trace_id": trace_id,
            "first_faulty_step": _as_int(
                data.get("first_faulty_step")
                if data.get("first_faulty_step") is not None
                else (
                    first_candidate.get("first_faulty_step")
                    if first_candidate.get("first_faulty_step") is not None
                    else first_candidate.get("step_index")
                )
            ),
            "faulty_actor_id": data.get("faulty_actor_id")
            or first_candidate.get("faulty_actor_id")
            or first_candidate.get("actor_id"),
            "category": str(category),
            "root_cause_category": str(category),
            "agent_rx_category": data.get("agent_rx_category")
            or first_candidate.get("agent_rx_category"),
            "primary_mast_code": data.get("primary_mast_code")
            or first_candidate.get("primary_mast_code")
            or first_candidate.get("mast_code"),
            "secondary_mast_codes": data.get("secondary_mast_codes")
            or first_candidate.get("secondary_mast_codes")
            or [],
            "terminal_symptom": data.get("terminal_symptom") or "unknown",
            "confidence": _as_float(
                data.get("confidence")
                if data.get("confidence") is not None
                else first_candidate.get("confidence")
            ),
            "verification_status": data.get("verification_status") or "inconclusive",
            "attributor_version": data.get("attributor_version"),
            "evidence": data.get("evidence") or first_candidate.get("evidence") or [],
            "root_cause_candidates": candidates,
            "rationale": first_candidate.get("rationale") or first_candidate.get("summary"),
            "_context": dict(context or {}),
        }
        self._append_unique(self._attributions, record)
