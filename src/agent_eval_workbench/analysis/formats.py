"""Strict raw trajectory indexing and format detection/normalization."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from agent_eval_workbench.analysis.io_safety import AnalysisError

_TRAJECTORY_KEYS = ("trajectories", "traces", "trajectory_irs")
_EVALUATION_KEYS = ("evaluations", "evaluation_results", "eval_results", "eval", "evaluation")
_COST_KEYS = ("costs", "cost_results", "cost_records", "cost")
_ATTRIBUTION_KEYS = ("attributions", "attribution_results", "attribution")
_OVERALL_FIELDS = (
    "tasks valid_trials passed_trials pass_at_k pass_pow_k wilson_95_ci "
    "total_cost_usd wasted_spend_pct cost_per_solved_usd avg_tool_calls avg_wall_ms"
).split()
_PHASE4_MARKERS = (
    "raw_llm_judge hybrid_judge_l1_l2 recall_tpr rogan_gladen_rate "
    "paired_bootstrap_delta_precision mcnemar_accuracy"
).split()
_CLI_MARKERS = ("raw", "hybrid", "raw_vs_hybrid")
_ENTRY_EXTRA = (
    "by_domain by_suite infra_errors usage_totals prefix_cache_hit_rate failure_attribution"
).split()
_DOC_KEYS = (
    "protocol_sha256 judge_model n_cases true_positives_in_set decoy_count "
    "calibration_dataset_id eval_bundle_id judge_version calibration_status "
    "judge_cost_usd tp fp tn fn precision tpr fpr youden_j theta_rg "
    "valid_bootstrap_ratio ci_lower ci_upper"
).split()


@dataclass
class IndexedTrace:
    trace_id: str
    task_id: str | None
    domain: str
    status: str | None
    trajectory: dict[str, Any]
    steps_by_index: dict[int, dict[str, Any]]
    evaluation: dict[str, Any] | None = None
    cost: dict[str, Any] | None = None
    attribution: dict[str, Any] | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def is_strict_nonneg_int(val: Any) -> bool:
    return type(val) is int and val >= 0


def detect_metrics_format(doc: Any) -> str:
    if not isinstance(doc, Mapping):
        return "unknown"
    source_format = doc.get("source_format")
    if source_format in {"decision_point_benchmark", "decision_point_eval"}:
        return str(source_format)
    if isinstance(doc.get("frameworks"), Mapping):
        return "track_a_summary"
    summary = doc.get("summary")
    if (
        isinstance(doc.get("trials"), list)
        and isinstance(summary, Mapping)
        and isinstance(summary.get("overall"), Mapping)
    ):
        return "track_a_framework"
    if any(key in doc for key in _TRAJECTORY_KEYS) or any(
        key in doc for key in ("execution_metadata", "bundle_id")
    ):
        return "eval_bundle"
    return "unknown"


def detect_calibration_format(doc: Any) -> str:
    if not isinstance(doc, Mapping):
        return "unknown"
    source_format = doc.get("source_format")
    if source_format in {"decision_point_benchmark", "decision_point_eval"}:
        return str(source_format)
    if any(key in doc for key in _PHASE4_MARKERS):
        return "phase4_judge_calibration"
    if any(key in doc for key in _CLI_MARKERS):
        return "cli_calibrate"
    return "unknown"


def _raw_trajectory_list(doc: Mapping[str, Any]) -> list[Any] | None:
    for key in _TRAJECTORY_KEYS:
        if isinstance(doc.get(key), list):
            return doc[key]
    for key in _TRAJECTORY_KEYS:
        if key in doc and doc.get(key) is not None:
            raise AnalysisError("invalid_trajectories", f"raw field {key!r} must be a list")
    return None


def _index_steps(raw: Mapping[str, Any], trace_id: str) -> dict[int, dict[str, Any]]:
    steps = raw.get("steps")
    if steps is None:
        return {}
    if not isinstance(steps, list):
        raise AnalysisError("invalid_steps", f"trace {trace_id!r} steps must be a list")
    by_index: dict[int, dict[str, Any]] = {}
    for position, step in enumerate(steps):
        if not isinstance(step, Mapping):
            raise AnalysisError("invalid_step_index", f"trace {trace_id!r} step {position} invalid")
        step_index = step.get("step_index")
        if not is_strict_nonneg_int(step_index) or step_index in by_index:
            raise AnalysisError(
                "invalid_step_index", f"trace {trace_id!r} step {position} has invalid step_index"
            )
        by_index[step_index] = copy.deepcopy(dict(step))
    return by_index


def _collect_records(doc: Mapping[str, Any], aliases: tuple[str, ...]) -> list[dict[str, Any]]:
    sources: list[Mapping[str, Any]] = [doc]
    execution = doc.get("execution_metadata")
    if isinstance(execution, Mapping):
        sources.append(execution)
        for nested in ("derived", "derived_records", "records"):
            if isinstance(execution.get(nested), Mapping):
                sources.append(execution[nested])
    records: list[dict[str, Any]] = []
    for source in sources:
        for key in aliases:
            value = source.get(key)
            if isinstance(value, Mapping):
                records.append(copy.deepcopy(dict(value)))
            elif isinstance(value, (list, tuple)):
                records.extend(copy.deepcopy(dict(i)) for i in value if isinstance(i, Mapping))
    return records


def _attach_records(
    traces: dict[str, IndexedTrace],
    records: list[dict[str, Any]],
    kind: str,
    warnings: list[str],
) -> None:
    for index, record in enumerate(records):
        present_ids: list[str] = []
        invalid_id = False
        for key in ("source_trace_id", "trace_id"):
            if key in record and record.get(key) is not None:
                value = record.get(key)
                if isinstance(value, str) and value.strip():
                    present_ids.append(value)
                else:
                    invalid_id = True
        if invalid_id or len(set(present_ids)) > 1:
            warnings.append(
                f"unattached {kind} record at index {index}: conflicting or invalid "
                "source_trace_id/trace_id"
            )
            continue
        trace_id = present_ids[0] if present_ids else None
        if trace_id is None:
            warnings.append(
                f"unattached {kind} record at index {index}: missing explicit "
                "source_trace_id/trace_id; task_id alone is never used"
            )
            continue
        if trace_id not in traces:
            warnings.append(
                f"unattached {kind} record at index {index}: trace_id mismatch {trace_id!r}; "
                "task_id fallback refused"
            )
            continue
        target = traces[trace_id]
        if getattr(target, kind) is not None:
            warnings.append(f"duplicate {kind} record for trace_id {trace_id!r}; keeping first")
            target.warnings.append(f"duplicate {kind} record ignored")
            continue
        setattr(target, kind, copy.deepcopy(record))


def index_raw_trajectories(doc: Any) -> tuple[dict[str, IndexedTrace], list[str]]:
    if not isinstance(doc, Mapping):
        return {}, ["document is not a JSON object"]
    raw_list = _raw_trajectory_list(doc)
    if raw_list is None:
        return {}, []
    traces: dict[str, IndexedTrace] = {}
    warnings: list[str] = []
    for index, raw in enumerate(raw_list):
        if not isinstance(raw, Mapping):
            raise AnalysisError("invalid_trace_id", f"raw trajectory {index} is not an object")
        trace_id = raw.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise AnalysisError(
                "invalid_trace_id", f"raw trajectory {index} lacks explicit non-empty trace_id"
            )
        if trace_id in traces:
            raise AnalysisError("invalid_trace_id", f"duplicate explicit trace_id {trace_id!r}")
        task_id, domain, status, capabilities = (
            raw.get("task_id"),
            raw.get("domain"),
            raw.get("status"),
            raw.get("capabilities"),
        )
        traces[trace_id] = IndexedTrace(
            trace_id=trace_id,
            task_id=str(task_id) if isinstance(task_id, str) and task_id.strip() else None,
            domain=str(domain) if isinstance(domain, str) and domain else "default",
            status=str(status) if isinstance(status, str) and status.strip() else None,
            trajectory=copy.deepcopy(dict(raw)),
            steps_by_index=_index_steps(raw, trace_id),
            capabilities=copy.deepcopy(dict(capabilities))
            if isinstance(capabilities, Mapping)
            else {},
        )
    for aliases, kind in (
        (_EVALUATION_KEYS, "evaluation"),
        (_COST_KEYS, "cost"),
        (_ATTRIBUTION_KEYS, "attribution"),
    ):
        _attach_records(traces, _collect_records(doc, aliases), kind, warnings)
    return traces, warnings


def _track_a_entry(payload: Any, name: str) -> dict[str, Any]:
    data = payload if isinstance(payload, Mapping) else {}
    overall = data.get("overall") if isinstance(data.get("overall"), Mapping) else None
    framework = data.get("framework")
    entry: dict[str, Any] = {
        "framework": framework if framework is not None else name,
        "model": data.get("model"),
        "overall": copy.deepcopy(dict(overall)) if isinstance(overall, Mapping) else None,
    }
    for key in _OVERALL_FIELDS:
        entry[key] = overall.get(key) if isinstance(overall, Mapping) else None
    for key in _ENTRY_EXTRA:
        entry[key] = copy.deepcopy(data.get(key))
    return entry


def normalize_track_a_framework(doc: dict[str, Any], *, k: int | None = None) -> dict[str, Any]:
    data = doc if isinstance(doc, Mapping) else {}
    summary = data.get("summary") if isinstance(data.get("summary"), Mapping) else {}
    name = summary.get("framework") if isinstance(summary, Mapping) else None
    entry = _track_a_entry(summary, str(name) if name is not None else "")
    trials = data.get("trials")
    pass_at_k_map = entry.get("pass_at_k") if isinstance(entry.get("pass_at_k"), Mapping) else {}
    pass_pow_k_map = entry.get("pass_pow_k") if isinstance(entry.get("pass_pow_k"), Mapping) else {}
    k_key = f"k={k}" if k is not None else None
    return {
        "source_format": "track_a_framework",
        "protocol_sha256": data.get("protocol_sha256"),
        "pricing_version": data.get("pricing_version"),
        **entry,
        "k": k,
        "pass_at_1_scalar": pass_at_k_map.get("k=1"),
        "pass_at_k_scalar": pass_at_k_map.get(k_key) if k_key else None,
        "pass_pow_k_scalar": pass_pow_k_map.get(k_key) if k_key else None,
        "trial_count": len(trials) if isinstance(trials, list) else None,
    }


def normalize_track_a_summary(doc: dict[str, Any]) -> dict[str, Any]:
    data = doc if isinstance(doc, Mapping) else {}
    raw_frameworks = data.get("frameworks")
    frameworks = (
        {str(name): _track_a_entry(payload, str(name)) for name, payload in raw_frameworks.items()}
        if isinstance(raw_frameworks, Mapping)
        else {}
    )
    return {
        "source_format": "track_a_summary",
        "protocol_sha256": data.get("protocol_sha256"),
        "model": data.get("model"),
        "total_spend_usd": data.get("total_spend_usd"),
        "framework_count": len(frameworks) if isinstance(raw_frameworks, Mapping) else None,
        "frameworks": frameworks,
        "overall": None,
    }


def _normalize_judge(raw: Any) -> dict[str, Any]:
    data = raw if isinstance(raw, Mapping) else {}
    tp, fp = data.get("tp"), data.get("fp")
    predicted = data.get("predicted_positives")
    if predicted is None and is_strict_nonneg_int(tp) and is_strict_nonneg_int(fp):
        predicted = tp + fp
    rg_params = data.get("rg_params")
    raw_observed = data.get("raw_observed_rate")
    if raw_observed is None and isinstance(rg_params, Mapping):
        raw_observed = rg_params.get("p_raw")
    rogan = data.get("rogan_gladen_rate")
    if rogan is None:
        rogan = data.get("theta_rg_estimate")
    if rogan is None:
        rogan = data.get("theta_rg")
    recall = data.get("recall_tpr", data.get("recall"))
    fields = (
        "tp fp tn fn precision fpr youden_j accuracy theta_rg "
        "valid_bootstrap_ratio ci_status ci_lower ci_upper"
    ).split()
    out = {key: data.get(key) for key in fields}
    out.update(
        tp=tp,
        fp=fp,
        predicted_positives=predicted,
        recall_tpr=recall,
        tpr=data.get("tpr", recall),
        raw_observed_rate=raw_observed,
        rogan_gladen_rate=rogan,
    )
    return out


def _mcnemar(b: Any, c: Any, p_value: Any, statistic: Any) -> dict[str, Any]:
    return {"b": b, "c": c, "p_value": p_value, "statistic": statistic}


def _paired(precision: Any, ci: Any, ratio: Any) -> dict[str, Any]:
    return {"observed_delta_precision": precision, "ci_95": ci, "valid_bootstrap_ratio": ratio}


def _common(
    source_format: str,
    doc: Mapping[str, Any],
    raw_judge: dict[str, Any] | None,
    hybrid_judge: dict[str, Any] | None,
    paired: dict[str, Any],
    mcnemar: dict[str, Any],
) -> dict[str, Any]:
    result = {key: doc.get(key) for key in _DOC_KEYS}
    result.update(
        source_format=source_format,
        usage_totals=copy.deepcopy(doc.get("usage_totals")),
        raw=raw_judge,
        hybrid=hybrid_judge,
        raw_metrics=copy.deepcopy(doc.get("raw_metrics")),
        hybrid_metrics=copy.deepcopy(doc.get("hybrid_metrics")),
        paired_bootstrap_delta_precision=paired,
        delta_precision=paired.get("observed_delta_precision"),
        delta_precision_ci=copy.deepcopy(paired.get("ci_95")),
        mcnemar=mcnemar,
        mcnemar_accuracy=mcnemar,
    )
    return result


def normalize_calibration(doc: dict[str, Any]) -> dict[str, Any]:
    data = doc if isinstance(doc, Mapping) else {}
    source_format = detect_calibration_format(data)
    if source_format == "phase4_judge_calibration":
        raw_judge = _normalize_judge(data.get("raw_llm_judge"))
        hybrid_judge = _normalize_judge(data.get("hybrid_judge_l1_l2"))
        paired_raw = data.get("paired_bootstrap_delta_precision")
        paired_data = paired_raw if isinstance(paired_raw, Mapping) else {}
        paired = _paired(
            paired_data.get("observed_delta_precision"),
            paired_data.get("ci_95"),
            paired_data.get("valid_bootstrap_ratio"),
        )
        mcn_raw = data.get("mcnemar_accuracy")
        mcn_data = mcn_raw if isinstance(mcn_raw, Mapping) else {}
        mcnemar = _mcnemar(
            mcn_data.get("raw_only_correct"),
            mcn_data.get("hybrid_only_correct"),
            mcn_data.get("p_value"),
            mcn_data.get("statistic"),
        )
        result = _common(source_format, data, raw_judge, hybrid_judge, paired, mcnemar)
        result.update(raw_llm_judge=raw_judge, hybrid_judge_l1_l2=hybrid_judge)
        return result
    if source_format == "cli_calibrate":
        raw_judge = _normalize_judge(data.get("raw"))
        hybrid_judge = _normalize_judge(data.get("hybrid"))
        rvh_raw = data.get("raw_vs_hybrid")
        rvh = rvh_raw if isinstance(rvh_raw, Mapping) else {}
        paired = _paired(
            rvh.get("delta_precision"),
            rvh.get("delta_precision_ci"),
            rvh.get("valid_bootstrap_ratio"),
        )
        mcnemar = _mcnemar(
            rvh.get("mcnemar_b", rvh.get("raw_only_correct")),
            rvh.get("mcnemar_c", rvh.get("hybrid_only_correct")),
            rvh.get("mcnemar_p_value", rvh.get("p_value")),
            rvh.get("mcnemar_statistic"),
        )
        result = _common(source_format, data, raw_judge, hybrid_judge, paired, mcnemar)
        normalized_rvh = copy.deepcopy(dict(rvh))
        normalized_rvh.update(
            mcnemar_b=mcnemar["b"],
            mcnemar_c=mcnemar["c"],
            mcnemar_statistic=mcnemar["statistic"],
            mcnemar_p_value=mcnemar["p_value"],
            delta_precision=paired["observed_delta_precision"],
            delta_precision_ci=copy.deepcopy(paired["ci_95"]),
        )
        result["raw_vs_hybrid"] = normalized_rvh
        return result
    return {
        "source_format": "unknown",
        "protocol_sha256": data.get("protocol_sha256"),
        "judge_model": data.get("judge_model"),
        "n_cases": data.get("n_cases"),
        "raw": None,
        "hybrid": None,
        "paired_bootstrap_delta_precision": None,
        "mcnemar": None,
    }
