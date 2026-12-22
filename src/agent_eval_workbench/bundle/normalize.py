"""Pure normalization helpers for report payload ingestion."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from agent_eval_workbench.security import SecretRedactor

DEFAULT_TITLE = "Agent Eval Workbench Report"
SCHEMA_VERSION = "agent-eval-report-v1"


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _redact_json_arguments(value: Any, redactor: SecretRedactor) -> Any:
    if not isinstance(value, str):
        return redactor.redact_obj(value)
    stripped = value.strip()
    if not stripped:
        return redactor.redact_text(value)
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError):
        return redactor.redact_text(value)
    redacted = redactor.redact_obj(parsed)
    try:
        return json.dumps(redacted, ensure_ascii=False)
    except (TypeError, ValueError):
        return redactor.redact_text(value)


def _sanitize_function_arguments(value: Any, redactor: SecretRedactor) -> Any:
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            if key == "function" and isinstance(item, Mapping) and "arguments" in item:
                function = {
                    fn_key: (
                        _redact_json_arguments(fn_value, redactor)
                        if fn_key == "arguments"
                        else _sanitize_function_arguments(fn_value, redactor)
                    )
                    for fn_key, fn_value in item.items()
                }
                result[key] = function
            else:
                result[key] = _sanitize_function_arguments(item, redactor)
        return result
    if isinstance(value, list):
        return [_sanitize_function_arguments(item, redactor) for item in value]
    return value


def _as_dict(value: Any) -> dict[str, Any]:
    raw = _jsonable(value)
    return raw if isinstance(raw, dict) else {}


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _normalize_suite(value: Any) -> str:
    if value is None:
        return "base"
    text = str(value).strip().lower()
    if not text:
        return "base"
    if text in {"base", "baseline", "clean", "standard"}:
        return "base"
    if text in {"stress", "stressed", "fault", "faults", "stress-suite", "fault-injection"}:
        return "stress"
    return text


def _derive_context(
    mapping: Mapping[str, Any], fallback_suite: str | None = None
) -> dict[str, Any]:
    execution = mapping.get("execution_metadata")
    execution = execution if isinstance(execution, Mapping) else {}
    suite = (
        mapping.get("suite")
        or mapping.get("split")
        or mapping.get("suite_type")
        or execution.get("suite")
        or execution.get("split")
    )
    if suite is None and mapping.get("stress") is True:
        suite = "stress"
    model_source = mapping.get("model") or mapping.get("model_id") or mapping.get("model_name")
    if model_source is None and isinstance(mapping.get("agent_meta"), Mapping):
        model_source = mapping["agent_meta"].get("model_name")
    if model_source is None:
        model_source = execution.get("model_name") or execution.get("model")
    return {
        "suite": _normalize_suite(suite if suite is not None else fallback_suite),
        "model": str(model_source) if model_source else None,
        "domain": str(mapping["domain"]) if mapping.get("domain") else None,
    }


def _normalize_confusion(raw: Any) -> dict[str, int] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        counts = {k: _as_int(raw.get(k)) for k in ("tp", "fp", "tn", "fn")}
        if all(v is not None for v in counts.values()):
            return {k: int(v) for k, v in counts.items() if v is not None}
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        rows = [list(row) if isinstance(row, (list, tuple)) else None for row in raw]
        if all(row is not None and len(row) == 2 for row in rows):
            tn, fp = _as_int(rows[0][0]), _as_int(rows[0][1])  # type: ignore[index]
            fn, tp = _as_int(rows[1][0]), _as_int(rows[1][1])  # type: ignore[index]
            if None not in (tn, fp, fn, tp):
                return {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}  # type: ignore[arg-type]
    return None


def _matrix_metrics(matrix: dict[str, int] | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "tp": None,
        "fp": None,
        "tn": None,
        "fn": None,
        "precision": None,
        "tpr": None,
        "fpr": None,
        "youden_j": None,
        "positives": None,
        "total": None,
        "observed_prevalence": None,
    }
    if matrix is None:
        return result
    tp, fp, tn, fn = matrix["tp"], matrix["fp"], matrix["tn"], matrix["fn"]
    total = tp + fp + tn + fn
    result.update(
        {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "positives": tp + fp,
            "total": total,
            "observed_prevalence": (tp + fp) / total if total else None,
        }
    )
    if tp + fp > 0:
        result["precision"] = tp / (tp + fp)
    if tp + fn > 0:
        result["tpr"] = tp / (tp + fn)
    if fp + tn > 0:
        result["fpr"] = fp / (fp + tn)
    if result["tpr"] is not None and result["fpr"] is not None:
        result["youden_j"] = result["tpr"] - result["fpr"]
    return result


def _normalize_step(raw: Any, fallback_index: int) -> dict[str, Any]:
    data = _as_dict(raw)
    data.setdefault("step_index", fallback_index)
    data.setdefault("actor_type", "unknown")
    data.setdefault("actor_id", "unknown")
    data.setdefault("role", "unknown")
    data.setdefault("content", None)
    data.setdefault("reasoning_summary", None)
    data.setdefault("tool_calls", [])
    data.setdefault("tool_outputs", [])
    data.setdefault("duration_ms", None)
    data.setdefault("tokens", None)
    data.setdefault("started_at_ms", None)
    data.setdefault("pre_state_snapshot", None)
    data.setdefault("post_state_snapshot", None)
    data.setdefault("error", None)
    data.setdefault("checkpoint_ref", None)
    return data


def _normalize_steps(raw_steps: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_steps, (list, tuple)):
        return []
    return [_normalize_step(step, index) for index, step in enumerate(raw_steps)]


def _normalize_milestone_dag(raw: Any) -> dict[str, Any]:
    data = _as_dict(raw) if not isinstance(raw, list) else {"nodes": raw}
    raw_nodes = data.get("nodes") or data.get("steps") or data.get("milestones") or []
    if isinstance(raw_nodes, Mapping):
        raw_nodes = list(raw_nodes.values())
    nodes: list[dict[str, Any]] = []
    if isinstance(raw_nodes, list):
        for index, item in enumerate(raw_nodes):
            node = _as_dict(item)
            if not node and isinstance(item, str):
                node = {"label": item}
            raw_status = node.get("status")
            if raw_status is None and "passed" in node:
                passed = node.get("passed")
                raw_status = "pass" if passed is True else "fail" if passed is False else "pending"
            nodes.append(
                {
                    "id": str(node.get("id") or node.get("milestone_id") or f"node-{index}"),
                    "label": str(
                        node.get("label")
                        or node.get("milestone")
                        or node.get("name")
                        or node.get("constraint_id")
                        or f"Milestone {index}"
                    ),
                    "status": str(raw_status).lower() if raw_status is not None else "pending",
                    "step_index": _as_int(node.get("step_index") or node.get("step")),
                    "detail": node.get("detail") or node.get("rationale") or node.get("summary"),
                    "blocks_dag_frontier": _as_bool(node.get("blocks_dag_frontier")),
                }
            )
    status = data.get("status")
    if status is None and nodes:
        status = "fail" if any(n["status"] == "fail" for n in nodes) else "pass"
    return {"nodes": nodes, "status": status}


def _extract_trajectory_steps(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    raw = _jsonable(value)
    if isinstance(raw, list):
        return _normalize_steps(raw)
    if isinstance(raw, Mapping):
        if isinstance(raw.get("steps"), list):
            return _normalize_steps(raw.get("steps"))
        trajectory = raw.get("replay_trajectory") or raw.get("trajectory")
        if trajectory is not None:
            return _extract_trajectory_steps(trajectory)
    return []


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


_LABEL_KEYS = ("benchmark_passed", "workbench_passed", "score_label_source")


def evaluation_labels_explicitly_null(evaluation: Mapping[str, Any] | None) -> bool:
    """Return True when all three label fields are present and explicitly null."""

    return isinstance(evaluation, Mapping) and all(
        key in evaluation and evaluation[key] is None for key in _LABEL_KEYS
    )


def resolve_evaluation_labels(
    evaluation: Mapping[str, Any] | None, legacy_passed: bool | None
) -> tuple[bool | None, bool | None]:
    """Resolve benchmark/workbench labels separately, keeping explicit nulls null."""

    if not evaluation:
        return None, None
    if evaluation_labels_explicitly_null(evaluation):
        return None, None
    present_benchmark = "benchmark_passed" in evaluation
    present_workbench = "workbench_passed" in evaluation
    present_source = "score_label_source" in evaluation
    benchmark_raw = evaluation.get("benchmark_passed")
    benchmark_passed = benchmark_raw if isinstance(benchmark_raw, bool) else None
    workbench_raw = evaluation.get("workbench_passed")
    workbench_passed = workbench_raw if isinstance(workbench_raw, bool) else None
    source_raw = evaluation.get("score_label_source")
    source = source_raw.strip().lower() if isinstance(source_raw, str) else None
    if not (present_benchmark or present_workbench or present_source):
        if legacy_passed is not None:
            benchmark_passed = legacy_passed
        return benchmark_passed, workbench_passed
    if source == "benchmark_passed" and not present_benchmark and legacy_passed is not None:
        benchmark_passed = legacy_passed
    elif source == "workbench_passed" and not present_workbench and legacy_passed is not None:
        workbench_passed = legacy_passed
    return benchmark_passed, workbench_passed


def _pass_value(evaluation: Mapping[str, Any]) -> int | None:
    if not evaluation:
        return None
    benchmark_passed, _workbench_passed = resolve_evaluation_labels(
        evaluation, _legacy_eval_passed(evaluation)
    )
    if benchmark_passed is None:
        return None
    return 1 if benchmark_passed else 0


def _legacy_eval_passed(evaluation: Mapping[str, Any]) -> bool | None:
    verdict = evaluation.get("verdict")
    if isinstance(verdict, str):
        lowered = verdict.strip().lower()
        if lowered == "pass":
            return True
        if lowered == "fail":
            return False
    for key in ("benchmark_passed", "workbench_passed", "passed"):
        value = evaluation.get(key)
        if isinstance(value, bool):
            return value
    return None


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


def _normalize_decoy(item: Any) -> dict[str, Any] | None:
    data = _as_dict(item)
    if not data:
        return None
    plain = {
        "trace_id": data.get("trace_id") or data.get("source_trace_id") or data.get("traceId"),
        "task_id": data.get("task_id") or data.get("taskId") or data.get("question_id"),
        "domain": data.get("domain"),
        "model": data.get("model") or data.get("model_name"),
        "suite": _normalize_suite(data.get("suite") or data.get("split")),
        "judge_verdict": data.get("judge_verdict")
        or data.get("verdict")
        or data.get("raw_verdict"),
        "raw_verdict": data.get("raw_verdict") or data.get("raw_judge_verdict"),
        "hybrid_verdict": data.get("hybrid_verdict") or data.get("hybrid_judge_verdict"),
        "human_verdict": data.get("human_verdict")
        or data.get("ground_truth")
        or data.get("gold_label"),
        "step_index": _as_int(data.get("step_index") or data.get("step")),
        "quote": data.get("quote") or data.get("snippet") or data.get("excerpt"),
        "rationale": data.get("rationale") or data.get("note") or data.get("summary"),
        "confidence": _as_float(data.get("confidence")),
        "extra": data,
    }
    return plain


def _normalize_replay_arm(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        if "trials" not in raw and "replay_trajectory" in raw:
            trials = [raw]
            success_rate = _as_float(raw.get("success_rate"))
        else:
            trials = _as_list(raw.get("trials") or raw.get("runs") or raw)
            success_rate = _as_float(raw.get("success_rate"))
    elif isinstance(raw, (list, tuple)):
        trials = list(raw)
        success_rate = None
    else:
        trials = []
        success_rate = None
    normalized_trials: list[dict[str, Any]] = []
    for index, trial in enumerate(trials):
        data = _as_dict(trial)
        replay_run = (
            _as_dict(data.get("replay_run")) if isinstance(data.get("replay_run"), Mapping) else {}
        )
        steps = _extract_trajectory_steps(
            replay_run.get("replay_trajectory") if replay_run else None
        )
        if not steps:
            steps = _extract_trajectory_steps(
                data.get("replay_trajectory") or data.get("trajectory")
            )
        normalized_trials.append(
            {
                "trial_index": _as_int(data.get("trial_index"))
                if data.get("trial_index") is not None
                else index,
                "seed": _as_int(data.get("seed")),
                "passed": _as_bool(
                    data.get("passed")
                    if data.get("passed") is not None
                    else replay_run.get("passed")
                ),
                "terminal_status": data.get("terminal_status")
                or data.get("status")
                or replay_run.get("status"),
                "replay_trace_id": replay_run.get("replay_trace_id")
                or replay_run.get("trace_id")
                or data.get("replay_trace_id"),
                "steps": steps,
            }
        )
    if success_rate is None and normalized_trials:
        gradable = [t for t in normalized_trials if t["passed"] is not None]
        if gradable:
            success_rate = sum(1 for t in gradable if t["passed"]) / len(gradable)
    explicit_steps = (
        _normalize_steps(raw.get("steps"))
        if isinstance(raw, Mapping) and isinstance(raw.get("steps"), list)
        else []
    )
    arm_steps = explicit_steps or (normalized_trials[0]["steps"] if normalized_trials else [])
    return {"success_rate": success_rate, "trials": normalized_trials, "steps": arm_steps}


def _normalize_who_metrics(raw: Any, column: str) -> dict[str, Any]:
    data = _as_dict(raw)

    def pick(*names: str) -> Any:
        for name in names:
            if name in data and data[name] is not None:
                return data[name]
        return None

    return {
        "column": column,
        "sample_count": _as_int(pick("sample_count", "n_samples", "sample_cnt")),
        "inconclusive_count": _as_int(pick("inconclusive_count")),
        "who_accuracy": _as_float(pick("who_accuracy", "who_acc", "who")),
        "step_at_1": _as_float(pick("step_at_1", "when_acc", "when_accuracy", "step_at_1_acc")),
        "step_at_3": _as_float(pick("step_at_3", "step_at_k")),
        "step_pm_1": _as_float(pick("step_pm_1", "step_pm1")),
        "inconclusive_rate": _as_float(pick("inconclusive_rate")),
    }


def _canonical_subset_name(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if "algorithm" in text or text in {"algo", "ag", "algorithm_generated"}:
        return "Algorithm-Generated"
    if "hand" in text or text in {"hc", "hand_crafted"}:
        return "Hand-Crafted"
    if text in {"overall", "all"}:
        return "Overall"
    return None


def _normalize_who_and_when(raw: Any) -> dict[str, Any]:
    empty_metrics = _normalize_who_metrics({}, "")
    subsets: dict[str, dict[str, Any]] = {
        "Algorithm-Generated": _normalize_who_metrics({}, "Algorithm-Generated"),
        "Hand-Crafted": _normalize_who_metrics({}, "Hand-Crafted"),
    }
    overall = _normalize_who_metrics({}, "Overall")
    available = False
    if raw is not None:
        data = _jsonable(raw)
        if isinstance(data, Mapping):
            if any(key in data for key in ("algorithm_generated", "hand_crafted", "overall")):
                if data.get("algorithm_generated") is not None:
                    subsets["Algorithm-Generated"] = _normalize_who_metrics(
                        data["algorithm_generated"], "Algorithm-Generated"
                    )
                    available = True
                if data.get("hand_crafted") is not None:
                    subsets["Hand-Crafted"] = _normalize_who_metrics(
                        data["hand_crafted"], "Hand-Crafted"
                    )
                    available = True
                if data.get("overall") is not None:
                    overall = _normalize_who_metrics(data["overall"], "Overall")
                    available = True
            if isinstance(data.get("subsets"), Mapping):
                for key, value in data["subsets"].items():
                    canonical = _canonical_subset_name(key)
                    if canonical == "Algorithm-Generated":
                        subsets["Algorithm-Generated"] = _normalize_who_metrics(
                            value, "Algorithm-Generated"
                        )
                        available = True
                    elif canonical == "Hand-Crafted":
                        subsets["Hand-Crafted"] = _normalize_who_metrics(value, "Hand-Crafted")
                        available = True
                    elif canonical == "Overall":
                        overall = _normalize_who_metrics(value, "Overall")
                        available = True
            for key in data:
                canonical = _canonical_subset_name(key)
                if canonical in ("Algorithm-Generated", "Hand-Crafted", "Overall") and isinstance(
                    data[key], Mapping
                ):
                    if canonical == "Overall":
                        overall = _normalize_who_metrics(data[key], "Overall")
                    else:
                        subsets[canonical] = _normalize_who_metrics(data[key], canonical)
                    available = True
            if any(key in data for key in ("column", "subset", "step_at_1", "who_accuracy")):
                canonical = _canonical_subset_name(data.get("subset") or data.get("column"))
                metrics = _normalize_who_metrics(
                    data, data.get("column") or data.get("subset") or "Overall"
                )
                if canonical in ("Algorithm-Generated", "Hand-Crafted"):
                    subsets[canonical] = metrics
                elif canonical == "Overall":
                    overall = metrics
                else:
                    overall = metrics
                available = True
        elif isinstance(data, list):
            for item in data:
                item_data = _as_dict(item)
                canonical = _canonical_subset_name(
                    item_data.get("subset") or item_data.get("column") or item_data.get("name")
                )
                metrics = _normalize_who_metrics(
                    item_data,
                    item_data.get("column") or item_data.get("subset") or "Overall",
                )
                if canonical in ("Algorithm-Generated", "Hand-Crafted"):
                    subsets[canonical] = metrics
                    available = True
                elif canonical == "Overall":
                    overall = metrics
                    available = True
    if not available:
        empty_metrics["column"] = ""
    return {"available": available, "subsets": subsets, "overall": overall}


def _build_cross_tab(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        key = (
            str(record.get("category") or "unclassified"),
            str(record.get("terminal_symptom") or "unknown"),
        )
        entry = counts.setdefault(
            key,
            {"category": key[0], "terminal_symptom": key[1], "count": 0, "trace_ids": []},
        )
        entry["count"] += 1
        if record.get("trace_id") and record["trace_id"] not in entry["trace_ids"]:
            entry["trace_ids"].append(record["trace_id"])
    return [counts[key] for key in sorted(counts.keys())]


def _normalize_checks(checks: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(_as_list(checks)):
        data = _as_dict(item)
        if not data:
            continue
        raw_status = str(data.get("status") or "info").lower()
        if raw_status in {"pass", "ok", "true", "success"}:
            status = "pass"
        elif raw_status in {"warn", "warning"}:
            status = "warn"
        elif raw_status in {"fail", "error", "failed"}:
            status = "fail"
        else:
            status = "info"
        normalized.append(
            {
                "id": str(data.get("id") or data.get("check") or f"check-{index}"),
                "label": str(data.get("label") or data.get("name") or data.get("check") or "Check"),
                "status": status,
                "detail": data.get("detail") or data.get("message"),
                **({"extra": data["extra"]} if "extra" in data else {}),
            }
        )
    return normalized
