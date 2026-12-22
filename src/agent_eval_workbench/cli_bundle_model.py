"""Bundle document models, tolerant loading, and derived-record extraction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_eval_workbench.bundle.normalize import (
    _as_float,
    _as_int,
    _normalize_suite,
)
from agent_eval_workbench.cli_common import CLIConfigError, parse_json_document
from agent_eval_workbench.schemas.primitives import canonical_json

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
_STATUSES = frozenset(
    {
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault",
    }
)


@dataclass
class RunRecord:
    trace_id: str
    task_id: str
    domain: str = "default"
    suite: str = "base"
    model: str = "unknown"
    adapter_type: str | None = None
    harness_spec_sha256: str | None = None
    trial_index: int = 0
    seed: int = 0
    status: str = "completed"
    verdict: str | None = None
    passed: bool | None = None
    benchmark_passed: bool | None = None
    workbench_passed: bool | None = None
    score_label_source: str | None = None
    progress_score: float | None = None
    efficiency_score: float | None = None
    guardrail_violated: bool | None = None
    guardrail_violation_count: int = 0
    raw_cps: float | None = None
    calibrated_est_cps: float | None = None
    cost_per_run: float | None = None
    execution_cost_usd: float | None = None
    total_billed_spend: float | None = None
    prefix_cache_hit_rate: float | None = None
    first_faulty_step: int | None = None
    faulty_actor_id: str | None = None
    root_cause_category: str | None = None
    trajectory: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] | None = None
    cost: dict[str, Any] | None = None
    attribution: dict[str, Any] | None = None


@dataclass
class BundleData:
    source_path: Path
    document: Any
    records: list[RunRecord]
    explicit_metrics: dict[str, Any] = field(default_factory=dict)
    explicit_guardrail_violations: int | None = None
    evaluations: list[dict[str, Any]] = field(default_factory=list)
    costs: list[dict[str, Any]] = field(default_factory=list)
    attributions: list[dict[str, Any]] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    replays: list[Any] = field(default_factory=list)
    calibrations: list[Any] = field(default_factory=list)


@dataclass
class BundleSummary:
    k: int
    records: list[RunRecord]
    cohort_tasks: list[str]
    pass_at_1: float | None = None
    pass_at_k: float | None = None
    pass_pow_k: float | None = None
    task_coverage_k: float | None = None
    gradable_rate: float | None = None
    progress_score: float | None = None
    efficiency_score: float | None = None
    raw_cps: float | None = None
    calibrated_est_cps: float | None = None
    cost_per_run: float | None = None
    cost_per_solved: float | None = None
    prefix_cache_hit_rate: float | None = None
    guardrail_violations: int = 0
    solved_count: int = 0
    stability: dict[str, Any] = field(default_factory=dict)
    stability_curve: list[dict[str, Any]] = field(default_factory=list)


def _doc_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        if isinstance(dumped, Mapping):
            return {str(key): item for key, item in dumped.items()}
    return {}


def _looks_like_trajectory(data: Mapping[str, Any]) -> bool:
    if not data:
        return False
    if "steps" in data and ("trace_id" in data or "task_id" in data):
        return True
    return "agent_meta" in data and "trace_id" in data


def resolve_bundle_file(path: str | Path) -> Path:
    """Resolve a bundle file, selecting the newest JSON bundle when given a directory."""

    candidate = Path(path)
    if candidate.is_dir():
        files = [
            item
            for item in candidate.rglob("*")
            if item.is_file()
            and not item.is_symlink()
            and (item.name.endswith(".eval.json") or item.suffix.lower() == ".json")
        ]
        eval_files = [item for item in files if item.name.endswith(".eval.json")]
        pool = eval_files or files
        if not pool:
            raise CLIConfigError(f"no .eval.json bundle found inside directory: {candidate}")
        return max(pool, key=lambda item: (item.stat().st_mtime, item.name))
    if not candidate.is_file():
        raise CLIConfigError(f"bundle file not found: {candidate}")
    return candidate


def load_bundle_document(path: str | Path) -> tuple[Path, Any]:
    resolved = resolve_bundle_file(path)
    return resolved, parse_json_document(resolved)


class _Collector:
    def __init__(self) -> None:
        self.trajectories: list[tuple[dict[str, Any], dict[str, Any], Any, Any, Any]] = []
        self.collections: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
            "evaluations": [],
            "costs": [],
            "attributions": [],
            "metrics": [],
            "replays": [],
            "calibrations": [],
        }
        self.guardrails: list[Any] = []

    @staticmethod
    def _context_from(obj: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(ctx)
        for key in ("suite", "split"):
            if obj.get(key) is not None:
                out["suite"] = _normalize_suite(obj.get(key))
        for key in ("model", "model_name"):
            if obj.get(key) is not None:
                out["model"] = str(obj.get(key))
        if obj.get("domain") is not None:
            out["domain"] = str(obj.get("domain"))
        return out

    def add_trajectory(
        self,
        entry: Any,
        ctx: Mapping[str, Any],
        embedded_eval: Any = None,
        embedded_cost: Any = None,
        embedded_attr: Any = None,
    ) -> None:
        data = _doc_mapping(entry)
        if not data:
            return
        tctx = self._context_from(data, ctx)
        if embedded_eval is None:
            embedded_eval = data.get("evaluation") or data.get("evaluation_result")
        if embedded_cost is None:
            embedded_cost = data.get("cost") or data.get("cost_result")
        if embedded_attr is None:
            embedded_attr = data.get("attribution") or data.get("attribution_result")
        self.trajectories.append((data, tctx, embedded_eval, embedded_cost, embedded_attr))

    def collect_from(self, obj: Mapping[str, Any], ctx: Mapping[str, Any]) -> None:
        sources: list[Mapping[str, Any]] = [obj]
        execution = obj.get("execution_metadata")
        if isinstance(execution, Mapping):
            sources.append(execution)
            for nested in ("derived", "derived_records", "records"):
                value = execution.get(nested)
                if isinstance(value, Mapping):
                    sources.append(value)
        for source in sources:
            for key in _EVAL_KEYS:
                if key in source:
                    for item in _sequence(source.get(key)):
                        self.collections["evaluations"].append((_doc_mapping(item), ctx))
            for key in _COST_KEYS:
                if key in source:
                    for item in _sequence(source.get(key)):
                        self.collections["costs"].append((_doc_mapping(item), ctx))
            for key in _ATTR_KEYS:
                if key in source:
                    for item in _sequence(source.get(key)):
                        self.collections["attributions"].append((_doc_mapping(item), ctx))
            for key in _METRIC_KEYS:
                if key in source:
                    for item in _sequence(source.get(key)):
                        self.collections["metrics"].append((_doc_mapping(item), ctx))
            for key in _REPLAY_KEYS:
                if key in source and source.get(key) is not None:
                    self.collections["replays"].extend(
                        (item, ctx) for item in _raw_sequence(source.get(key))
                    )
            for key in _CAL_KEYS:
                if key in source and source.get(key) is not None:
                    self.collections["calibrations"].extend(
                        (item, ctx) for item in _raw_sequence(source.get(key))
                    )
            if "guardrail_violations" in source and key_not_metric(source):
                value = source.get("guardrail_violations")
                if isinstance(value, bool):
                    self.guardrails.append(int(value))
                elif isinstance(value, int):
                    self.guardrails.append(value)
                elif isinstance(value, list):
                    self.guardrails.append(len(value))

    def walk(self, obj: Any, ctx: Mapping[str, Any]) -> None:
        if isinstance(obj, (list, tuple)):
            for item in obj:
                self.walk(item, ctx)
            return
        if not isinstance(obj, Mapping):
            return
        data = _doc_mapping(obj)
        if not data:
            return
        if any(
            isinstance(data.get(key), Mapping) for key in ("trajectory", "trace", "trajectory_ir")
        ):
            key = next(
                key
                for key in ("trajectory", "trace", "trajectory_ir")
                if isinstance(data.get(key), Mapping)
            )
            tctx = self._context_from(data, ctx)
            self.add_trajectory(
                data[key],
                tctx,
                data.get("evaluation") or data.get("evaluation_result"),
                data.get("cost") or data.get("cost_result"),
                data.get("attribution") or data.get("attribution_result"),
            )
            excluded = (
                "evaluation",
                "evaluation_result",
                "cost",
                "cost_result",
                "attribution",
                "attribution_result",
            )
            self.collect_from({k: v for k, v in data.items() if k not in excluded}, tctx)
            return
        if any(key in data for key in _TRAJ_KEYS):
            self.collect_from(data, ctx)
            su_context = dict(ctx)
            execution = data.get("execution_metadata")
            if isinstance(execution, Mapping):
                for map_key in ("suite_by_trace", "task_suites", "task_metadata"):
                    if isinstance(execution.get(map_key), Mapping):
                        su_context[map_key] = execution[map_key]
            for key in _TRAJ_KEYS:
                if key not in data:
                    continue
                for item in _sequence(data.get(key)):
                    self.add_trajectory(item, su_context)
            return
        if "runs" in data:
            self.collect_from(data, ctx)
            for item in _sequence(data.get("runs")):
                self.walk(item, ctx)
            return
        if any(key in data for key in ("base", "stress")) and not _looks_like_trajectory(data):
            for key in ("base", "stress"):
                if key in data:
                    self.walk(data[key], {**ctx, "suite": key})
            return
        if _looks_like_trajectory(data):
            self.add_trajectory(data, ctx)
            return
        self.collect_from(data, ctx)


def key_not_metric(source: Mapping[str, Any]) -> bool:
    """Avoid double counting metric records as explicit root guardrail counts."""

    return not any(key in source for key in ("cohort_id", "metric_version", "task_coverage_k"))


def _sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _raw_sequence(value: Any) -> list[Any]:
    if isinstance(value, Mapping) and "records" in value and isinstance(value["records"], list):
        return list(value["records"])
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _dedupe(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for data, ctx in items:
        if not data:
            continue
        try:
            key = canonical_json(data)
        except (TypeError, ValueError):
            key = repr(sorted(data.items()))
        if key in seen:
            continue
        seen.add(key)
        cleaned = dict(data)
        # Use wrapper context only as fallback metadata.
        for field_name in ("suite", "model", "domain"):
            if cleaned.get(field_name) is None and ctx.get(field_name) is not None:
                cleaned[field_name] = ctx[field_name]
        out.append(cleaned)
    return out


def _record_id(record: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _find_record(
    records: list[RunRecord], by_trace: dict[str, RunRecord], item: Mapping[str, Any], index: int
) -> RunRecord | None:
    rid = _record_id(
        item, ("source_trace_id", "trace_id", "traceId", "sourceTraceId", "parent_trace_id")
    )
    if rid and rid in by_trace:
        return by_trace[rid]
    task_id = item.get("task_id") or item.get("taskId")
    if isinstance(task_id, str) and task_id:
        matches = [rec for rec in records if rec.task_id == task_id]
        if len(matches) == 1:
            return matches[0]
        if matches:
            trial = _as_int(item.get("trial_index"))
            if trial is not None:
                for rec in matches:
                    if rec.trial_index == trial:
                        return rec
    if not rid and index < len(records):
        return records[index]
    return None


def _record_from_trajectory(
    entry: Mapping[str, Any], ctx: Mapping[str, Any], index: int
) -> RunRecord:
    trace_id = str(entry.get("trace_id") or entry.get("id") or f"trace-{index + 1}")
    task_id = str(entry.get("task_id") or entry.get("taskId") or trace_id)
    trace_id_value = str(entry.get("trace_id") or entry.get("id") or f"trace-{index + 1}")
    task_id_value = str(entry.get("task_id") or entry.get("taskId") or trace_id_value)
    suite_value = entry.get("suite") or entry.get("split") or entry.get("suite_type")
    if suite_value is None and isinstance(ctx.get("suite_by_trace"), Mapping):
        suite_value = ctx["suite_by_trace"].get(trace_id_value)
    if suite_value is None and isinstance(ctx.get("task_suites"), Mapping):
        suite_value = ctx["task_suites"].get(task_id_value)
    if suite_value is None and isinstance(ctx.get("task_metadata"), Mapping):
        meta = ctx["task_metadata"].get(task_id_value)
        if isinstance(meta, Mapping):
            suite_value = meta.get("suite_type") or meta.get("suite")
    if suite_value is None:
        suite_value = ctx.get("suite")
    suite = _normalize_suite(suite_value)
    agent_meta = entry.get("agent_meta") if isinstance(entry.get("agent_meta"), Mapping) else {}
    model = (
        entry.get("model")
        or entry.get("model_name")
        or ctx.get("model")
        or agent_meta.get("model_name")
        or "unknown"
    )
    domain = entry.get("domain") or ctx.get("domain") or "default"
    raw_status = entry.get("status")
    if raw_status is None:
        status = "completed"
    else:
        status = str(raw_status)
        if status not in _STATUSES:
            raise CLIConfigError(f"invalid trajectory status: {status!r}")
    return RunRecord(
        trace_id=trace_id,
        task_id=task_id,
        domain=str(domain),
        suite=suite,
        model=str(model),
        adapter_type=entry.get("adapter_type") or agent_meta.get("adapter_type"),
        harness_spec_sha256=agent_meta.get("harness_spec_sha256"),
        trial_index=_as_int(entry.get("trial_index")) or 0,
        seed=_as_int(entry.get("seed")) or 0,
        status=status,
        trajectory=dict(entry),
    )


def _normalize_verdict_token(raw: Any) -> tuple[str | None, bool | None]:
    if isinstance(raw, bool):
        return ("pass" if raw else "fail"), raw
    if isinstance(raw, str):
        token = raw.strip().lower().replace("-", "_")
        if token in {"pass", "passed", "positive", "success", "ok", "true"}:
            return "pass", True
        if token in {"fail", "failed", "negative", "failure", "false"}:
            return "fail", False
        if token in {"ungradable", "unscorable", "unknown", "none", "not_applicable"}:
            return "ungradable", None
    return None, None


def _verdict_from_eval(evaluation: Mapping[str, Any] | None) -> tuple[str | None, bool | None]:
    if not evaluation:
        return None, None
    raw = None
    for key in (
        "verdict",
        "eval_verdict",
        "evaluation_verdict",
        "judge_verdict",
        "raw_judge_verdict",
        "prediction",
    ):
        if evaluation.get(key) is not None:
            raw = evaluation.get(key)
            break
    verdict, passed = _normalize_verdict_token(raw)
    if verdict is not None:
        return verdict, passed
    for key in ("benchmark_passed", "workbench_passed", "passed"):
        value = evaluation.get(key)
        if isinstance(value, bool):
            return ("pass" if value else "fail"), value
    return None, None


def _labels_from_eval(
    evaluation: Mapping[str, Any] | None, legacy_passed: bool | None
) -> tuple[bool | None, bool | None]:
    """Keep benchmark_passed and workbench_passed strictly separate."""

    if not evaluation:
        return None, None
    benchmark = evaluation.get("benchmark_passed")
    benchmark_passed = benchmark if isinstance(benchmark, bool) else None
    workbench = evaluation.get("workbench_passed")
    workbench_passed = workbench if isinstance(workbench, bool) else None
    source = evaluation.get("score_label_source")
    if isinstance(source, str):
        token = source.strip().lower()
        if token == "benchmark_passed" and benchmark_passed is None and legacy_passed is not None:
            benchmark_passed = legacy_passed
        if token == "workbench_passed" and workbench_passed is None and legacy_passed is not None:
            workbench_passed = legacy_passed
    if benchmark_passed is None and workbench_passed is None and legacy_passed is not None:
        # Legacy evaluation records carry only a single verdict/passed value.
        # Populate only the benchmark lens rather than collapsing both lenses.
        benchmark_passed = legacy_passed
    return benchmark_passed, workbench_passed


def _finalize_record(rec: RunRecord) -> None:
    evaluation = rec.evaluation or {}
    cost = rec.cost or {}
    attribution = rec.attribution or {}
    rec.verdict, rec.passed = _verdict_from_eval(evaluation)
    rec.benchmark_passed, rec.workbench_passed = _labels_from_eval(evaluation, rec.passed)
    source = evaluation.get("score_label_source")
    rec.score_label_source = str(source) if isinstance(source, str) and source else None
    rec.progress_score = _as_float(
        evaluation.get("progress_score") if evaluation.get("progress_score") is not None else None
    )
    rec.efficiency_score = _as_float(evaluation.get("efficiency_score"))
    rec.raw_cps = _as_float(
        cost.get("raw_cps")
        if cost.get("raw_cps") is not None
        else (
            cost.get("cost_per_solved")
            if cost.get("cost_per_solved") is not None
            else (
                evaluation.get("raw_cps")
                if evaluation.get("raw_cps") is not None
                else evaluation.get("cost_per_solved")
            )
        )
    )
    rec.calibrated_est_cps = _as_float(
        cost.get("calibrated_est_cps")
        if cost.get("calibrated_est_cps") is not None
        else evaluation.get("calibrated_est_cps")
    )
    _cost_per_run = cost.get("cost_per_run")
    if _cost_per_run is None:
        _cost_per_run = cost.get("execution_cost_usd")
    if _cost_per_run is None:
        _cost_per_run = evaluation.get("cost_per_run")
    rec.cost_per_run = _as_float(_cost_per_run)
    rec.execution_cost_usd = _as_float(
        cost.get("execution_cost_usd")
        if cost.get("execution_cost_usd") is not None
        else cost.get("total_billed_spend")
    )
    rec.total_billed_spend = _as_float(cost.get("total_billed_spend"))
    telemetry = rec.trajectory.get("harness_telemetry")
    if isinstance(telemetry, Mapping):
        rec.prefix_cache_hit_rate = _as_float(telemetry.get("prefix_cache_hit_rate"))
    if rec.prefix_cache_hit_rate is None:
        rec.prefix_cache_hit_rate = _as_float(rec.trajectory.get("prefix_cache_hit_rate"))
    guardrail = evaluation.get("guardrail_violated")
    count = 0
    if isinstance(guardrail, bool):
        rec.guardrail_violated = guardrail
        count = int(guardrail)
    eval_count = _as_int(evaluation.get("guardrail_violations"))
    if eval_count is not None:
        count = max(count, eval_count)
        if eval_count > 0:
            rec.guardrail_violated = True
    traj_flag = rec.trajectory.get("guardrail_violated")
    if isinstance(traj_flag, bool):
        if rec.guardrail_violated is None:
            rec.guardrail_violated = traj_flag
        if traj_flag:
            count = max(count, 1)
    if rec.status == "guardrail_halted":
        rec.guardrail_violated = True
        count = max(count, 1)
    for step in rec.trajectory.get("steps") or []:
        if not isinstance(step, Mapping):
            continue
        error = step.get("error")
        if isinstance(error, Mapping) and error.get("category") == "guardrail_violation":
            rec.guardrail_violated = True
            count = max(count, 1)
            break
    rec.guardrail_violation_count = count
    candidates = attribution.get("root_cause_candidates") or []
    first_candidate = (
        candidates[0]
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping)
        else {}
    )
    rec.first_faulty_step = _as_int(
        attribution.get("first_faulty_step")
        if attribution.get("first_faulty_step") is not None
        else (
            first_candidate.get("first_faulty_step")
            if first_candidate.get("first_faulty_step") is not None
            else first_candidate.get("step_index")
        )
        if attribution
        else rec.trajectory.get("first_faulty_step")
    )
    if rec.first_faulty_step is None and rec.trajectory.get("first_faulty_step") is not None:
        rec.first_faulty_step = _as_int(rec.trajectory.get("first_faulty_step"))
    if (
        rec.first_faulty_step is None
        and rec.trajectory.get("attribution")
        and isinstance(rec.trajectory.get("attribution"), Mapping)
    ):
        att = rec.trajectory["attribution"]
        rec.first_faulty_step = _as_int(att.get("first_faulty_step"))
    rec.faulty_actor_id = (
        attribution.get("faulty_actor_id")
        or first_candidate.get("faulty_actor_id")
        or first_candidate.get("actor_id")
        or rec.trajectory.get("faulty_actor_id")
    )
    rec.root_cause_category = (
        attribution.get("root_cause_category")
        or attribution.get("category")
        or first_candidate.get("category")
        or rec.trajectory.get("root_cause_category")
        or rec.trajectory.get("root_cause_category")
    )


def _top_level_guardrail(document: Any) -> int | None:
    sources: list[Mapping[str, Any]] = []
    if isinstance(document, Mapping):
        sources.append(document)
        execution = document.get("execution_metadata")
        if isinstance(execution, Mapping):
            sources.append(execution)
            derived = execution.get("derived")
            if isinstance(derived, Mapping):
                sources.append(derived)
            records = execution.get("records")
            if isinstance(records, Mapping):
                sources.append(records)
    found: list[int] = []
    for source in sources:
        if "guardrail_violations" not in source:
            continue
        if any(key in source for key in ("cohort_id", "metric_version", "task_coverage_k")):
            continue
        value = source.get("guardrail_violations")
        if isinstance(value, bool):
            found.append(int(value))
        elif isinstance(value, int):
            found.append(value)
        elif isinstance(value, list):
            found.append(len(value))
        elif isinstance(value, Mapping) and isinstance(value.get("count"), int):
            found.append(int(value["count"]))
    return found[-1] if found else None


def extract_bundle_data(path: str | Path, document: Any | None = None) -> BundleData:
    """Extract normalized trajectories and derived records from a bundle document."""

    if document is None:
        source_path, document = load_bundle_document(path)
    else:
        source_path = Path(path)
    collector = _Collector()
    collector.walk(document, {})
    evaluations = _dedupe(collector.collections["evaluations"])
    costs = _dedupe(collector.collections["costs"])
    attributions = _dedupe(collector.collections["attributions"])
    metrics = _dedupe(collector.collections["metrics"])
    replays = [item for item, _ in collector.collections["replays"]]
    calibrations = [item for item, _ in collector.collections["calibrations"]]

    records: list[RunRecord] = []
    embedded: list[tuple[Any, Any, Any]] = []
    seen_trials: set[tuple[str, int]] = set()
    for idx, (entry, ctx, ee, ec, ea) in enumerate(collector.trajectories):
        rec = _record_from_trajectory(entry, ctx, idx)
        identity = (rec.task_id, rec.trial_index)
        if identity in seen_trials:
            raise CLIConfigError(
                f"duplicate trial_index for task_id={rec.task_id!r}, trial_index={rec.trial_index}"
            )
        seen_trials.add(identity)
        if isinstance(ee, Mapping):
            rec.evaluation = _doc_mapping(ee)
        if isinstance(ec, Mapping):
            rec.cost = _doc_mapping(ec)
        if isinstance(ea, Mapping):
            rec.attribution = _doc_mapping(ea)
        records.append(rec)
        embedded.append((ee, ec, ea))
    by_trace: dict[str, RunRecord] = {}
    for rec in records:
        by_trace[rec.trace_id] = rec
        by_trace.setdefault(rec.trace_id, rec)

    def attach(items: list[dict[str, Any]], attr: str) -> None:
        for index, item in enumerate(items):
            target = _find_record(records, by_trace, item, index)
            if target is not None:
                setattr(target, attr, item)
                continue
            rid = (
                _record_id(item, ("source_trace_id", "trace_id", "traceId", "sourceTraceId"))
                or f"derived-{attr}-{index + 1}"
            )
            task_id = str(item.get("task_id") or item.get("taskId") or rid)
            rec = RunRecord(
                trace_id=rid,
                task_id=task_id,
                domain=str(item.get("domain") or "default"),
                suite=_normalize_suite(item.get("suite") or item.get("split")),
                model=str(item.get("model") or item.get("model_name") or "unknown"),
                trial_index=_as_int(item.get("trial_index")) or 0,
                seed=_as_int(item.get("seed")) or 0,
                status="completed",
            )
            setattr(rec, attr, item)
            records.append(rec)
            by_trace.setdefault(rid, rec)

    attach(evaluations, "evaluation")
    attach(costs, "cost")
    attach(attributions, "attribution")
    for rec in records:
        _finalize_record(rec)

    explicit_metrics: dict[str, Any] = {}
    for item in metrics:
        for key, value in item.items():
            if value is not None:
                explicit_metrics[key] = value
    return BundleData(
        source_path=source_path,
        document=document,
        records=records,
        explicit_metrics=explicit_metrics,
        explicit_guardrail_violations=_top_level_guardrail(document),
        evaluations=evaluations,
        costs=costs,
        attributions=attributions,
        metrics=metrics,
        replays=replays,
        calibrations=calibrations,
    )
