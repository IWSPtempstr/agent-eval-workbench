"""Bundle assembly and legacy recomputation helpers for `agenteval run`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli_run_cassette import _validate_recorded_bundle
from agent_eval_workbench.cli_run_exec import (
    assemble_eval_bundle,
    build_cost_result,
    build_domain_env,
    build_metrics_result,
    evaluate_trajectory,
    metadata_for_tasks,
    task_suite_type,
    task_tau2,
)
from agent_eval_workbench.cli_run_ingest import _load_tasks
from agent_eval_workbench.schemas.trajectory import EvalBundle, TrajectoryIR
from agent_eval_workbench.security import SecretRedactor


def _run_async_trials(functions: list[Callable[[], Any]], concurrency: int) -> list[Any]:
    """Run sync trial functions concurrently guarded by one asyncio.Semaphore."""

    async def gather() -> list[Any]:
        semaphore = asyncio.Semaphore(concurrency)

        async def one(fn: Callable[[], Any]) -> Any:
            async with semaphore:
                return await asyncio.to_thread(fn)

        return await asyncio.gather(*(one(fn) for fn in functions), return_exceptions=True)

    results = asyncio.run(gather())
    for item in results:
        if isinstance(item, BaseException):
            raise item
    return results


def _derived_lists(
    trajectories: list[TrajectoryIR], derived_entries: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    evaluations: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    for entry in derived_entries:
        evaluation = entry.get("evaluation")
        if evaluation is not None:
            evaluations.append(evaluation.model_dump(mode="json"))
        cost = entry.get("cost")
        if cost is not None:
            costs.append(cost.model_dump(mode="json"))
    return evaluations, costs


def _build_final_bundle(
    trajectories: list[TrajectoryIR],
    *,
    tasks: list[dict[str, Any]],
    derived_entries: list[dict[str, Any]],
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
    k: int,
    snapshots: Mapping[str, Any] | None = None,
    artifacts: list[Any] | None = None,
) -> tuple[EvalBundle, list[Any]]:
    evaluations, costs = _derived_lists(trajectories, derived_entries)
    expected_tasks = sorted({str(task["task_id"]) for task in tasks}) or sorted(
        {traj.task_id for traj in trajectories}
    )
    metrics = build_metrics_result(
        trajectories,
        [item for entry in derived_entries if (item := entry.get("evaluation")) is not None],
        k=k,
        expected_task_ids=expected_tasks,
    )
    extra_metadata = metadata_for_tasks(tasks)
    suite_by_trace: dict[str, str] = {}
    suite_lookup = {str(task["task_id"]): task_suite_type(task) for task in tasks}
    for trajectory in trajectories:
        if trajectory.task_id in suite_lookup:
            suite_by_trace[trajectory.trace_id] = suite_lookup[trajectory.task_id]
    extra_metadata["suite_by_trace"] = suite_by_trace
    extra_metadata["derived"] = {
        "evaluations": evaluations,
        "costs": costs,
        "metrics": [metrics.model_dump(mode="json")],
        "attributions": [],
    }
    bundle = assemble_eval_bundle(
        trajectories,
        cli_meta=cli_meta,
        redactor=redactor,
        extra_metadata=extra_metadata,
        snapshots=snapshots,
        artifacts=artifacts,
    )
    return bundle, evaluations


def _fresh_legacy_bundle(
    document: Any,
    *,
    tasks: list[dict[str, Any]],
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
    k: int,
) -> EvalBundle:
    stored = _validate_recorded_bundle(document)
    task_by_id = {str(task["task_id"]): task for task in tasks}
    trajectories = list(stored.trajectories)
    derived_entries: list[dict[str, Any]] = []
    for trajectory in trajectories:
        task = task_by_id.get(trajectory.task_id)
        tau_task = task_tau2(task) if task is not None else None
        evaluation = None
        if task is not None and tau_task is not None:
            env, _ = build_domain_env(
                task,
                fault_rate=0.0,
                seed=trajectory.seed,
                task_id=trajectory.task_id,
                trial_index=trajectory.trial_index,
            )
            for step in trajectory.steps:
                for call in step.tool_calls:
                    env.execute_tool(
                        trajectory.task_id,
                        step.step_index,
                        call.tool_name,
                        dict(call.arguments),
                    )
            evaluation = evaluate_trajectory(tau_task, trajectory, env=env)
        cost = None
        snapshot = trajectory.runtime_cost_snapshot
        if snapshot is not None and snapshot.agent_cost_usd is not None:
            cost = build_cost_result(trajectory.trace_id, float(snapshot.agent_cost_usd))
        derived_entries.append({"evaluation": evaluation, "cost": cost})
    fresh_meta = {
        key: value
        for key, value in (stored.execution_metadata or {}).items()
        if key
        not in {
            "derived",
            "derived_records",
            "records",
            "metrics",
            "evaluations",
            "costs",
            "attributions",
            "cli",
        }
    }
    bundle, _ = _build_final_bundle(
        trajectories,
        tasks=tasks,
        derived_entries=derived_entries,
        cli_meta=cli_meta,
        redactor=redactor,
        k=k,
        snapshots=stored.snapshots,
        artifacts=(
            list(stored.artifacts.values())
            if isinstance(stored.artifacts, Mapping)
            else list(stored.artifacts)
        ),
    )
    merged_meta = {**fresh_meta, **dict(bundle.execution_metadata or {})}
    raw = bundle.model_dump(mode="json")
    raw.pop("bundle_id", None)
    raw["execution_metadata"] = redactor.redact_obj(merged_meta)
    return EvalBundle.model_validate(raw)


def _load_tasks_for_run(
    dataset_path: str | Path | None,
    *,
    benchmark: str,
    domains: list[str],
    input_path: str | Path | None,
    cassette: str | Path | None,
) -> tuple[list[dict[str, Any]], str | Path | None]:
    resolved = dataset_path
    if resolved is None and cassette is not None:
        candidate = Path(cassette)
        directory = candidate if candidate.is_dir() else candidate.parent
        if (directory / "tasks.json").is_file():
            resolved = directory / "tasks.json"
    tasks = _load_tasks(resolved, benchmark=benchmark, domains=domains, input_path=input_path)
    return tasks, resolved
