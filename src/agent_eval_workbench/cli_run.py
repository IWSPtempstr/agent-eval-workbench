"""`agenteval run` execution engine: adapters, harness runtime, and output bundles."""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from agent_eval_workbench.adapters import ReferenceToolCallingAdapter, StepRequest, StepResponse
from agent_eval_workbench.adapters.base import normalize_tool_call
from agent_eval_workbench.cli_cassette import (
    CassetteSource,
    load_cassette_source,
    make_cassette_responder,
    make_task_response_responder,
)
from agent_eval_workbench.cli_common import (
    CassetteMismatchCliError,
    CLIConfigError,
    GatewayUnavailableCliError,
    write_eval_bundle,
)
from agent_eval_workbench.cli_run_bundle import (
    _build_final_bundle,
    _fresh_legacy_bundle,
    _load_tasks_for_run,
    _run_async_trials,
)
from agent_eval_workbench.cli_run_cassette import (
    _cli_meta,
    _metadata_mismatch,
    _select_cassette_bundle,
    _write_cassette_bundle,
    validate_offline_external_cassette,
)
from agent_eval_workbench.cli_run_exec import (
    assemble_eval_bundle,
    assistant_tool_call_message,
    build_cost_result,
    build_domain_env,
    build_domain_tool_declarations,
    build_external_adapter,
    evaluate_trajectory,
    load_target_object,
    run_external_adapter_trial,
    task_tau2,
)
from agent_eval_workbench.cli_run_harness import (
    _gateway_client,
    _harness_spec,
    _map_gateway_error,
    _run_harness_trial,
)
from agent_eval_workbench.cli_run_ingest import (
    _ADAPTER_META_MAP,
    _benchmark_value,
    _file_sha256,
    _ingest_passive_messages,
    _ingest_passive_otel,
    _parse_domains,
    _usage_tokens,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import (
    AgentMeta,
    EvalBundle,
    StepRecord,
    ToolOutputRecord,
    TraceCapabilities,
    TrajectoryIR,
)
from agent_eval_workbench.security import SecretRedactor

_EXTERNAL_ADAPTERS = {"callable", "langgraph", "openai_agents", "stdio", "http"}


def _tool_calls_from_response(response: StepResponse, step_index: int) -> list[Any]:
    from agent_eval_workbench.schemas.trajectory import ToolCallRecord

    calls: list[ToolCallRecord] = []
    for pos, raw in enumerate(response.tool_calls):
        normalized = normalize_tool_call(raw, index=pos)
        if normalized is None:
            continue
        name = str(normalized.get("name") or "tool")
        arguments = normalized.get("arguments")
        if not isinstance(arguments, Mapping):
            arguments = {}
        call_id = str(normalized.get("call_id") or f"call-{step_index}-{pos}")
        calls.append(
            ToolCallRecord(
                call_id=call_id,
                tool_name=name,
                arguments={str(key): value for key, value in arguments.items()},
            )
        )
    return calls


def _run_reference_trial(
    *,
    task: Mapping[str, Any],
    trial_index: int,
    benchmark: str,
    adapter_name: str,
    model: str,
    seed: int,
    max_steps: int,
    request_timeout: float,
    offline: bool,
    responder: Any,
    no_cache: bool,
    redactor: SecretRedactor,
    fault_rate: float = 0.0,
    derived: dict[str, Any] | None = None,
) -> TrajectoryIR:
    trace_id = hashlib.sha256(
        f"{benchmark}:{task['task_id']}:{trial_index}:{seed}:{adapter_name}:{model}".encode()
    ).hexdigest()[:32]
    task_id = str(task["task_id"])
    tau_task = task_tau2(task)

    async def execute() -> TrajectoryIR:
        client = _gateway_client(
            model=model,
            request_timeout=request_timeout,
            offline=offline,
            responder=responder,
            redactor=redactor,
        )
        try:
            adapter = ReferenceToolCallingAdapter(
                gateway=client,
                model_name=model,
                agent_id=adapter_name,
                redactor=redactor,
            )
            env, _injector = build_domain_env(
                task,
                fault_rate=fault_rate,
                seed=seed,
                task_id=task_id,
                trial_index=trial_index,
            )
            tools = build_domain_tool_declarations(
                env, domain=str(task.get("domain") or "retail"), task_id=task_id
            )
            initial_hash = env.get_data_hash()
            messages: list[dict[str, Any]] = [
                {"role": "user", "content": str(task["user_instructions"])}
            ]
            steps: list[StepRecord] = []
            status = "completed"
            total_cost: float | None = None
            for step_index in range(max_steps):
                request = StepRequest(
                    task_id=task_id,
                    step_index=step_index,
                    messages=messages,
                    tools=tools,
                    metadata={"seed": seed, "cache_bypassed": bool(no_cache)},
                )
                try:
                    response = await adapter.astep(request)
                except BaseException as exc:
                    mapped = _map_gateway_error(exc)
                    if mapped is exc:
                        raise
                    raise mapped from None
                if response.cost_usd is not None:
                    total_cost = (total_cost or 0.0) + float(response.cost_usd)
                calls = _tool_calls_from_response(response, step_index)
                outputs: list[ToolOutputRecord] = []
                if calls:
                    messages.append(assistant_tool_call_message(response, calls))
                    for call in calls:
                        result = env.execute_tool(
                            task_id, step_index, call.tool_name, dict(call.arguments)
                        )
                        outputs.append(
                            ToolOutputRecord(
                                call_id=call.call_id,
                                tool_name=call.tool_name,
                                status=result.status,
                                commit_status=result.commit_status,
                                output=result.output,
                                injected_fault_type=result.injected_fault_type,
                            )
                        )
                        encoded = (
                            result.output
                            if isinstance(result.output, str)
                            else canonical_json(result.output)
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "name": call.tool_name,
                                "content": encoded,
                            }
                        )
                span_id = hashlib.sha256(f"{trace_id}:{step_index}".encode()).hexdigest()[:16]
                step = StepRecord(
                    step_index=step_index,
                    span_id=span_id,
                    actor_type="agent",
                    actor_id=adapter_name,
                    role="assistant",
                    content=response.content,
                    reasoning_summary=response.reasoning_summary,
                    tool_calls=calls,
                    tool_outputs=outputs,
                    tokens=_usage_tokens(response.usage),
                )
                steps.append(step)
                if not calls:
                    break
            else:
                status = "max_steps_exceeded"
            meta_type = _ADAPTER_META_MAP.get(adapter_name, "reference")
            trajectory = TrajectoryIR.model_validate(
                {
                    "schema_version": "1.2.0",
                    "trace_id": trace_id,
                    "task_id": task_id,
                    "benchmark": benchmark,
                    "domain": str(task["domain"]),
                    "trial_index": trial_index,
                    "seed": seed,
                    "cache_bypassed": bool(no_cache),
                    "capabilities": TraceCapabilities(
                        has_environment_state=True,
                        has_step_checkpoints=False,
                        has_token_usage=False,
                        has_cost_ledger=False,
                        supports_replay=False,
                        supports_actor_attribution=True,
                    ).model_dump(mode="json"),
                    "agent_meta": AgentMeta(
                        adapter_type=meta_type,
                        agent_id=adapter_name,
                        model_name=model,
                    ).model_dump(mode="json"),
                    "steps": [step.model_dump(mode="json") for step in steps],
                    "status": status,
                    "initial_state_hash": initial_hash,
                    "terminal_state_hash": env.get_data_hash(),
                }
            )
            evaluation = evaluate_trajectory(tau_task, trajectory, env=env)
            cost_result = build_cost_result(trace_id, total_cost)
            if derived is not None:
                derived["evaluation"] = evaluation
                derived["cost"] = cost_result
            return trajectory
        finally:
            await client.aclose()

    return asyncio.run(execute())


def execute_run(
    *,
    benchmark: str = "tau2",
    input_path: str | Path | None = None,
    cassette: str | Path | None = None,
    offline: bool = False,
    domain: str | None = None,
    harness_path: str | Path | None = None,
    adapter: str = "reference",
    model: str | None = None,
    trials: int = 5,
    concurrency: int = 4,
    seed: int = 42,
    fault_rate: float = 0.0,
    no_cache: bool = False,
    max_steps: int = 30,
    request_timeout: float = 60.0,
    max_budget_usd: float | None = None,
    dataset_path: str | Path | None = None,
    out: str | Path = "runs/out.eval.json",
    adapter_target: str | None = None,
    adapter_cmd: str | None = None,
    adapter_url: str | None = None,
) -> Path:
    """Execute one run command path and emit a redacted .eval.json bundle."""

    benchmark_value = _benchmark_value(benchmark)
    if adapter not in _ADAPTER_META_MAP:
        raise CLIConfigError(f"unsupported --adapter: {adapter}")
    if trials < 1:
        raise CLIConfigError("--trials must be >= 1")
    if concurrency < 1:
        raise CLIConfigError("--concurrency must be >= 1")
    if max_steps < 1:
        raise CLIConfigError("--max-steps must be >= 1")
    if request_timeout <= 0:
        raise CLIConfigError("--request-timeout must be > 0")
    if not 0.0 <= fault_rate <= 1.0:
        raise CLIConfigError("--fault-rate must be between 0.0 and 1.0")
    if max_budget_usd is not None and max_budget_usd <= 0:
        raise CLIConfigError("--max-budget-usd must be > 0")
    domains = _parse_domains(domain)
    redactor = SecretRedactor()
    effective_model = (
        model if adapter in {"passive_otel", "passive_messages"} else model or "reference"
    )
    input_sha = (
        _file_sha256(input_path) if input_path is not None and Path(input_path).is_file() else None
    )
    cassette_source: CassetteSource | None = None
    if cassette is not None and offline:
        cassette_source = load_cassette_source(cassette)
    harness_sha: str | None = None
    if adapter == "harness":
        harness_sha = _harness_spec(
            harness_path, max_steps=max_steps, max_budget_usd=max_budget_usd
        ).spec_sha256
    current_meta = _cli_meta(
        benchmark=benchmark_value,
        adapter=adapter,
        model=effective_model,
        domains=domains,
        seed=seed,
        trials=trials,
        input_sha256=input_sha,
        max_steps=max_steps,
        harness_sha=harness_sha,
    )
    if dataset_path is not None and Path(dataset_path).is_file():
        current_meta["dataset_sha256"] = _file_sha256(dataset_path)
    if cassette_source is not None and cassette_source.fingerprint is not None:
        current_meta["cassette_sha256"] = cassette_source.fingerprint
    if offline and cassette_source is not None and adapter in _EXTERNAL_ADAPTERS:
        validate_offline_external_cassette(
            cassette_source,
            current_meta=current_meta,
            current_adapter=adapter,
            model_explicit=model is not None,
        )
    if adapter in _EXTERNAL_ADAPTERS:
        if adapter in {"callable", "langgraph", "openai_agents"}:
            if adapter_target is None:
                raise CLIConfigError(
                    f"adapter {adapter} requires --adapter-target module:attr "
                    "(missing target configuration)"
                )
            load_target_object(adapter_target)
        elif adapter == "stdio" and not adapter_cmd:
            raise CLIConfigError("adapter stdio requires --adapter-cmd (missing target command)")
        elif adapter == "http" and not adapter_url:
            raise CLIConfigError("adapter http requires --adapter-url (missing target URL)")

    if adapter in {"passive_otel", "passive_messages"}:
        if input_path is None:
            if offline and cassette_source is not None and cassette_source.bundles:
                matched = _select_cassette_bundle(
                    cassette_source,
                    current_meta=current_meta,
                    current_adapter=adapter,
                    model_explicit=model is not None,
                    input_signature=None,
                )
                fresh = _fresh_legacy_bundle(
                    matched,
                    tasks=[],
                    cli_meta=current_meta,
                    redactor=redactor,
                    k=trials,
                )
                return write_eval_bundle(fresh, out, redactor=redactor)
            raise CLIConfigError(f"--input is required for --adapter {adapter}")
        domain_override = domains[0] if len(domains) == 1 else None
        ingestor = _ingest_passive_otel if adapter == "passive_otel" else _ingest_passive_messages
        trajectories = ingestor(
            input_path,
            benchmark=benchmark_value,
            domain=domain_override,
            model=model,
            seed=seed,
        )
        if offline and cassette_source is not None:
            signature = [
                {
                    "trace_id": traj.trace_id,
                    "task_id": traj.task_id,
                    "trial_index": traj.trial_index,
                }
                for traj in trajectories
            ]
            matched = _select_cassette_bundle(
                cassette_source,
                current_meta=current_meta,
                current_adapter=adapter,
                model_explicit=model is not None,
                input_signature=signature,
            )
            fresh = _fresh_legacy_bundle(
                matched, tasks=[], cli_meta=current_meta, redactor=redactor, k=trials
            )
            return write_eval_bundle(fresh, out, redactor=redactor)
        bundle = assemble_eval_bundle(
            trajectories,
            cli_meta=current_meta,
            redactor=redactor,
            extra_metadata={
                "derived": {"evaluations": [], "costs": [], "metrics": [], "attributions": []}
            },
        )
        output_path = write_eval_bundle(bundle, out, redactor=redactor)
        if cassette is not None and not offline:
            _write_cassette_bundle(bundle, cassette, redactor)
        return output_path

    if adapter in _EXTERNAL_ADAPTERS:
        tasks, resolved_dataset = _load_tasks_for_run(
            dataset_path,
            benchmark=benchmark,
            domains=domains,
            input_path=input_path,
            cassette=cassette,
        )
        if resolved_dataset is not None and Path(resolved_dataset).is_file():
            current_meta["dataset_sha256"] = _file_sha256(resolved_dataset)
        trial_functions: list[Callable[[], Any]] = []
        derived_entries: list[dict[str, Any]] = []
        for task in tasks:
            for trial_index in range(trials):
                derived_entry: dict[str, Any] = {}
                derived_entries.append(derived_entry)

                def run_trial(
                    task: Mapping[str, Any] = task,
                    trial_index: int = trial_index,
                    derived_entry: dict[str, Any] = derived_entry,
                ) -> Any:
                    adapter_obj = build_external_adapter(
                        adapter_name=adapter,
                        adapter_target=adapter_target,
                        adapter_cmd=adapter_cmd,
                        adapter_url=adapter_url,
                        model_name=str(effective_model or "reference"),
                        request_timeout=request_timeout,
                        redactor=redactor,
                    )
                    trajectory, derived = run_external_adapter_trial(
                        adapter=adapter_obj,
                        task=task,
                        trial_index=trial_index,
                        benchmark=benchmark_value,
                        adapter_name=adapter,
                        model=str(effective_model or "reference"),
                        seed=seed + trial_index,
                        max_steps=max_steps,
                        no_cache=no_cache,
                        redactor=redactor,
                        fault_rate=fault_rate,
                    )
                    derived_entry.update(derived)
                    return trajectory

                trial_functions.append(run_trial)
        results = _run_async_trials(trial_functions, concurrency)
        trajectories = list(results)
        bundle, _ = _build_final_bundle(
            trajectories,
            tasks=tasks,
            derived_entries=derived_entries,
            cli_meta=current_meta,
            redactor=redactor,
            k=trials,
        )
        output_path = write_eval_bundle(bundle, out, redactor=redactor)
        if cassette is not None and not offline:
            _write_cassette_bundle(bundle, cassette, redactor)
        return output_path

    if offline and cassette_source is not None and cassette_source.is_response_cassette:
        if adapter not in {"reference", "harness"}:
            raise CassetteMismatchCliError(
                f"cassette contains no recorded adapter responses for {adapter}"
            )
        if not cassette_source.task_responses:
            raise CassetteMismatchCliError("cassette contains no recorded responses")
        mismatch = _metadata_mismatch(cassette_source.response_metadata, current_meta)
        if mismatch is not None:
            raise CassetteMismatchCliError(mismatch)
        tasks, resolved_dataset = _load_tasks_for_run(
            dataset_path,
            benchmark=benchmark,
            domains=domains,
            input_path=input_path,
            cassette=cassette,
        )
        if resolved_dataset is not None and Path(resolved_dataset).is_file():
            current_meta["dataset_sha256"] = _file_sha256(resolved_dataset)
        model_name = str(effective_model or "reference")
        spec = (
            _harness_spec(harness_path, max_steps=max_steps, max_budget_usd=max_budget_usd)
            if adapter == "harness"
            else None
        )
        trial_functions = []
        derived_entries = []
        for task in tasks:
            task_id = str(task["task_id"])
            task_domain = str(task.get("domain") or "") or None
            for trial_index in range(trials):
                derived_entry: dict[str, Any] = {}
                derived_entries.append(derived_entry)
                trial_responder = make_task_response_responder(
                    cassette_source,
                    task_id=task_id,
                    trial_index=trial_index,
                    seed=seed + trial_index,
                    model=model_name,
                    domain=task_domain,
                )

                if spec is not None:

                    def run_harness(
                        task: Mapping[str, Any] = task,
                        trial_index: int = trial_index,
                        trial_responder: Any = trial_responder,
                        derived_entry: dict[str, Any] = derived_entry,
                    ) -> Any:
                        return _run_harness_trial(
                            spec=spec,
                            task=task,
                            trial_index=trial_index,
                            benchmark=benchmark_value,
                            model=model_name,
                            seed=seed + trial_index,
                            request_timeout=request_timeout,
                            offline=True,
                            responder=trial_responder,
                            no_cache=no_cache,
                            redactor=redactor,
                            fault_rate=fault_rate,
                            derived=derived_entry,
                        )

                    trial_functions.append(run_harness)
                else:

                    def run_reference(
                        task: Mapping[str, Any] = task,
                        trial_index: int = trial_index,
                        trial_responder: Any = trial_responder,
                        derived_entry: dict[str, Any] = derived_entry,
                    ) -> Any:
                        return _run_reference_trial(
                            task=task,
                            trial_index=trial_index,
                            benchmark=benchmark_value,
                            adapter_name=adapter,
                            model=model_name,
                            seed=seed + trial_index,
                            max_steps=max_steps,
                            request_timeout=request_timeout,
                            offline=True,
                            responder=trial_responder,
                            no_cache=no_cache,
                            redactor=redactor,
                            fault_rate=fault_rate,
                            derived=derived_entry,
                        )

                    trial_functions.append(run_reference)
        results = _run_async_trials(trial_functions, concurrency)
        snapshots: dict[str, Any] = {}
        artifacts: list[Any] = []
        trajectories: list[TrajectoryIR] = []
        for item in results:
            if isinstance(item, EvalBundle):
                trajectories.extend(item.trajectories)
                snapshots.update(item.snapshots or {})
                if isinstance(item.artifacts, Mapping):
                    artifacts.extend(item.artifacts.values())
                else:
                    artifacts.extend(item.artifacts or [])
            else:
                trajectories.append(item)
        bundle, _ = _build_final_bundle(
            trajectories,
            tasks=tasks,
            derived_entries=derived_entries,
            cli_meta=current_meta,
            redactor=redactor,
            k=trials,
            snapshots=snapshots or None,
            artifacts=artifacts or None,
        )
        return write_eval_bundle(bundle, out, redactor=redactor)

    if offline and cassette_source is not None and cassette_source.bundles:
        matched = _select_cassette_bundle(
            cassette_source,
            current_meta=current_meta,
            current_adapter=adapter,
            model_explicit=model is not None,
            input_signature=None,
        )
        tasks, resolved_dataset = _load_tasks_for_run(
            dataset_path,
            benchmark=benchmark,
            domains=domains,
            input_path=input_path,
            cassette=cassette,
        )
        if resolved_dataset is not None and Path(resolved_dataset).is_file():
            current_meta["dataset_sha256"] = _file_sha256(resolved_dataset)
        fresh = _fresh_legacy_bundle(
            matched,
            tasks=tasks,
            cli_meta=current_meta,
            redactor=redactor,
            k=trials,
        )
        return write_eval_bundle(fresh, out, redactor=redactor)

    if offline and cassette_source is None and not cassette:
        raise GatewayUnavailableCliError(
            "offline mode requires --cassette recording for gateway-backed adapters"
        )
    if (
        offline
        and cassette_source is not None
        and not cassette_source.exchanges
        and not cassette_source.wildcard_responses
        and not cassette_source.task_responses
    ):
        raise CassetteMismatchCliError("cassette contains no recorded responses")

    if adapter not in {"reference", "harness"}:
        if not offline:
            raise CLIConfigError(
                f"adapter {adapter!r} requires programmatic adapter configuration in this CLI"
            )
        raise CassetteMismatchCliError(
            f"cassette contains no recorded adapter responses for {adapter}"
        )

    if not offline and not os.getenv("OPENAI_API_KEY"):
        raise GatewayUnavailableCliError(
            "missing gateway credentials and no offline cassette fallback"
        )
    spec = (
        _harness_spec(harness_path, max_steps=max_steps, max_budget_usd=max_budget_usd)
        if adapter == "harness"
        else None
    )
    tasks, resolved_dataset = _load_tasks_for_run(
        dataset_path,
        benchmark=benchmark,
        domains=domains,
        input_path=input_path,
        cassette=cassette,
    )
    if resolved_dataset is not None and Path(resolved_dataset).is_file():
        current_meta["dataset_sha256"] = _file_sha256(resolved_dataset)
    model_name = str(effective_model or "reference")
    trial_functions = []
    derived_entries = []
    for task in tasks:
        for trial_index in range(trials):
            derived_entry: dict[str, Any] = {}
            derived_entries.append(derived_entry)
            trial_responder = (
                make_cassette_responder(cassette_source)
                if offline and cassette_source is not None
                else None
            )
            if spec is not None:

                def run_harness(
                    task: Mapping[str, Any] = task,
                    trial_index: int = trial_index,
                    trial_responder: Any = trial_responder,
                    derived_entry: dict[str, Any] = derived_entry,
                ) -> Any:
                    return _run_harness_trial(
                        spec=spec,
                        task=task,
                        trial_index=trial_index,
                        benchmark=benchmark_value,
                        model=model_name,
                        seed=seed + trial_index,
                        request_timeout=request_timeout,
                        offline=bool(offline),
                        responder=trial_responder,
                        no_cache=no_cache,
                        redactor=redactor,
                        fault_rate=fault_rate,
                        derived=derived_entry,
                    )

                trial_functions.append(run_harness)
            else:

                def run_reference(
                    task: Mapping[str, Any] = task,
                    trial_index: int = trial_index,
                    trial_responder: Any = trial_responder,
                    derived_entry: dict[str, Any] = derived_entry,
                ) -> Any:
                    return _run_reference_trial(
                        task=task,
                        trial_index=trial_index,
                        benchmark=benchmark_value,
                        adapter_name=adapter,
                        model=model_name,
                        seed=seed + trial_index,
                        max_steps=max_steps,
                        request_timeout=request_timeout,
                        offline=bool(offline),
                        responder=trial_responder,
                        no_cache=no_cache,
                        redactor=redactor,
                        fault_rate=fault_rate,
                        derived=derived_entry,
                    )

                trial_functions.append(run_reference)
    results = _run_async_trials(trial_functions, concurrency)
    snapshots = {}
    artifacts = []
    trajectories = []
    for item in results:
        if isinstance(item, EvalBundle):
            trajectories.extend(item.trajectories)
            snapshots.update(item.snapshots or {})
            if isinstance(item.artifacts, Mapping):
                artifacts.extend(item.artifacts.values())
            else:
                artifacts.extend(item.artifacts or [])
        else:
            trajectories.append(item)
    bundle, _ = _build_final_bundle(
        trajectories,
        tasks=tasks,
        derived_entries=derived_entries,
        cli_meta=current_meta,
        redactor=redactor,
        k=trials,
        snapshots=snapshots or None,
        artifacts=artifacts or None,
    )
    output_path = write_eval_bundle(bundle, out, redactor=redactor)
    if cassette is not None and not offline:
        _write_cassette_bundle(bundle, cassette, redactor)
    return output_path


# Re-exported for compatibility with helper imports in tests/tools.
def _combined_bundle(
    *,
    trials: int,
    trial_runner: Callable[[int], Any],
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
) -> EvalBundle:
    trajectories: list[TrajectoryIR] = []
    for trial_index in range(trials):
        result = trial_runner(trial_index)
        if isinstance(result, EvalBundle):
            trajectories.extend(result.trajectories)
        elif isinstance(result, TrajectoryIR):
            trajectories.append(result)
        elif isinstance(result, (list, tuple)):
            trajectories.extend(item for item in result if isinstance(item, TrajectoryIR))
    return assemble_eval_bundle(trajectories, cli_meta=cli_meta, redactor=redactor)


__all__ = ["execute_run"]
