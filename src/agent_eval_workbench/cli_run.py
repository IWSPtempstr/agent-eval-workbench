"""`agenteval run` execution engine: adapters, harness runtime, and output bundles."""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from agent_eval_workbench.adapters import (
    AdapterError,
    ReferenceToolCallingAdapter,
    StepRequest,
    StepResponse,
)
from agent_eval_workbench.adapters.base import normalize_tool_call
from agent_eval_workbench.cli_cassette import (
    CassetteSource,
    load_cassette_source,
    make_cassette_responder,
)
from agent_eval_workbench.cli_common import (
    CassetteMismatchCliError,
    CLIConfigError,
    GatewayUnavailableCliError,
    write_eval_bundle,
)
from agent_eval_workbench.cli_run_cassette import (
    _cli_meta,
    _emit_bundle_document,
    _select_cassette_bundle,
    _write_cassette_bundle,
)
from agent_eval_workbench.cli_run_ingest import (
    _ADAPTER_META_MAP,
    _benchmark_value,
    _file_sha256,
    _ingest_passive_messages,
    _ingest_passive_otel,
    _load_tasks,
    _parse_domains,
    _usage_tokens,
)
from agent_eval_workbench.gateway import (
    CassetteMismatchError,
    GatewayConfig,
    GatewayLLMClient,
    InfraGatewayError,
)
from agent_eval_workbench.harness import HarnessRuntime, HarnessSpec
from agent_eval_workbench.schemas.trajectory import (
    AgentMeta,
    EvalBundle,
    StepRecord,
    ToolCallRecord,
    ToolOutputRecord,
    TraceCapabilities,
    TrajectoryIR,
)
from agent_eval_workbench.security import SecretRedactor


def _gateway_client(
    *,
    model: str,
    request_timeout: float,
    offline: bool,
    responder: Any,
    redactor: SecretRedactor,
) -> GatewayLLMClient:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    config = GatewayConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        request_timeout_s=request_timeout,
        max_retries=0,
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        offline=offline,
        cassette_responder=responder,
    )
    _ = redactor
    return GatewayLLMClient(config)


def _map_gateway_error(exc: BaseException) -> BaseException:
    if isinstance(exc, (CassetteMismatchError, CassetteMismatchCliError)):
        return CassetteMismatchCliError(str(exc))
    if isinstance(exc, InfraGatewayError):
        return GatewayUnavailableCliError(str(exc))
    if isinstance(exc, AdapterError):
        text = str(exc)
        if "cassette mismatch" in text.lower() or "cassette_mismatch" in text.lower():
            return CassetteMismatchCliError(text)
        return GatewayUnavailableCliError(text)
    if isinstance(exc, httpx.HTTPError):
        return GatewayUnavailableCliError(f"gateway network error: {type(exc).__name__}")
    return exc


def _tool_calls_from_response(response: StepResponse, step_index: int) -> list[ToolCallRecord]:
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
) -> TrajectoryIR:
    trace_id = hashlib.sha256(
        f"{benchmark}:{task['task_id']}:{trial_index}:{seed}:{adapter_name}:{model}".encode()
    ).hexdigest()[:32]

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
            messages: list[dict[str, Any]] = [
                {"role": "user", "content": str(task["user_instructions"])}
            ]
            steps: list[StepRecord] = []
            status = "completed"
            for step_index in range(max_steps):
                request = StepRequest(
                    task_id=str(task["task_id"]),
                    step_index=step_index,
                    messages=messages,
                    tools=[],
                    metadata={"seed": seed, "cache_bypassed": bool(no_cache)},
                )
                try:
                    response = await adapter.astep(request)
                except BaseException as exc:
                    mapped = _map_gateway_error(exc)
                    if mapped is exc:
                        raise
                    raise mapped from None
                calls = _tool_calls_from_response(response, step_index)
                outputs: list[ToolOutputRecord] = []
                if calls:
                    messages.append({"role": "assistant", "content": response.content or ""})
                    for call in calls:
                        outputs.append(
                            ToolOutputRecord(
                                call_id=call.call_id,
                                tool_name=call.tool_name,
                                status="tool_error",
                                output="tool execution is not configured for CLI adapter runs",
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "name": call.tool_name,
                                "content": "tool execution is not configured for CLI adapter runs",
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
            return TrajectoryIR.model_validate(
                {
                    "schema_version": "1.2.0",
                    "trace_id": trace_id,
                    "task_id": str(task["task_id"]),
                    "benchmark": benchmark,
                    "domain": str(task["domain"]),
                    "trial_index": trial_index,
                    "seed": seed,
                    "cache_bypassed": bool(no_cache),
                    "capabilities": TraceCapabilities(
                        has_environment_state=False,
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
                }
            )
        finally:
            await client.aclose()

    return asyncio.run(execute())


def _harness_spec(
    harness_path: str | Path | None, *, max_steps: int, max_budget_usd: float | None
) -> HarnessSpec:
    if harness_path is not None:
        try:
            spec = HarnessSpec.from_yaml(harness_path)
        except (OSError, ValueError, TypeError, ValidationError) as exc:
            raise CLIConfigError(f"invalid --harness YAML {harness_path}: {exc}") from exc
    else:
        from agent_eval_workbench.harness import ContextPolicySpec

        spec = HarnessSpec(
            name="cli-harness",
            version="1.0.0",
            context=ContextPolicySpec(
                strategy="raw_append",
                max_messages=50,
                max_chars=100000,
                offload_threshold_chars=4096,
            ),
        )
    runtime_update: dict[str, Any] = {"max_steps": max_steps}
    if max_budget_usd is not None:
        runtime_update["max_agent_cost_usd"] = max_budget_usd
    runtime = spec.runtime.model_copy(update=runtime_update)
    return spec.model_copy(update={"runtime": runtime})


def _run_harness_trial(
    *,
    spec: HarnessSpec,
    task: Mapping[str, Any],
    trial_index: int,
    benchmark: str,
    model: str,
    seed: int,
    request_timeout: float,
    offline: bool,
    responder: Any,
    no_cache: bool,
    redactor: SecretRedactor,
) -> EvalBundle:
    trace_id = hashlib.sha256(
        f"{benchmark}:{task['task_id']}:{trial_index}:{seed}:harness:{model}".encode()
    ).hexdigest()[:32]

    async def execute() -> EvalBundle:
        client = _gateway_client(
            model=model,
            request_timeout=request_timeout,
            offline=offline,
            responder=responder,
            redactor=redactor,
        )
        try:

            async def model_responder(messages: Any = None, **kwargs: Any) -> dict[str, Any]:
                try:
                    result = await client.complete(messages or [])
                except BaseException as exc:
                    mapped = _map_gateway_error(exc)
                    if mapped is exc:
                        raise
                    raise mapped from None
                calls = []
                for pos, raw in enumerate(result.tool_calls):
                    normalized = normalize_tool_call(raw, index=pos)
                    if normalized is None:
                        continue
                    arguments = normalized.get("arguments")
                    calls.append(
                        {
                            "call_id": normalized.get("call_id") or f"call-{pos}",
                            "tool_name": normalized.get("name") or "tool",
                            "arguments": dict(arguments) if isinstance(arguments, Mapping) else {},
                        }
                    )
                return {"content": result.content, "tool_calls": calls}

            runtime = HarnessRuntime(
                spec,
                task_id=str(task["task_id"]),
                trace_id=trace_id,
                benchmark=benchmark,
                domain=str(task["domain"]),
                trial_index=trial_index,
                seed=seed,
                cache_bypassed=bool(no_cache),
                model_name=model,
                initial_db_state=dict(task.get("initial_state") or {}),
                redactor=redactor,
            )
            try:
                result = await runtime.run(
                    model_responder,
                    initial_user_message=str(task["user_instructions"]),
                )
            except BaseException as exc:
                mapped = _map_gateway_error(exc)
                if mapped is exc:
                    raise
                raise mapped from None
            return result.bundle
        finally:
            await client.aclose()

    try:
        return asyncio.run(execute())
    except (CassetteMismatchCliError, GatewayUnavailableCliError):
        raise
    except (ValidationError, ValueError, TypeError) as exc:
        raise CLIConfigError(f"harness run failed: {exc}") from exc


def _combined_bundle(
    *,
    trials: int,
    trial_runner: Any,
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
) -> EvalBundle:
    trajectories: list[TrajectoryIR] = []
    snapshots: dict[str, Any] = {}
    artifacts: list[Any] = []
    first_meta: dict[str, Any] = {}
    for trial_index in range(trials):
        result = trial_runner(trial_index)
        if isinstance(result, EvalBundle):
            trajectories.extend(result.trajectories)
            snapshots.update(result.snapshots or {})
            if isinstance(result.artifacts, list):
                artifacts.extend(result.artifacts)
            elif isinstance(result.artifacts, Mapping):
                artifacts.extend(result.artifacts.values())
            if not first_meta and result.execution_metadata:
                first_meta = dict(result.execution_metadata)
        elif isinstance(result, TrajectoryIR):
            trajectories.append(result)
        elif isinstance(result, (list, tuple)):
            for item in result:
                if isinstance(item, EvalBundle):
                    trajectories.extend(item.trajectories)
                    snapshots.update(item.snapshots or {})
                elif isinstance(item, TrajectoryIR):
                    trajectories.append(item)
    execution_metadata = dict(first_meta)
    execution_metadata["cli"] = dict(cli_meta)
    data: dict[str, Any] = {
        "trajectories": [traj.model_dump(mode="json") for traj in trajectories],
        "execution_metadata": redactor.redact_obj(execution_metadata),
    }
    if snapshots:
        data["snapshots"] = redactor.redact_obj(snapshots)
    if artifacts:
        data["artifacts"] = redactor.redact_obj(artifacts)
    return EvalBundle.model_validate(data)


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
                return _emit_bundle_document(matched, out, redactor)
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
            return _emit_bundle_document(matched, out, redactor)
        bundle = _combined_bundle(
            trials=1,
            trial_runner=lambda _: trajectories,
            cli_meta=current_meta,
            redactor=redactor,
        )
        output_path = write_eval_bundle(bundle, out, redactor=redactor)
        if cassette is not None and not offline:
            _write_cassette_bundle(bundle, cassette, redactor)
        return output_path

    if offline and cassette_source is not None and cassette_source.bundles:
        matched = _select_cassette_bundle(
            cassette_source,
            current_meta=current_meta,
            current_adapter=adapter,
            model_explicit=model is not None,
            input_signature=None,
        )
        return _emit_bundle_document(matched, out, redactor)

    if offline and cassette_source is None and not cassette:
        raise GatewayUnavailableCliError(
            "offline mode requires --cassette recording for gateway-backed adapters"
        )
    if (
        offline
        and cassette_source is not None
        and not cassette_source.exchanges
        and not cassette_source.wildcard_responses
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
    if adapter == "harness":
        spec = _harness_spec(harness_path, max_steps=max_steps, max_budget_usd=max_budget_usd)
    else:
        spec = None
    responder = (
        make_cassette_responder(cassette_source)
        if offline and cassette_source is not None
        else None
    )
    tasks = _load_tasks(dataset_path, benchmark=benchmark, domains=domains, input_path=input_path)
    model_name = effective_model or "reference"
    offline_mode = bool(offline)
    if spec is not None:
        result_bundles: list[EvalBundle] = []
        for task in tasks:
            for trial_index in range(trials):
                result_bundles.append(
                    _run_harness_trial(
                        spec=spec,
                        task=task,
                        trial_index=trial_index,
                        benchmark=benchmark_value,
                        model=model_name,
                        seed=seed + trial_index,
                        request_timeout=request_timeout,
                        offline=offline_mode,
                        responder=responder,
                        no_cache=no_cache,
                        redactor=redactor,
                    )
                )
        bundle = _merge_harness_bundles(result_bundles, cli_meta=current_meta, redactor=redactor)
    else:
        result_trajectories: list[TrajectoryIR] = []
        for task in tasks:
            for trial_index in range(trials):
                result_trajectories.append(
                    _run_reference_trial(
                        task=task,
                        trial_index=trial_index,
                        benchmark=benchmark_value,
                        adapter_name=adapter,
                        model=model_name,
                        seed=seed + trial_index,
                        max_steps=max_steps,
                        request_timeout=request_timeout,
                        offline=offline_mode,
                        responder=responder,
                        no_cache=no_cache,
                        redactor=redactor,
                    )
                )
        bundle = _combined_bundle(
            trials=1,
            trial_runner=lambda _: result_trajectories,
            cli_meta=current_meta,
            redactor=redactor,
        )
    output_path = write_eval_bundle(bundle, out, redactor=redactor)
    if cassette is not None and not offline:
        _write_cassette_bundle(bundle, cassette, redactor)
    return output_path


def _merge_harness_bundles(
    bundles: list[EvalBundle], *, cli_meta: Mapping[str, Any], redactor: SecretRedactor
) -> EvalBundle:
    trajectories: list[TrajectoryIR] = []
    snapshots: dict[str, Any] = {}
    artifacts: list[Any] = []
    execution_metadata: dict[str, Any] = {}
    for bundle in bundles:
        trajectories.extend(bundle.trajectories)
        snapshots.update(bundle.snapshots or {})
        if isinstance(bundle.artifacts, list):
            artifacts.extend(bundle.artifacts)
        elif isinstance(bundle.artifacts, Mapping):
            artifacts.extend(bundle.artifacts.values())
        for key, value in (bundle.execution_metadata or {}).items():
            if key not in execution_metadata:
                execution_metadata[key] = value
    execution_metadata["cli"] = dict(cli_meta)
    data: dict[str, Any] = {
        "trajectories": [traj.model_dump(mode="json") for traj in trajectories],
        "execution_metadata": redactor.redact_obj(execution_metadata),
    }
    if snapshots:
        data["snapshots"] = redactor.redact_obj(snapshots)
    if artifacts:
        data["artifacts"] = redactor.redact_obj(artifacts)
    return EvalBundle.model_validate(data)
