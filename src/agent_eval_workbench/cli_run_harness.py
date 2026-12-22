"""Harness adapter execution helpers for the `agenteval run` command."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from agent_eval_workbench.adapters import AdapterError
from agent_eval_workbench.adapters.base import normalize_tool_call
from agent_eval_workbench.cli_common import (
    CassetteMismatchCliError,
    CLIConfigError,
    GatewayUnavailableCliError,
)
from agent_eval_workbench.cli_run_exec import (
    build_cost_result,
    build_domain_env,
    build_domain_tools,
    evaluate_trajectory,
    task_tau2,
)
from agent_eval_workbench.gateway import CassetteMismatchError, GatewayLLMClient, InfraGatewayError
from agent_eval_workbench.harness import HarnessRuntime, HarnessSpec
from agent_eval_workbench.sandbox import DeterministicFaultInjector
from agent_eval_workbench.security import SecretRedactor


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


def _gateway_client(
    *,
    model: str,
    request_timeout: float,
    offline: bool,
    responder: Any,
    redactor: SecretRedactor,
) -> GatewayLLMClient:
    import os

    from agent_eval_workbench.gateway import GatewayConfig

    config = GatewayConfig(
        model=model,
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        request_timeout_s=request_timeout,
        max_retries=0,
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        offline=offline,
        cassette_responder=responder,
    )
    _ = redactor
    return GatewayLLMClient(config)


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
    fault_rate: float = 0.0,
    derived: dict[str, Any] | None = None,
) -> Any:
    trace_id = hashlib.sha256(
        f"{benchmark}:{task['task_id']}:{trial_index}:{seed}:harness:{model}".encode()
    ).hexdigest()[:32]
    task_id = str(task["task_id"])
    domain = str(task.get("domain") or "retail")

    async def execute() -> Any:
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
                return {
                    "content": result.content,
                    "tool_calls": calls,
                    "cost_usd": result.cost_usd,
                }

            env, _ = build_domain_env(
                task,
                fault_rate=0.0,
                seed=seed,
                task_id=task_id,
                trial_index=trial_index,
            )
            tools = build_domain_tools(env, domain=domain, task_id=task_id)
            injector = (
                DeterministicFaultInjector(
                    seed=f"fault:{task_id}:{trial_index}:{seed}",
                    fault_probability=float(fault_rate),
                )
                if fault_rate > 0.0
                else None
            )
            runtime = HarnessRuntime(
                spec,
                task_id=task_id,
                trace_id=trace_id,
                benchmark=benchmark,
                domain=domain,
                trial_index=trial_index,
                seed=seed,
                cache_bypassed=bool(no_cache),
                model_name=model,
                initial_db_state=dict(task.get("initial_state") or {}),
                redactor=redactor,
                sandbox=env,
                tools=tools,
                fault_injector=injector,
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
            tau_task = task_tau2(task)
            evaluation = evaluate_trajectory(
                tau_task,
                result.trajectory,
                env=env,
                actual_state=env.get_state(),
            )
            cost_usd = None
            snapshot = result.trajectory.runtime_cost_snapshot
            if snapshot is not None and snapshot.agent_cost_usd is not None:
                cost_usd = float(snapshot.agent_cost_usd)
            if derived is not None:
                derived["evaluation"] = evaluation
                derived["cost"] = build_cost_result(trace_id, cost_usd)
            return result.bundle
        finally:
            await client.aclose()

    try:
        return asyncio.run(execute())
    except (CassetteMismatchCliError, GatewayUnavailableCliError, CLIConfigError):
        raise
    except (ValidationError, ValueError, TypeError) as exc:
        raise CLIConfigError(f"harness run failed: {exc}") from exc
