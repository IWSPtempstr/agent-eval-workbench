"""Execution helpers shared by `agenteval run` and offline replay grading."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from agent_eval_workbench.adapters import (
    AdapterError,
    CallableAgentAdapter,
    LangGraphAdapter,
    OpenAIAgentsAdapter,
    StepRequest,
    StepResponse,
    SubprocessHttpAdapter,
    SubprocessStdioAdapter,
)
from agent_eval_workbench.adapters.base import normalize_tool_call
from agent_eval_workbench.cli_common import (
    CassetteMismatchCliError,
    CLIConfigError,
    GatewayUnavailableCliError,
)
from agent_eval_workbench.datasets import (
    BenchmarkRewardPolicy,
    Tau2AirlineEnv,
    Tau2RetailEnv,
    Tau2Task,
    Tau2TelecomEnv,
)
from agent_eval_workbench.datasets.tau2_airline import MUTATING_TOOLS as AIRLINE_MUTATING
from agent_eval_workbench.datasets.tau2_retail import MUTATING_TOOLS as RETAIL_MUTATING
from agent_eval_workbench.datasets.tau2_telecom import MUTATING_TOOLS as TELECOM_MUTATING
from agent_eval_workbench.evaluation.judge import HybridJudgeEvaluator
from agent_eval_workbench.harness.tools import ToolDefinition
from agent_eval_workbench.metrics.stability import (
    DEFAULT_BOOTSTRAP_SEED,
    TrialOutcome,
    compute_stability_metrics,
)
from agent_eval_workbench.sandbox import DeterministicFaultInjector
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import CostResult, EvaluationResult, MetricsResult
from agent_eval_workbench.schemas.trajectory import (
    AgentMeta,
    EvalBundle,
    StepRecord,
    TokenBreakdown,
    ToolCallRecord,
    ToolOutputRecord,
    TraceCapabilities,
    TrajectoryIR,
)
from agent_eval_workbench.security import SecretRedactor

_DOMAIN_ENVS: dict[str, type[Any]] = {
    "retail": Tau2RetailEnv,
    "airline": Tau2AirlineEnv,
    "telecom": Tau2TelecomEnv,
}
_DOMAIN_TOOLS: dict[str, tuple[str, ...]] = {
    "retail": (
        "find_user_id_by_name_zip",
        "get_user_details",
        "get_order_details",
        "cancel_pending_order",
        "modify_pending_order_address",
        "return_delivered_order_items",
        "calculate",
    ),
    "airline": (
        "get_user_details",
        "get_reservation_details",
        "search_direct_flight",
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "calculate",
    ),
    "telecom": (
        "get_customer_by_id",
        "get_line_details",
        "get_data_usage",
        "toggle_data_roaming",
        "restore_mobile_data",
        "set_network_speed_tier",
        "refuel_data",
        "calculate",
    ),
}
_DOMAIN_MUTATING: dict[str, frozenset[str]] = {
    "retail": RETAIL_MUTATING,
    "airline": AIRLINE_MUTATING,
    "telecom": TELECOM_MUTATING,
}


def tau2_task_from_mapping(value: Any) -> Tau2Task | None:
    """Validate a task mapping into Tau2Task without inventing missing fields."""

    if isinstance(value, Tau2Task):
        return value
    if not isinstance(value, Mapping):
        return None
    if "reward_basis" not in value or "suite_type" not in value:
        return None
    allowed = set(Tau2Task.model_fields)
    subset = {key: value[key] for key in allowed if key in value and key not in ("task_manifest",)}
    try:
        return Tau2Task.model_validate(subset)
    except Exception:  # noqa: BLE001 - non-tau2/partial tasks remain ungradable
        return None


def task_tau2(task: Mapping[str, Any]) -> Tau2Task | None:
    raw = task.get("tau2_task")
    if isinstance(raw, Tau2Task):
        return raw
    if isinstance(raw, Mapping):
        validated = tau2_task_from_mapping(raw)
        if validated is not None:
            return validated
    return tau2_task_from_mapping(task)


def task_suite_type(task: Mapping[str, Any]) -> str:
    raw = task.get("suite_type")
    if raw is None and isinstance(task.get("tau2_task"), Mapping):
        raw = task["tau2_task"].get("suite_type")
    text = str(raw or "base").strip().lower()
    return "stress" if text in {"stress", "stressed", "fault", "faults"} else "base"


def _usage_tokens(usage: Mapping[str, Any] | None) -> TokenBreakdown | None:
    if not isinstance(usage, Mapping):
        return None
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
    cached = usage.get("cached_input_tokens", usage.get("cache_read_input_tokens"))
    reasoning = usage.get("reasoning_tokens", usage.get("reasoning_output_tokens"))
    if input_tokens is None and output_tokens is None:
        return None
    return TokenBreakdown(
        input_tokens=int(input_tokens) if isinstance(input_tokens, int) else None,
        output_tokens=int(output_tokens) if isinstance(output_tokens, int) else None,
        cached_input_tokens=int(cached) if isinstance(cached, int) else None,
        reasoning_tokens=int(reasoning) if isinstance(reasoning, int) else None,
        cached_included_in_input=True,
        reasoning_included_in_output=True,
    )


def build_domain_env(
    task: Mapping[str, Any],
    *,
    fault_rate: float = 0.0,
    seed: int = 0,
    task_id: str | None = None,
    trial_index: int = 0,
) -> tuple[Any, DeterministicFaultInjector | None]:
    """Create the real domain sandbox environment for one trial."""

    domain = str(task.get("domain") or "retail").strip().lower()
    initial_state = task.get("initial_state")
    if not isinstance(initial_state, Mapping):
        initial_state = {}
    injector: DeterministicFaultInjector | None = None
    if fault_rate > 0.0:
        resolved_task_id = task_id or str(task.get("task_id") or "task")
        injector = DeterministicFaultInjector(
            seed=f"fault:{resolved_task_id}:{trial_index}:{seed}",
            fault_probability=float(fault_rate),
        )
    env_cls = _DOMAIN_ENVS.get(domain, Tau2RetailEnv)
    env = env_cls(dict(initial_state), fault_injector=injector)
    return env, injector


def domain_tool_names(domain: str) -> tuple[str, ...]:
    return _DOMAIN_TOOLS.get(str(domain).strip().lower(), _DOMAIN_TOOLS["retail"])


def domain_mutating_tools(domain: str) -> frozenset[str]:
    return _DOMAIN_MUTATING.get(str(domain).strip().lower(), RETAIL_MUTATING)


def build_domain_tools(
    env: Any, *, domain: str, task_id: str, step_index: int = 0
) -> list[ToolDefinition]:
    """Wrap the real domain sandbox tools as harness ToolDefinitions."""

    mutating = domain_mutating_tools(domain)

    def _handler(tool_name: str) -> Any:
        def handler(arguments: Mapping[str, Any]) -> Any:
            result = env.execute_tool(
                str(task_id), int(step_index), tool_name, dict(arguments or {})
            )
            if result.status == "ok":
                return result.output
            detail = (
                canonical_json(result.output)
                if not isinstance(result.output, str)
                else result.output
            )
            raise ValueError(f"{result.status}: {detail}")

        return handler

    schema = {"type": "object", "additionalProperties": True}
    return [
        ToolDefinition(
            name=name,
            description=f"tau2 {domain} sandbox tool {name}",
            input_schema=schema,
            risk_level="mutating" if name in mutating else "read_only",
            requires_confirmation=False,
            handler=_handler(name),
        )
        for name in domain_tool_names(domain)
    ]


def build_domain_tool_declarations(env: Any, *, domain: str, task_id: str) -> list[dict[str, Any]]:
    """Build OpenAI function-tool declarations from the active domain sandbox."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.input_schema),
            },
        }
        for tool in build_domain_tools(env, domain=domain, task_id=task_id)
    ]


def assistant_tool_call_message(
    response: StepResponse, calls: Sequence[ToolCallRecord]
) -> dict[str, Any]:
    """Build the assistant history message that issued the given tool calls."""

    return {
        "role": "assistant",
        "content": response.content or "",
        "tool_calls": [
            {
                "id": call.call_id,
                "call_id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.tool_name,
                    "arguments": canonical_json(dict(call.arguments)),
                },
            }
            for call in calls
        ],
    }


def evaluate_trajectory(
    task: Tau2Task | None,
    trajectory: TrajectoryIR,
    *,
    env: Any | None = None,
    actual_state: Mapping[str, Any] | None = None,
    agent_output: str | None = None,
    tool_calls: Sequence[Any] | None = None,
) -> EvaluationResult | None:
    """Run the real deterministic reward evaluator on one trajectory."""

    if task is None:
        return None
    evaluator = HybridJudgeEvaluator()
    try:
        return evaluator.evaluate(
            task,
            trajectory=trajectory,
            env=env,
            actual_state=actual_state,
            initial_state=task.initial_state,
            agent_output=agent_output,
            tool_calls=tool_calls,
        )
    except Exception:  # noqa: BLE001 - ungradable rather than fabricated verdict
        return None


def benchmark_reward_grader(
    task: Tau2Task | None,
) -> Any:
    """Return a counterfactual grader backed by BenchmarkRewardPolicy."""

    def grader(replay_trajectory: Any = None, db_state: Any = None, **context: Any) -> Any:
        if task is None or replay_trajectory is None:
            return None
        tool_calls: list[Any] = []
        agent_output: str | None = None
        for step in getattr(replay_trajectory, "steps", ()) or ():
            calls = getattr(step, "tool_calls", ()) or ()
            tool_calls.extend(calls)
            if (
                getattr(step, "role", None) == "assistant"
                or getattr(step, "actor_type", None) == "agent"
            ):
                content = getattr(step, "content", None)
                if isinstance(content, str):
                    agent_output = content
        actual_state = db_state if isinstance(db_state, Mapping) else context.get("actual_state")
        try:
            reward = BenchmarkRewardPolicy().evaluate(
                task,
                actual_state=actual_state,
                initial_state=task.initial_state,
                agent_output=agent_output,
                tool_calls=tool_calls,
            )
        except Exception:  # noqa: BLE001 - missing state yields ungradable
            return None
        return reward.benchmark_passed

    return grader


def build_cost_result(trace_id: str, total_cost_usd: float | None) -> CostResult | None:
    if total_cost_usd is None:
        return None
    return CostResult(
        source_trace_id=trace_id,
        pricing_version="response-usage-v1",
        currency="USD",
        execution_cost_usd=float(total_cost_usd),
        total_billed_spend=float(total_cost_usd),
        agent_cost_usd=float(total_cost_usd),
    )


def build_metrics_result(
    trajectories: Sequence[TrajectoryIR],
    evaluations: Sequence[EvaluationResult],
    *,
    k: int,
    expected_task_ids: Sequence[str],
    eval_bundle_id: str = "cli-run-bundle",
) -> MetricsResult:
    eval_by_trace = {item.source_trace_id: item for item in evaluations}
    outcomes: list[TrialOutcome] = []
    for trajectory in trajectories:
        evaluation = eval_by_trace.get(trajectory.trace_id)
        outcomes.append(
            TrialOutcome(
                task_id=trajectory.task_id,
                trial_index=trajectory.trial_index,
                domain=trajectory.domain,
                status=trajectory.status,
                verdict=evaluation.verdict if evaluation is not None else None,
                score_label_source=(
                    evaluation.score_label_source if evaluation is not None else None
                ),
                benchmark_passed=(evaluation.benchmark_passed if evaluation is not None else None),
                workbench_passed=(evaluation.workbench_passed if evaluation is not None else None),
            )
        )
    task_ids = sorted(set(expected_task_ids))
    return compute_stability_metrics(
        outcomes,
        k=max(1, k),
        k_max=max(1, k),
        cohort_mode="fixed_cohort",
        frozen_task_ids=task_ids,
        total_tasks=len(task_ids),
        score_label_source="benchmark_passed",
        eval_bundle_id=eval_bundle_id or "cli-run-bundle",
        bootstrap_samples=200,
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
    )


def task_map_from_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Tau2Task]:
    if not isinstance(metadata, Mapping):
        return {}
    tasks: dict[str, Tau2Task] = {}
    sources: list[Any] = []
    for key in ("tasks", "task", "dataset"):
        value = metadata.get(key)
        if value is not None:
            sources.append(value)
    derived_task_metadata = metadata.get("task_metadata")
    if isinstance(derived_task_metadata, Mapping):
        sources.append(derived_task_metadata)
    for source in sources:
        if isinstance(source, Mapping):
            if isinstance(source.get("tasks"), Sequence) and not isinstance(
                source.get("tasks"), (str, bytes)
            ):
                for item in source["tasks"]:
                    task = tau2_task_from_mapping(item)
                    if task is not None:
                        tasks[task.task_id] = task
                continue
            if "task_id" in source and ("reward_basis" in source or "suite_type" in source):
                task = tau2_task_from_mapping(source)
                if task is not None:
                    tasks[task.task_id] = task
                continue
            for _key, value in source.items():
                task = tau2_task_from_mapping(value)
                if task is not None:
                    tasks[task.task_id] = task
    return tasks


def metadata_for_tasks(tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    task_payloads: dict[str, Any] = {}
    suite_by_trace: dict[str, str] = {}
    task_suites: dict[str, str] = {}
    for task in tasks:
        task_id = str(task.get("task_id"))
        suite = task_suite_type(task)
        task_suites[task_id] = suite
        raw = task.get("tau2_task")
        if isinstance(raw, Mapping):
            task_payloads[task_id] = dict(raw)
    return {
        "tasks": task_payloads,
        "suite_by_trace": suite_by_trace,
        "task_suites": task_suites,
    }


def _split_target(target: str) -> tuple[str, str]:
    if ":" not in target:
        raise CLIConfigError(
            f"adapter target must be 'module:attr' (missing target attribute): {target!r}"
        )
    module_name, attr_name = target.split(":", 1)
    if not module_name.strip() or not attr_name.strip():
        raise CLIConfigError(f"invalid adapter target: {target!r}")
    return module_name.strip(), attr_name.strip()


def load_target_object(target: str) -> Any:
    module_name, attr_name = _split_target(target)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise CLIConfigError(
            f"cannot import adapter target module {module_name!r} for {target!r}: {exc}"
        ) from exc
    obj: Any = module
    for part in attr_name.split("."):
        if not hasattr(obj, part):
            raise CLIConfigError(f"adapter target {target!r} is missing attribute {attr_name!r}")
        obj = getattr(obj, part)
    return obj


def build_external_adapter(
    *,
    adapter_name: str,
    adapter_target: str | None,
    adapter_cmd: str | None,
    adapter_url: str | None,
    model_name: str,
    request_timeout: float,
    redactor: SecretRedactor,
) -> Any:
    """Instantiate callable/langgraph/openai_agents/stdio/http adapters."""

    if adapter_name in {"callable", "langgraph", "openai_agents"}:
        if adapter_target is None:
            raise CLIConfigError(
                f"adapter {adapter_name} requires --adapter-target module:attr "
                "(missing target configuration)"
            )
        obj = load_target_object(adapter_target)
        if inspect.isclass(obj):
            try:
                return obj(
                    model_name=model_name,
                    agent_id=adapter_name,
                    redactor=redactor,
                )
            except TypeError:
                try:
                    return obj(model_name=model_name, redactor=redactor)
                except TypeError as exc:
                    raise CLIConfigError(
                        f"cannot instantiate adapter target {adapter_target!r}: {exc}"
                    ) from exc
        if adapter_name == "callable":
            return CallableAgentAdapter(obj, model_name=model_name, redactor=redactor)
        if adapter_name == "langgraph":
            return LangGraphAdapter(obj, model_name=model_name, redactor=redactor)
        return OpenAIAgentsAdapter(obj, model_name=model_name, redactor=redactor)
    if adapter_name == "stdio":
        if not adapter_cmd:
            raise CLIConfigError("adapter stdio requires --adapter-cmd (missing target command)")
        return SubprocessStdioAdapter(
            adapter_cmd,
            model_name=model_name,
            timeout_s=request_timeout,
            redactor=redactor,
        )
    if adapter_name == "http":
        if not adapter_url:
            raise CLIConfigError("adapter http requires --adapter-url (missing target URL)")
        return SubprocessHttpAdapter(
            adapter_url,
            model_name=model_name,
            timeout_s=request_timeout,
            redactor=redactor,
        )
    raise CLIConfigError(f"unsupported external adapter: {adapter_name}")


def _external_error(exc: BaseException) -> BaseException:
    if isinstance(exc, (CassetteMismatchCliError, GatewayUnavailableCliError, CLIConfigError)):
        return exc
    if isinstance(exc, AdapterError):
        text = str(exc)
        if "cassette mismatch" in text.lower() or "cassette_mismatch" in text.lower():
            return CassetteMismatchCliError(text)
        return GatewayUnavailableCliError(text)
    return exc


def run_external_adapter_trial(
    *,
    adapter: Any,
    task: Mapping[str, Any],
    trial_index: int,
    benchmark: str,
    adapter_name: str,
    model: str,
    seed: int,
    max_steps: int,
    no_cache: bool,
    redactor: SecretRedactor,
    fault_rate: float = 0.0,
) -> tuple[TrajectoryIR, dict[str, Any]]:
    """Execute one trial against a real framework/subprocess adapter and domain tools."""

    task_id = str(task["task_id"])
    trace_id = hashlib.sha256(
        f"{benchmark}:{task_id}:{trial_index}:{seed}:{adapter_name}:{model}".encode()
    ).hexdigest()[:32]
    tau_task = task_tau2(task)

    async def execute() -> tuple[TrajectoryIR, dict[str, Any]]:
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
        try:
            for step_index in range(max_steps):
                request = StepRequest(
                    task_id=task_id,
                    step_index=step_index,
                    messages=messages,
                    tools=tools,
                    metadata={"seed": seed, "cache_bypassed": bool(no_cache)},
                )
                try:
                    response: StepResponse = await adapter.astep(request)
                except BaseException as exc:
                    mapped = _external_error(exc)
                    if mapped is exc:
                        raise
                    raise mapped from None
                if response.cost_usd is not None:
                    total_cost = (total_cost or 0.0) + float(response.cost_usd)
                calls = _calls_from_response(response, step_index)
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
                steps.append(
                    StepRecord(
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
                )
                if not calls:
                    break
            else:
                status = "max_steps_exceeded"
            meta_type = _ADAPTER_META.get(adapter_name, "callable")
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
            return trajectory, {"evaluation": evaluation, "cost": cost_result}
        finally:
            close = getattr(adapter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - best-effort adapter cleanup
                    pass

    return asyncio.run(execute())


_ADAPTER_META = {
    "callable": "callable",
    "langgraph": "langgraph",
    "openai_agents": "openai_agents",
    "stdio": "subprocess_stdio",
    "http": "subprocess_http",
}


def _calls_from_response(response: StepResponse, step_index: int) -> list[ToolCallRecord]:
    calls: list[ToolCallRecord] = []
    for pos, raw in enumerate(response.tool_calls):
        normalized = normalize_tool_call(raw, index=pos)
        if normalized is None:
            continue
        arguments = normalized.get("arguments")
        if not isinstance(arguments, Mapping):
            arguments = {}
        call_id = str(normalized.get("call_id") or f"call-{step_index}-{pos}")
        calls.append(
            ToolCallRecord(
                call_id=call_id,
                tool_name=str(normalized.get("name") or "tool"),
                arguments={str(key): value for key, value in arguments.items()},
            )
        )
    return calls


def assemble_eval_bundle(
    trajectories: Sequence[TrajectoryIR],
    *,
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
    extra_metadata: Mapping[str, Any] | None = None,
    snapshots: Mapping[str, Any] | None = None,
    artifacts: Sequence[Any] | None = None,
) -> EvalBundle:
    execution_metadata = dict(extra_metadata or {})
    execution_metadata["cli"] = dict(cli_meta)
    data: dict[str, Any] = {
        "trajectories": [traj.model_dump(mode="json") for traj in trajectories],
        "execution_metadata": redactor.redact_obj(execution_metadata),
    }
    if snapshots:
        data["snapshots"] = redactor.redact_obj(dict(snapshots))
    if artifacts:
        data["artifacts"] = redactor.redact_obj(list(artifacts))
    return EvalBundle.model_validate(data)
