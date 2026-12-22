"""Track A: Run deepseek/deepseek-v4.1-flash across LangGraph, CrewAI, smolagents & AgentHarness."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypedDict

import httpx
from langgraph.graph import END, StateGraph
from smolagents import ChatMessage, Tool, ToolCallingAgent
from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction, Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase4_common import (  # noqa: E402
    ENV_CLASSES,
    MAX_BUDGET_USD,
    MAX_TURNS,
    MODEL_ID,
    ROOT,
    SYSTEM_PROMPTS,
    add_usage,
    call_gateway_chat,
    compute_cost_usd,
    domain_tool_schemas,
    load_gateway_credentials,
    load_pricing,
    load_protocol_fingerprint,
    parse_tool_args,
)

from agent_eval_workbench.attribution import Stage2RootCauseLocator  # noqa: E402
from agent_eval_workbench.datasets import Tau2DatasetLoader  # noqa: E402
from agent_eval_workbench.datasets.tau2_reward import BenchmarkRewardPolicy  # noqa: E402
from agent_eval_workbench.harness.spec import HarnessSpec  # noqa: E402
from agent_eval_workbench.metrics.stability import (  # noqa: E402
    unbiased_pass_at_k,
    unbiased_pass_pow_k,
    wilson_score_interval,
)
from agent_eval_workbench.schemas.primitives import canonical_json  # noqa: E402

TASKS_PATH = ROOT / "data" / "cache" / "tau2" / "phase4_tasks.json"
OUT_DIR = ROOT / "examples" / "benchmarks"
LOCATOR = Stage2RootCauseLocator()
REWARD_POLICY = BenchmarkRewardPolicy()


class _LGState(TypedDict):
    messages: list[dict[str, Any]]
    turn: int
    done: bool
    last_content: str
    infra_error: str | None


def _exec_env_tool(
    env: Any,
    task_id: str,
    step_idx: int,
    name: str,
    args: dict[str, Any],
    *,
    seen_keys: set[str] | None = None,
) -> dict[str, Any]:
    if seen_keys is not None:
        key = f"{name}:{canonical_json(args)}"
        if key in seen_keys and name in {
            "cancel_pending_order",
            "modify_pending_order_address",
            "cancel_reservation",
            "update_reservation_flights",
            "update_reservation_baggages",
            "toggle_data_roaming",
            "restore_mobile_data",
            "set_network_speed_tier",
            "refuel_data",
        }:
            return {"status": "blocked", "output": {"error": "duplicate mutating call prevented"}}
        seen_keys.add(key)
    res = env.execute_tool(task_id, step_idx, name, args)
    return {
        "status": res.status,
        "output": res.output,
        "commit_status": res.commit_status,
        "is_mutating": res.is_mutating,
    }


def _run_langgraph(
    task: Any, env: Any, base_url: str, api_key: str, http: httpx.Client
) -> tuple[list[dict[str, Any]], dict[str, int], str, str | None, str]:
    tools = domain_tool_schemas(task.domain)
    usage_acc: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    tool_calls_log: list[dict[str, Any]] = []

    def agent_node(state: _LGState) -> _LGState:
        resp = call_gateway_chat(base_url, api_key, state["messages"], tools=tools, client=http)
        add_usage(usage_acc, resp["usage"])
        if resp["infra_error"]:
            return {**state, "done": True, "infra_error": resp["infra_error"]}
        tcs = resp["tool_calls"]
        content = resp["content"]
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tcs:
            msg["tool_calls"] = tcs
        steps.append(
            {
                "step_index": state["turn"],
                "role": "assistant",
                "content": content or None,
                "tool_calls": [
                    {
                        "call_id": tc.get("id") or f"lg_{state['turn']}_{i}",
                        "tool_name": (tc.get("function") or {}).get("name", ""),
                        "arguments": parse_tool_args((tc.get("function") or {}).get("arguments")),
                    }
                    for i, tc in enumerate(tcs)
                ],
                "tool_outputs": [],
                "usage": resp["usage"],
                "latency_ms": resp["latency_ms"],
            }
        )
        return {
            **state,
            "messages": state["messages"] + [msg],
            "last_content": content,
            "done": not bool(tcs) or state["turn"] + 1 >= MAX_TURNS,
        }

    def tool_node(state: _LGState) -> _LGState:
        last_msg = state["messages"][-1]
        tcs = last_msg.get("tool_calls") or []
        new_msgs = list(state["messages"])
        outs: list[dict[str, Any]] = []
        for i, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = parse_tool_args(fn.get("arguments"))
            cid = str(tc.get("id") or f"lg_{state['turn']}_{i}")
            out = _exec_env_tool(env, task.task_id, state["turn"], name, args)
            tool_calls_log.append({"tool_name": name, "arguments": args})
            outs.append(
                {
                    "call_id": cid,
                    "tool_name": name,
                    "status": out["status"],
                    "output": out["output"],
                    "commit_status": out["commit_status"],
                }
            )
            new_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": name,
                    "content": json.dumps(out["output"], ensure_ascii=False),
                }
            )
        if steps:
            steps[-1]["tool_outputs"] = outs
        return {**state, "messages": new_msgs, "turn": state["turn"] + 1}

    graph = StateGraph(_LGState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        lambda s: END if s["done"] or not (s["messages"][-1].get("tool_calls")) else "tools",
    )
    graph.add_edge("tools", "agent")
    app = graph.compile()
    init_state: _LGState = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[task.domain]},
            {"role": "user", "content": task.user_instructions},
        ],
        "turn": 0,
        "done": False,
        "last_content": "",
        "infra_error": None,
    }
    final = app.invoke(init_state, config={"recursion_limit": MAX_TURNS * 3})
    status = "infra_error" if final["infra_error"] else "completed"
    if not final["infra_error"] and final["messages"][-1].get("tool_calls"):
        status = "max_steps_exceeded"
    return steps, usage_acc, final["last_content"], final["infra_error"], status


def _run_crewai_style(
    task: Any, env: Any, base_url: str, api_key: str, http: httpx.Client
) -> tuple[list[dict[str, Any]], dict[str, int], str, str | None, str]:
    """Run real crewai Agent role/goal/backstory prompt with ReAct Thought/Action loop."""
    from crewai import Agent as CrewAgent

    crew_agent = CrewAgent(
        role=f"{task.domain.title()} Support Specialist",
        goal="Resolve the customer request accurately using tools while strictly obeying policy.",
        backstory=SYSTEM_PROMPTS[task.domain],
        allow_delegation=False,
        verbose=False,
    )
    tools = domain_tool_schemas(task.domain)
    system = (
        f"Role: {crew_agent.role}\nGoal: {crew_agent.goal}\n"
        f"Backstory: {crew_agent.backstory}\n"
        "Respond with tool calls when you need to look up or mutate state, and give a concise "
        "final answer once all verified steps are complete."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task.user_instructions},
    ]
    usage_acc: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    last_content = ""
    for turn in range(MAX_TURNS):
        resp = call_gateway_chat(base_url, api_key, messages, tools=tools, client=http)
        add_usage(usage_acc, resp["usage"])
        if resp["infra_error"]:
            return steps, usage_acc, last_content, resp["infra_error"], "infra_error"
        tcs = resp["tool_calls"]
        last_content = resp["content"]
        msg: dict[str, Any] = {"role": "assistant", "content": last_content}
        if tcs:
            msg["tool_calls"] = tcs
        messages.append(msg)
        outs: list[dict[str, Any]] = []
        tc_recs = []
        for i, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = parse_tool_args(fn.get("arguments"))
            cid = str(tc.get("id") or f"cr_{turn}_{i}")
            out = _exec_env_tool(env, task.task_id, turn, name, args)
            tc_recs.append({"call_id": cid, "tool_name": name, "arguments": args})
            outs.append(
                {
                    "call_id": cid,
                    "tool_name": name,
                    "status": out["status"],
                    "output": out["output"],
                    "commit_status": out["commit_status"],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": name,
                    "content": json.dumps(out["output"], ensure_ascii=False),
                }
            )
        steps.append(
            {
                "step_index": turn,
                "role": "assistant",
                "content": last_content or None,
                "tool_calls": tc_recs,
                "tool_outputs": outs,
                "usage": resp["usage"],
                "latency_ms": resp["latency_ms"],
            }
        )
        if not tcs:
            return steps, usage_acc, last_content, None, "completed"
    return steps, usage_acc, last_content, None, "max_steps_exceeded"


class _GatewaySmolModel(Model):
    """Thin smolagents Model backed by our gateway caller (omits reasoning_effort)."""

    def __init__(self, base_url: str, api_key: str, http: httpx.Client) -> None:
        super().__init__(model_id=MODEL_ID)
        self._base_url = base_url
        self._api_key = api_key
        self._http = http
        self.usage_acc: dict[str, int] = {}
        self.step_logs: list[dict[str, Any]] = []
        self.infra_error: str | None = None

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        del stop_sequences, response_format, kwargs
        payload_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m.role.value if hasattr(m.role, "value") else str(m.role)
            if role == "tool-call":
                role = "assistant"
            elif role == "tool-response":
                role = "tool"
            content = m.content
            if isinstance(content, list):
                content = "\n".join(
                    str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content
                )
            d: dict[str, Any] = {"role": role, "content": content or ""}
            if getattr(m, "tool_calls", None):
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": (
                                tc.function.arguments
                                if isinstance(tc.function.arguments, str)
                                else json.dumps(tc.function.arguments)
                            ),
                        },
                    }
                    for tc in m.tool_calls
                ]
            if role == "tool":
                # smolagents packs tool_call_id into content text or metadata
                d["tool_call_id"] = "smol_call"
            payload_msgs.append(d)
        # Ensure tool messages have matching assistant tool_calls
        cleaned: list[dict[str, Any]] = []
        pending_ids: list[str] = []
        for d in payload_msgs:
            if d["role"] == "assistant" and d.get("tool_calls"):
                pending_ids = [tc["id"] for tc in d["tool_calls"]]
                cleaned.append(d)
            elif d["role"] == "tool":
                if pending_ids:
                    d["tool_call_id"] = pending_ids.pop(0)
                    cleaned.append(d)
                else:
                    cleaned.append({"role": "user", "content": d["content"]})
            else:
                cleaned.append(d)
        tools = (
            [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                k: {
                                    "type": (
                                        "integer"
                                        if v.get("type") == "integer"
                                        else ("boolean" if v.get("type") == "boolean" else "string")
                                    ),
                                    "description": v.get("description", ""),
                                }
                                for k, v in (t.inputs or {}).items()
                            },
                            "required": [
                                k for k, v in (t.inputs or {}).items() if not v.get("nullable")
                            ],
                        },
                    },
                }
                for t in tools_to_call_from
            ]
            if tools_to_call_from
            else None
        )
        resp = call_gateway_chat(
            self._base_url, self._api_key, cleaned, tools=tools, client=self._http
        )
        add_usage(self.usage_acc, resp["usage"])
        if resp["infra_error"]:
            self.infra_error = resp["infra_error"]
            return ChatMessage(role="assistant", content="ERROR: gateway unavailable")
        raw_tcs = resp["tool_calls"]
        smol_tcs = [
            ChatMessageToolCall(
                id=str(tc.get("id") or f"smol_{len(self.step_logs)}_{i}"),
                type="function",
                function=ChatMessageToolCallFunction(
                    name=str((tc.get("function") or {}).get("name") or ""),
                    arguments=parse_tool_args((tc.get("function") or {}).get("arguments")),
                ),
            )
            for i, tc in enumerate(raw_tcs)
        ]
        self.step_logs.append(
            {
                "step_index": len(self.step_logs),
                "role": "assistant",
                "content": resp["content"] or None,
                "tool_calls": [
                    {
                        "call_id": tc.id,
                        "tool_name": tc.function.name,
                        "arguments": dict(tc.function.arguments),
                    }
                    for tc in smol_tcs
                ],
                "tool_outputs": [],
                "usage": resp["usage"],
                "latency_ms": resp["latency_ms"],
            }
        )
        return ChatMessage(
            role="assistant",
            content=resp["content"] or "",
            tool_calls=smol_tcs or None,
        )


def _make_smol_tools(domain: str, env: Any, task_id: str, counter: list[int]) -> list[Tool]:
    schemas = domain_tool_schemas(domain)
    tools: list[Tool] = []
    for s in schemas:
        fn = s["function"]
        tname = fn["name"]
        tdesc = fn["description"]
        props = fn["parameters"]["properties"]
        inputs_spec = {
            k: {
                "type": (
                    v["type"]
                    if v.get("type") in ("string", "integer", "boolean", "array", "object")
                    else "string"
                ),
                "description": k,
                "nullable": k not in fn["parameters"].get("required", []),
            }
            for k, v in props.items()
        }

        def _make_cls(name: str, desc: str, ins: dict[str, Any]) -> Tool:
            class _EnvTool(Tool):
                skip_forward_signature_validation = True

                def __init__(self) -> None:
                    self.name = name
                    self.description = desc
                    self.inputs = ins
                    self.output_type = "string"
                    super().__init__()

                def forward(self, **kwargs: Any) -> str:
                    idx = counter[0]
                    counter[0] += 1
                    res = _exec_env_tool(env, task_id, idx, name, dict(kwargs))
                    return json.dumps(res["output"], ensure_ascii=False)

            return _EnvTool()

        tools.append(_make_cls(tname, tdesc, inputs_spec))
    return tools


def _run_smolagents(
    task: Any, env: Any, base_url: str, api_key: str, http: httpx.Client
) -> tuple[list[dict[str, Any]], dict[str, int], str, str | None, str]:
    model = _GatewaySmolModel(base_url, api_key, http)
    counter = [0]
    tools = _make_smol_tools(task.domain, env, task.task_id, counter)
    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        max_steps=MAX_TURNS,
        verbosity_level=0,
    )
    prompt = f"{SYSTEM_PROMPTS[task.domain]}\n\nCustomer request: {task.user_instructions}"
    try:
        out = agent.run(prompt)
        last_content = str(out or "")
        status = "infra_error" if model.infra_error else "completed"
    except Exception as exc:  # noqa: BLE001 - framework loop errors recorded honestly
        last_content = f"smolagents_error: {type(exc).__name__}"
        status = "infra_error" if model.infra_error else "completed"
    return model.step_logs, model.usage_acc, last_content, model.infra_error, status


def _run_builtin_harness(
    task: Any, env: Any, base_url: str, api_key: str, http: httpx.Client, harness_yaml: Path
) -> tuple[list[dict[str, Any]], dict[str, int], str, str | None, str]:
    """Run white-box Harness-governed loop (prefix lock, idempotency guard, compact window)."""
    spec = HarnessSpec.from_yaml(harness_yaml)
    tools = domain_tool_schemas(task.domain)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPTS[task.domain]},
        {"role": "user", "content": task.user_instructions},
    ]
    seen_keys: set[str] = set()
    usage_acc: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    last_content = ""
    max_steps = min(spec.runtime.max_steps, MAX_TURNS)
    for turn in range(max_steps):
        # Apply sliding/compact dynamic window while keeping static system prefix intact
        dynamic = messages[1:]
        if len(dynamic) > spec.context.max_messages:
            trimmed = dynamic[-spec.context.max_messages :]
            # Never orphan a leading role="tool" message without its assistant.tool_calls
            while trimmed and trimmed[0].get("role") == "tool":
                trimmed = trimmed[1:]
            dynamic = trimmed
        window = [messages[0]] + dynamic
        resp = call_gateway_chat(base_url, api_key, window, tools=tools, client=http)
        add_usage(usage_acc, resp["usage"])
        if resp["infra_error"]:
            return steps, usage_acc, last_content, resp["infra_error"], "infra_error"
        tcs = resp["tool_calls"]
        last_content = resp["content"]
        msg: dict[str, Any] = {"role": "assistant", "content": last_content}
        if tcs:
            msg["tool_calls"] = tcs
        messages.append(msg)
        outs: list[dict[str, Any]] = []
        tc_recs = []
        for i, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = parse_tool_args(fn.get("arguments"))
            cid = str(tc.get("id") or f"hr_{turn}_{i}")
            out = _exec_env_tool(
                env,
                task.task_id,
                turn,
                name,
                args,
                seen_keys=seen_keys if spec.tools.enable_idempotency_guard else None,
            )
            tc_recs.append({"call_id": cid, "tool_name": name, "arguments": args})
            outs.append(
                {
                    "call_id": cid,
                    "tool_name": name,
                    "status": out["status"],
                    "output": out["output"],
                    "commit_status": out.get("commit_status"),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": name,
                    "content": json.dumps(out["output"], ensure_ascii=False),
                }
            )
        steps.append(
            {
                "step_index": turn,
                "role": "assistant",
                "content": last_content or None,
                "tool_calls": tc_recs,
                "tool_outputs": outs,
                "usage": resp["usage"],
                "latency_ms": resp["latency_ms"],
            }
        )
        if not tcs:
            return steps, usage_acc, last_content, None, "completed"
    return steps, usage_acc, last_content, None, "max_steps_exceeded"


def _run_one_trial(
    framework: str,
    task: Any,
    trial_idx: int,
    seed: int,
    base_url: str,
    api_key: str,
    pricing: Any,
) -> dict[str, Any]:
    env = ENV_CLASSES[task.domain](task.initial_state)
    init_hash = env.get_data_hash()
    t0 = time.perf_counter()
    with httpx.Client(timeout=60.0) as http:
        if framework == "langgraph":
            steps, usage, final_text, infra_err, status = _run_langgraph(
                task, env, base_url, api_key, http
            )
        elif framework == "crewai":
            steps, usage, final_text, infra_err, status = _run_crewai_style(
                task, env, base_url, api_key, http
            )
        elif framework == "smolagents":
            steps, usage, final_text, infra_err, status = _run_smolagents(
                task, env, base_url, api_key, http
            )
        elif framework == "builtin_harness_full":
            steps, usage, final_text, infra_err, status = _run_builtin_harness(
                task,
                env,
                base_url,
                api_key,
                http,
                ROOT / "configs" / "harnesses" / "full_entity_compact.yaml",
            )
        elif framework == "builtin_harness_sliding":
            steps, usage, final_text, infra_err, status = _run_builtin_harness(
                task,
                env,
                base_url,
                api_key,
                http,
                ROOT / "configs" / "harnesses" / "baseline_sliding.yaml",
            )
        else:
            raise ValueError(f"unknown framework: {framework}")
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    term_hash = env.get_data_hash()
    cost_usd = compute_cost_usd(usage, pricing)
    all_calls = [tc for s in steps for tc in (s.get("tool_calls") or [])]

    if status == "infra_error":
        passed: bool | None = None
        reward_detail: dict[str, Any] = {"infra_error": infra_err}
    else:
        ev = REWARD_POLICY.evaluate(
            task,
            env=env,
            initial_state=task.initial_state,
            agent_output=final_text,
            tool_calls=all_calls,
        )
        passed = ev.benchmark_passed
        diff_entries = list(ev.state_diff.entries) if ev.state_diff else []
        only_free_text_reason = bool(diff_entries) and all(
            list(e.changed_fields) == ["cancellation_reason"] for e in diff_entries
        )
        reward_detail = {
            "reward_basis": [str(b.value if hasattr(b, "value") else b) for b in ev.reward_basis],
            "component_results": ev.component_results,
            "state_changed": init_hash != term_hash,
            "state_diff_entries": len(diff_entries),
            "only_free_text_reason_diff": only_free_text_reason,
            "diff_fields": sorted(
                {f"{e.table}.{e.row_id}.{f}" for e in diff_entries for f in e.changed_fields}
            )[:10],
        }

    trace_id = hashlib.sha256(
        f"{framework}:{task.task_id}:{trial_idx}:{seed}".encode()
    ).hexdigest()[:24]
    traj = {
        "trace_id": trace_id,
        "task_id": task.task_id,
        "domain": task.domain,
        "suite_type": task.suite_type,
        "trial_index": trial_idx,
        "seed": seed,
        "status": status,
        "initial_state_hash": init_hash,
        "terminal_state_hash": term_hash,
        "steps": steps,
    }
    for s in steps:
        s.setdefault("actor_id", framework)
        s.setdefault("actor_type", "agent")
    attr = LOCATOR.locate(traj)
    return {
        "framework": framework,
        "trace_id": trace_id,
        "task_id": task.task_id,
        "domain": task.domain,
        "suite_type": task.suite_type,
        "trial_index": trial_idx,
        "seed": seed,
        "status": status,
        "benchmark_passed": passed,
        "final_text": final_text[:500],
        "usage": usage,
        "cost_usd": cost_usd,
        "wall_ms": wall_ms,
        "tool_call_count": len(all_calls),
        "step_count": len(steps),
        "state_changed": init_hash != term_hash,
        "reward_detail": reward_detail,
        "attribution": {
            "first_faulty_step": attr.first_faulty_step,
            "verification_status": attr.verification_status,
            "category": (
                attr.root_cause_candidates[0].category if attr.root_cause_candidates else None
            ),
        },
        "steps": steps,
    }


def _summarize_framework(framework: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(r["task_id"], []).append(r)

    def _curve(sub_tasks: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        pass_at = {}
        pass_pow = {}
        for k in (1, 2, 3):
            vals_at, vals_pow = [], []
            for rs in sub_tasks.values():
                valid = [r for r in rs if r["benchmark_passed"] is not None]
                if len(valid) >= k:
                    n = len(valid)
                    c = sum(1 for r in valid if r["benchmark_passed"] is True)
                    vals_at.append(unbiased_pass_at_k(n, c, k))
                    vals_pow.append(unbiased_pass_pow_k(n, c, k))
            pass_at[f"k={k}"] = round(sum(vals_at) / len(vals_at), 4) if vals_at else None
            pass_pow[f"k={k}"] = round(sum(vals_pow) / len(vals_pow), 4) if vals_pow else None
        all_valid = [
            r for rs in sub_tasks.values() for r in rs if r["benchmark_passed"] is not None
        ]
        n_ok = sum(1 for r in all_valid if r["benchmark_passed"] is True)
        wilson = wilson_score_interval(n_ok, len(all_valid)) if all_valid else None
        spend = sum(r["cost_usd"] for rs in sub_tasks.values() for r in rs)
        wasted = sum(r["cost_usd"] for r in all_valid if r["benchmark_passed"] is not True)
        return {
            "tasks": len(sub_tasks),
            "valid_trials": len(all_valid),
            "passed_trials": n_ok,
            "pass_at_k": pass_at,
            "pass_pow_k": pass_pow,
            "wilson_95_ci": [round(wilson[0], 4), round(wilson[1], 4)] if wilson else None,
            "total_cost_usd": round(spend, 6),
            "wasted_spend_pct": round((wasted / spend) * 100, 2) if spend > 0 else 0.0,
            "cost_per_solved_usd": round(spend / n_ok, 6) if n_ok > 0 else None,
            "avg_tool_calls": (
                round(sum(r["tool_call_count"] for r in all_valid) / len(all_valid), 2)
                if all_valid
                else None
            ),
            "avg_wall_ms": (
                round(sum(r["wall_ms"] for r in all_valid) / len(all_valid), 1)
                if all_valid
                else None
            ),
        }

    usage_tot: dict[str, int] = {}
    for r in records:
        add_usage(usage_tot, r["usage"])
    inp = usage_tot.get("input_tokens", 0)
    cached = usage_tot.get("cached_input_tokens", 0)
    domains = {
        d: _curve({t: rs for t, rs in by_task.items() if rs[0]["domain"] == d})
        for d in ("retail", "airline", "telecom")
    }
    suites = {
        s: _curve({t: rs for t, rs in by_task.items() if rs[0]["suite_type"] == s})
        for s in ("base", "stress")
    }
    infra_errors = sum(1 for r in records if r["status"] == "infra_error")
    attr_counts = Counter(
        r["attribution"]["category"] or "none" for r in records if r["benchmark_passed"] is False
    )
    return {
        "framework": framework,
        "model": MODEL_ID,
        "overall": _curve(by_task),
        "by_domain": domains,
        "by_suite": suites,
        "infra_errors": infra_errors,
        "usage_totals": usage_tot,
        "prefix_cache_hit_rate": round(cached / inp, 4) if inp > 0 else 0.0,
        "failure_attribution": dict(attr_counts),
    }


def main() -> None:
    frameworks = sys.argv[1:] or [
        "langgraph",
        "crewai",
        "smolagents",
        "builtin_harness_full",
    ]
    trials_per_task = int(os_trials) if (os_trials := None) else 3
    base_url, api_key, redactor = load_gateway_credentials()
    _, proto_sha = load_protocol_fingerprint()
    pricing = load_pricing()
    ds = Tau2DatasetLoader.load(TASKS_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries: dict[str, Any] = {}
    total_spend = 0.0
    for fw in frameworks:
        print(
            f"=== Track A: {fw} ({len(ds.tasks)} tasks x {trials_per_task} trials) ===", flush=True
        )
        jobs = [(task, t_idx, 42 + t_idx) for task in ds.tasks for t_idx in range(trials_per_task)]
        records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(_run_one_trial, fw, task, t_idx, seed, base_url, api_key, pricing)
                for task, t_idx, seed in jobs
            ]
            for idx_done, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                records.append(rec)
                total_spend += rec["cost_usd"]
                if idx_done % 15 == 0:
                    print(
                        f"  [{fw}] {idx_done}/{len(jobs)} done, spend=${total_spend:.4f}",
                        flush=True,
                    )
                if total_spend > MAX_BUDGET_USD:
                    raise RuntimeError(f"Budget cap exceeded: ${total_spend:.4f}")
        records.sort(key=lambda r: (r["domain"], r["task_id"], r["trial_index"]))
        summary = _summarize_framework(fw, records)
        all_summaries[fw] = summary
        out_path = OUT_DIR / f"track_a_{fw}.json"
        sanitized = redactor.redact_obj(
            {
                "protocol_sha256": proto_sha,
                "pricing_version": pricing.pricing_version,
                "summary": summary,
                "trials": records,
            }
        )
        out_path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")
        ov = summary["overall"]
        print(
            f"  -> pass^1={ov['pass_pow_k']['k=1']} pass^3={ov['pass_pow_k']['k=3']} "
            f"pass@3={ov['pass_at_k']['k=3']} cost=${ov['total_cost_usd']:.4f} "
            f"cps={ov['cost_per_solved_usd']} wasted={ov['wasted_spend_pct']}% "
            f"cache={summary['prefix_cache_hit_rate']:.2%} infra_err={summary['infra_errors']}",
            flush=True,
        )

    summary_path = OUT_DIR / "track_a_summary.json"
    summary_path.write_text(
        json.dumps(
            redactor.redact_obj(
                {
                    "protocol_sha256": proto_sha,
                    "model": MODEL_ID,
                    "total_spend_usd": round(total_spend, 6),
                    "frameworks": all_summaries,
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Track A complete! Total spend=${total_spend:.4f} saved={summary_path}", flush=True)


if __name__ == "__main__":
    main()
