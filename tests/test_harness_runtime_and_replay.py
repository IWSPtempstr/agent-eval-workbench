"""T-009 tests for HarnessRuntime, StepCheckpoint, and ReplayEngine."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_eval_workbench import harness as h
from agent_eval_workbench import replay as rp
from agent_eval_workbench import sandbox as sb

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
SCHEMA["additionalProperties"] = False
BUDGET0 = {"spent_usd": 0.0, "reserved_usd": 0.0, "max_budget_usd": 1.0}
CIRCUIT0 = {
    "step_count": 0,
    "elapsed_wall_time_s": 0.0,
    "last_tool_signature": None,
    "consecutive_repeat_count": 0,
}


def _spec(**kw):
    cd = {"strategy": kw.get("strategy", "raw_append"), "max_messages": 20}
    cd.update(max_chars=4096, offload_threshold_chars=2048)
    rd = {"max_steps": kw.get("max_steps", 10)}
    rd["max_wall_time_s"] = kw.get("max_wall_time_s", 120.0)
    rd["max_agent_cost_usd"] = kw.get("max_agent_cost_usd", 1.0)
    rd["loop_stall_threshold"] = kw.get("loop_stall_threshold", 3)
    mem = h.MemoryPolicySpec(isolation_mode="clean_room")
    sd = {"name": "test-harness", "version": "1.0.0", "memory": mem}
    sd.update(context=h.ContextPolicySpec(**cd), runtime=h.RuntimePolicySpec(**rd))
    return h.HarnessSpec(**sd)


def _tool(name="bump", handler=None, schema=None, risk="read_only"):
    if handler is None:

        def handler(args):
            return {"echo": args.get("n", 0)}

    d = {"name": name, "description": "test tool", "risk_level": risk, "handler": handler}
    d["input_schema"] = SCHEMA if schema is None else schema
    return h.ToolDefinition(**d)


def _counter_tool(sandbox):
    def bump(args):
        sandbox.state["counter"] = sandbox.state.get("counter", 0) + args["n"]
        return {"counter": sandbox.state["counter"]}

    return _tool("bump", handler=bump)


def _call(name, args, cid="c1"):
    return {"call_id": cid, "tool_name": name, "arguments": args}


def _tool_response(name, args, cid="c1"):
    return {"content": None, "tool_calls": [_call(name, args, cid)]}


def _text(content, cost=None):
    if cost is None:
        return {"content": content}
    return {"content": content, "cost_usd": cost}


def _fake_sk():
    return "s" + "k-" + "abcdefghijklmnop"


def test_budget_guard_gather_never_penetrates_max() -> None:
    guard = h.ConcurrentBudgetGuard(1.0)

    async def attempt():
        rid = await guard.reserve(0.2)
        await asyncio.sleep(0)
        await guard.settle(rid, 0.2)
        return rid

    async def scenario():
        return await asyncio.gather(*(attempt() for _ in range(10)), return_exceptions=True)

    results = asyncio.run(scenario())
    ok = [item for item in results if not isinstance(item, Exception)]
    errors = [item for item in results if isinstance(item, Exception)]
    assert len(ok) == 5 and all(isinstance(exc, h.BudgetExceededError) for exc in errors)
    assert guard.spent_usd == pytest.approx(1.0)
    assert guard.spent_usd <= guard.max_agent_cost_usd and guard.reserved_usd == 0.0
    snap = guard.snapshot_state()
    restored = h.ConcurrentBudgetGuard(1.0)
    restored.restore_state(snap)
    assert restored.snapshot_state() == snap

    async def release_flow():
        g = h.ConcurrentBudgetGuard(1.0)
        rid = await g.reserve(0.4)
        await g.release(rid)
        return g

    released = asyncio.run(release_flow())
    assert released.reserved_usd == 0.0 and released.spent_usd == 0.0


def test_circuit_breakers_map_to_exact_trajectory_statuses() -> None:
    lookup = _tool("lookup", handler=lambda args: {"ok": True}, schema={})
    call = _call("lookup", {})

    async def always_call():
        return {"content": None, "tool_calls": [call]}

    rt_max = h.HarnessRuntime(_spec(max_steps=1), tools=[lookup], trace_id="trace-maxstep-00001")
    res_max = asyncio.run(rt_max.run(always_call))
    assert res_max.trajectory.status == "max_steps_exceeded"
    assert len(res_max.trajectory.steps) == 1

    clock = {"now": 0.0}

    async def slow_response(messages=None, step_index=None, **kwargs):
        clock["now"] += 1.0
        return {"content": "late"}

    rt_wall = h.HarnessRuntime(
        _spec(max_wall_time_s=0.01),
        clock=lambda: clock["now"],
        trace_id="trace-walltime-00001",
    )
    res_wall = asyncio.run(rt_wall.run(slow_response))
    assert res_wall.trajectory.status == "wall_time_exceeded"

    rt_cost = h.HarnessRuntime(_spec(max_agent_cost_usd=0.5), trace_id="trace-cost-000001")

    async def costly(messages=None, step_index=None, **kwargs):
        return _text("expensive", cost=1.0)

    res_cost = asyncio.run(rt_cost.run(costly))
    assert res_cost.trajectory.status == "cost_budget_exceeded"
    assert rt_cost.budget_guard.spent_usd <= 0.5

    rt_loop = h.HarnessRuntime(
        _spec(loop_stall_threshold=3, max_steps=10),
        tools=[lookup],
        trace_id="trace-loopstall-0001",
    )
    res_loop = asyncio.run(rt_loop.run(always_call))
    assert res_loop.trajectory.status == "loop_stall_halted"
    assert len(res_loop.trajectory.steps) == 3

    breaker = h.CircuitBreaker(
        max_steps=2, max_wall_time_s=1.0, max_agent_cost_usd=1.0, loop_stall_threshold=2
    )
    assert breaker.trip_guardrail("policy") == "guardrail_halted"
    snap = breaker.snapshot_state()
    other = h.CircuitBreaker(
        max_steps=20, max_wall_time_s=10.0, max_agent_cost_usd=5.0, loop_stall_threshold=5
    )
    other.restore_state(snap)
    assert other.snapshot_state() == snap


def test_checkpoint_roundtrip_restore_redaction_and_tamper(tmp_path: Path) -> None:
    spec = _spec()
    cfg = sb.SimulatorConfig(model_name="sim", prompt_version="v1")
    simulator = sb.DeterministicUserSimulator(cfg, scripted_turns=["first", "second"])
    asyncio.run(simulator.next_turn(None))
    chaos = sb.ChaosCase(
        fault_type=sb.FaultType.HTTP_503, tool_name="bump", phase="before", task_id="t-ckpt"
    )
    injector = sb.DeterministicFaultInjector(seed="fault-seed", chaos_cases=[chaos])
    rt_kw = {"task_id": "t-ckpt", "trace_id": "trace-checkpoint-0001", "seed": 7}
    runtime = h.HarnessRuntime(
        spec,
        system_prompt="sys",
        tool_schema={"tools": ["bump"]},
        initial_db_state={"orders": {"o1": {"status": "pending"}}},
        user_simulator=simulator,
        fault_injector=injector,
        **rt_kw,
    )
    runtime.context_manager.add_message("user", "hello checkpoint")
    runtime.memory_manager.working_memory.set("slot", {"value": 3})
    runtime.idempotency_ledger.claim("idem-1", "bump", "a" * 64)
    runtime.idempotency_ledger.record_outcome("idem-1", "committed", "ok", {"done": True})
    runtime.fault_injector.before_tool_call("t-ckpt", 0, "bump", attempt=1)
    runtime.circuit_breaker.record_step()
    runtime.circuit_breaker.record_elapsed(0.25)
    runtime.circuit_breaker.record_tool_call("bump", {"n": 1})

    async def spend():
        rid = await runtime.budget_guard.reserve(0.3)
        await runtime.budget_guard.settle(rid, 0.2)

    asyncio.run(spend())
    ckpt = runtime.capture_checkpoint(0, checkpoint_ref="ckpt://trace-checkpoint-0001/0")
    assert isinstance(ckpt, h.StepCheckpoint)
    assert ckpt.budget_state["spent_usd"] == pytest.approx(0.2)
    assert ckpt.circuit_breaker_state["step_count"] == 1
    assert ckpt.simulator_state is not None and ckpt.fault_cursor["event_count"] == 1
    assert ckpt.checkpoint_sha256 == ckpt.compute_checkpoint_sha256()

    memory_store = h.CheckpointStore()
    assert ckpt.checkpoint_ref not in memory_store
    ref = memory_store.put(ckpt)
    assert ref in memory_store and memory_store.get(ref) == ckpt
    assert memory_store.get(ref) is not ckpt
    dir_store = h.CheckpointStore(tmp_path)
    assert dir_store.put(ckpt) == ref
    reloaded = h.CheckpointStore(tmp_path).get(ref)
    assert reloaded == ckpt

    simulator2 = sb.DeterministicUserSimulator(cfg, scripted_turns=["first", "second"])
    restored = h.HarnessRuntime(
        spec,
        system_prompt="sys",
        tool_schema={"tools": ["bump"]},
        user_simulator=simulator2,
        **rt_kw,
    )
    restored.restore_from_checkpoint(reloaded)
    assert restored.sandbox.get_state() == ckpt.db_state
    assert restored.budget_guard.snapshot_state() == ckpt.budget_state
    assert restored.circuit_breaker.snapshot_state() == ckpt.circuit_breaker_state
    assert restored.idempotency_ledger.snapshot_state() == ckpt.idempotency_state
    assert restored.fault_injector.snapshot_cursor() == ckpt.fault_cursor
    assert restored.simulator.snapshot_state() == ckpt.simulator_state
    assert restored.memory_manager.snapshot_state().model_dump(mode="json") == ckpt.memory_state
    assert restored.context_manager.messages == runtime.context_manager.messages
    assert asyncio.run(simulator2.next_turn()).content == "second"

    raw = ckpt.model_dump(mode="json")
    for key, value in (("db_state", {"tampered": True}), ("checkpoint_sha256", "0" * 64)):
        bad = copy.deepcopy(raw)
        bad[key] = value
        with pytest.raises((ValidationError, ValueError)):
            h.StepCheckpoint.model_validate(bad)
    path = next(tmp_path.glob("checkpoint_*.json"))
    disk = json.loads(path.read_text())
    disk["step_index"] = 99
    path.write_text(json.dumps(disk))
    with pytest.raises((h.CheckpointIntegrityError, ValidationError, ValueError)):
        h.CheckpointStore(tmp_path).get(ref)

    secret = _fake_sk()
    secret_kw = {"checkpoint_ref": "ckpt://secret/0", "step_index": 0}
    secret_kw.update(trace_id="trace-secret-000001", db_state={"note": secret})
    secret_kw.update(context_state={}, memory_state={}, artifact_state={})
    secret_kw.update(idempotency_state={}, fault_cursor={}, budget_state=BUDGET0)
    secret_kw["circuit_breaker_state"] = CIRCUIT0
    secret_dir = tmp_path / "secrets"
    secret_store = h.CheckpointStore(secret_dir)
    secret_store.put(h.StepCheckpoint(**secret_kw))
    stored_secret = secret_store.get("ckpt://secret/0")
    assert secret not in stored_secret.db_state["note"]
    assert "REDACTED" in stored_secret.db_state["note"]
    assert secret not in next(secret_dir.glob("checkpoint_*.json")).read_text()


def test_runtime_emits_valid_trajectory_bundle_and_cassette(tmp_path: Path) -> None:
    events = []
    hooks = h.RuntimeHooks(
        on_step_start=lambda payload: events.append(("start", payload["step_index"])),
        on_step_end=lambda payload: events.append(("end", payload["step_index"])),
        on_checkpoint_saved=lambda payload: events.append(("ckpt", payload["checkpoint_ref"])),
    )
    runtime = h.HarnessRuntime(
        _spec(),
        tools=[_tool("bump")],
        hooks=hooks,
        system_prompt="sys",
        trace_id="runtime-trace-00001",
        task_id="task-runtime",
        seed=3,
    )
    responses = [_tool_response("bump", {"n": 2}, "call_1"), _text("done")]
    result = asyncio.run(runtime.run(responses))
    trajectory = result.trajectory
    bundle = result.bundle
    assert trajectory.schema_version == "1.2.0" and trajectory.status == "completed"
    assert trajectory.trace_id == "runtime-trace-00001" and len(trajectory.steps) == 2
    assert trajectory.capabilities.has_step_checkpoints is True
    assert trajectory.capabilities.supports_replay is True
    assert trajectory.capabilities.has_token_usage is False
    assert trajectory.usage_ledgers is None and trajectory.steps[0].tokens is None
    assert trajectory.steps[0].tool_outputs[0].output == {"echo": 2}
    assert trajectory.steps[1].content == "done"
    refs = trajectory.checkpoint_refs
    assert trajectory.check_checkpoint_refs(runtime.checkpoint_store) is True
    assert all(ref in bundle.snapshots and ref in runtime.checkpoint_store for ref in refs)
    assert result.trajectory_ir is trajectory and result.bundle is bundle
    assert [event[0] for event in events].count("start") == 2
    assert [event[0] for event in events].count("ckpt") >= 2
    cassette = sb.CassetteStore(tmp_path, checkpoint_index=runtime.checkpoint_store)
    key = cassette.put(bundle)
    loaded = cassette.get_model(key)
    assert loaded.bundle_id == key and loaded.trajectories[0].trace_id == trajectory.trace_id
    assert cassette.verify_bundle(key)


def test_exact_replay_divergence_and_stateful_resume() -> None:
    spec = _spec()
    trace_id = "replay-trace-000001"
    sandbox = sb.StatefulSandbox({"counter": 0})
    tool = _counter_tool(sandbox)
    responses = [
        _tool_response("bump", {"n": 1}, "c1"),
        _tool_response("bump", {"n": 1}, "c2"),
        _text("done"),
    ]
    runtime = h.HarnessRuntime(
        spec,
        tools=[tool],
        sandbox=sandbox,
        system_prompt="sys",
        tool_schema={},
        trace_id=trace_id,
        task_id="task-replay",
    )

    result = asyncio.run(runtime.run(responses))
    bundle, store, trajectory = result.bundle, runtime.checkpoint_store, result.trajectory
    assert trajectory.status == "completed" and len(trajectory.steps) == 3
    recorded = {str(index): responses[index] for index in range(3)}

    def engine_for(new_sandbox, **extra):
        return rp.ReplayEngine(
            harness_spec=spec,
            tools=[_counter_tool(new_sandbox)],
            sandbox=new_sandbox,
            system_prompt="sys",
            tool_schema={},
            **extra,
        )

    engine = engine_for(sb.StatefulSandbox({"counter": 0}))
    exact = asyncio.run(
        engine.exact_replay(bundle, trace_id, 1, store, [recorded["1"], recorded["2"]])
    )
    assert exact.replay_mode == "exact_replay"
    assert exact.passed is True and exact.success is True
    assert exact.replay_from_step == 1
    assert exact.checkpoint_ref == trajectory.steps[0].checkpoint_ref
    assert exact.replay_trajectory is not None and len(exact.replay_trajectory.steps) == 3
    assert exact.replay_trajectory.steps[0].content == trajectory.steps[0].content
    assert exact.replay_trajectory.steps[1].tool_outputs[0].output == {"counter": 2}
    assert exact.replay_trajectory.steps[2].content == "done" and exact.replay_bundle_id

    diverged = copy.deepcopy(recorded)
    diverged["2"] = {"content": "tampered final"}
    mismatch = asyncio.run(
        engine_for(sb.StatefulSandbox({"counter": 0})).exact_replay(
            bundle, trace_id, 1, store, diverged
        )
    )
    assert mismatch.passed is False and mismatch.success is False
    assert mismatch.status == "mismatch" and mismatch.error is not None
    assert mismatch.diff_summary and mismatch.diff_summary["steps"]
    with pytest.raises(rp.CassetteMismatchError):
        asyncio.run(
            engine_for(sb.StatefulSandbox({"counter": 0})).exact_replay(
                bundle, trace_id, 1, store, diverged, raise_on_mismatch=True
            )
        )

    resume_sandbox = sb.StatefulSandbox({"counter": 0})
    resume_engine = rp.ReplayEngine(harness_spec=spec, system_prompt="sys", tool_schema={})
    resume_responses = [_tool_response("bump", {"n": 5}, "r1"), _text("resumed")]
    resumed = asyncio.run(
        resume_engine.stateful_resume(
            bundle,
            trace_id,
            1,
            store,
            resume_responses,
            tools=[_counter_tool(resume_sandbox)],
            sandbox=resume_sandbox,
        )
    )
    assert resumed.replay_mode == "stateful_resume"
    assert resumed.passed is True and resumed.success is True
    assert resumed.status == "completed" and resumed.replay_from_step == 1
    assert resumed.trajectory is not None and resumed.replay_trajectory is not None
    steps = resumed.replay_trajectory.steps
    assert len(steps) == 3 and steps[0].step_index == 0 and steps[1].step_index == 1
    assert steps[1].tool_outputs[0].output == {"counter": 6}
    assert steps[2].content == "resumed" and resumed.replay_bundle_id
    assert resume_engine.last_bundle is not None
    assert resumed.replay_trajectory.check_checkpoint_refs(resume_engine.last_bundle.snapshots)
