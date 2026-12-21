"""Phase 1C targeted fix regressions covering P1-01..P1-05 and P2-01..P2-03."""

from __future__ import annotations

import asyncio
import copy
import threading
from pathlib import Path

import pytest

from agent_eval_workbench import harness as h
from agent_eval_workbench import replay as rp
from agent_eval_workbench.schemas import trajectory as tr

REPO_ROOT = Path(__file__).resolve().parents[1]


def _spec() -> h.HarnessSpec:
    ctx = {"strategy": "raw_append", "max_messages": 10, "max_chars": 4096}
    return h.HarnessSpec(
        name="phase1c",
        version="1.0.0",
        context=h.ContextPolicySpec(**ctx, offload_threshold_chars=2048),
    )


def test_p1_01_memory_manager_gates_direct_procedural_writes() -> None:
    clean = h.MemoryManager(
        h.MemoryPolicySpec(isolation_mode="clean_room", enable_l3_procedural=True)
    )
    with pytest.raises(h.MemoryContaminationError):
        clean.procedural_memory.record(task_id="eval-1", split="eval", content="bad")
    assert clean.procedural_memory.list_entries() == []

    policy = h.MemoryPolicySpec(isolation_mode="continual_ablation", enable_l3_procedural=True)
    preloaded = h.ProceduralMemory()
    continual = h.MemoryManager(
        policy,
        train_task_ids=("train-1",),
        eval_task_ids=("eval-1",),
        procedural_memory=preloaded,
    )
    for task_id, split in (("eval-1", "eval"), ("eval-1", "train"), ("train-1", "eval")):
        with pytest.raises(h.MemoryContaminationError):
            continual.procedural_memory.record(task_id=task_id, split=split, content="bad")
    assert continual.procedural_memory.list_entries() == []
    assert preloaded.list_entries() == []


def test_p1_02_idempotency_claim_is_atomic_across_threads() -> None:
    ledger = h.IdempotencyLedger()
    workers = 12
    barrier = threading.Barrier(workers)
    lock = threading.Lock()
    claims: list[h.IdempotencyRecord] = []
    errors: list[Exception] = []

    def worker() -> None:
        barrier.wait()
        try:
            record = ledger.claim("shared-key", "submit_order", "a" * 64)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)
        else:
            with lock:
                claims.append(record)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(claims) == 1 and claims[0].status == "pending"
    assert len(errors) == workers - 1
    assert all(isinstance(exc, h.IdempotencyPendingError) for exc in errors)
    stored = ledger.get("shared-key")
    assert stored is not None and stored.status == "pending"


def test_p1_03_runtime_releases_budget_reservation_on_model_error() -> None:
    runtime = h.HarnessRuntime(_spec(), trace_id="trace-p103", estimated_step_cost_usd=0.25)

    async def failing_responder(*args, **kwargs):
        raise RuntimeError("model backend unavailable")

    with pytest.raises(RuntimeError, match="model backend unavailable"):
        asyncio.run(runtime.run(failing_responder))
    assert runtime.budget_guard.reserved_usd == 0.0
    assert runtime.budget_guard.spent_usd == 0.0


def test_p1_04_restore_checkpoint_rejects_spec_hash_mismatch_without_mutation() -> None:
    spec_a = _spec()
    spec_b = spec_a.model_copy(update={"name": "phase1c-other"})
    assert spec_a.spec_sha256 != spec_b.spec_sha256
    source = h.HarnessRuntime(spec_a, trace_id="trace-p104-source")
    checkpoint = source.capture_checkpoint(0, checkpoint_ref="ckpt://trace-p104-source/0")

    target = h.HarnessRuntime(
        spec_b, trace_id="trace-p104-target", initial_db_state={"orders": {"o_1": "open"}}
    )
    target.context_manager.add_message("user", "keep me")
    target.memory_manager.working_memory.set("slot", {"n": 1})
    before = {
        "messages": target.context_manager.messages,
        "context": target.context_manager.snapshot_state(),
        "memory": target.memory_manager.snapshot_state().model_dump(mode="json"),
        "sandbox": target.sandbox.get_state(),
        "budget": target.budget_guard.snapshot_state(),
        "circuit": target.circuit_breaker.snapshot_state(),
    }
    with pytest.raises(ValueError, match="harness spec sha256"):
        target.restore_from_checkpoint(checkpoint)
    assert target.context_manager.messages == before["messages"]
    assert target.context_manager.snapshot_state() == before["context"]
    assert target.memory_manager.snapshot_state().model_dump(mode="json") == before["memory"]
    assert target.sandbox.get_state() == before["sandbox"]
    assert target.budget_guard.snapshot_state() == before["budget"]
    assert target.circuit_breaker.snapshot_state() == before["circuit"]
    assert target._restored is False


def test_p1_05_retail_order_entities_survive_entity_anchored_compaction() -> None:
    path = REPO_ROOT / "configs" / "harnesses" / "full_entity_compact.yaml"
    spec = h.HarnessSpec.from_yaml(path)
    assert spec.context.strategy == "entity_anchored_compaction"
    assert tuple(spec.context.protected_entity_patterns) == h.DEFAULT_PROTECTED_ENTITY_PATTERNS
    compacting = spec.context.model_copy(update={"max_messages": 2})

    for example in ("order_id=o_1002", "order:o_1002", "#W1234567"):
        manager = h.ContextManager(compacting, system_prompt="sys")
        manager.add_message("user", f"please inspect {example} now")
        manager.add_message("user", "padding one")
        manager.add_message("user", "padding two")
        assert manager.compaction_events
        assert example in (manager.compacted_summary or "")

    manager = h.ContextManager(compacting, system_prompt="sys")
    manager.add_message("user", "order_id=o_1002 belongs to customer_id=cust_123")
    before_text = "\n".join(message.content for message in manager.messages)
    assert "order_id=o_1002" in before_text and "customer_id=cust_123" in before_text
    manager.add_message("user", "padding one")
    manager.add_message("user", "padding two")
    assert manager.compaction_events
    summary = manager.compacted_summary or ""
    assert "order_id=o_1002" in summary and "customer_id=cust_123" in summary
    assert set(manager.anchored_entities) >= {"order_id=o_1002", "customer_id=cust_123"}
    rendered = manager.render()
    assert "order_id=o_1002" in (rendered.compacted_summary or "")
    assert "customer_id=cust_123" in (rendered.compacted_summary or "")


def test_p2_01_budget_guard_strictly_rejects_float_overshoot() -> None:
    guard = h.ConcurrentBudgetGuard(1.0)
    with pytest.raises(h.BudgetExceededError):
        asyncio.run(guard.reserve(1.0 + 5e-13))
    assert guard.reserved_usd == 0.0 and guard.spent_usd == 0.0

    reservation_id = asyncio.run(guard.reserve(1.0))
    assert reservation_id == "res-000001"
    assert guard.reserved_usd == 1.0 and guard.available_usd == 0.0
    asyncio.run(guard.release(reservation_id))
    assert guard.reserved_usd == 0.0


def test_p2_02_budget_guard_restore_preserves_reservation_ids() -> None:
    async def scenario() -> None:
        guard = h.ConcurrentBudgetGuard(1.0)
        first = await guard.reserve(0.3)
        second = await guard.reserve(0.2)
        state = guard.snapshot_state()
        assert state["reservations"] == {first: 0.3, second: 0.2}

        restored = h.ConcurrentBudgetGuard(1.0)
        restored.restore_state(copy.deepcopy(state))
        assert restored.reserved_usd == pytest.approx(0.5)
        await restored.settle(first, 0.25)
        await restored.release(second)
        assert restored.spent_usd == pytest.approx(0.25)
        assert restored.reserved_usd == 0.0
        assert restored.snapshot_state()["reservations"] == {}

        restored_again = h.ConcurrentBudgetGuard(1.0)
        restored_again.restore_state(copy.deepcopy(state))
        await restored_again.release(first)
        await restored_again.settle(second, 0.2)
        assert restored_again.spent_usd == pytest.approx(0.2)
        assert restored_again.reserved_usd == 0.0

    asyncio.run(scenario())


def test_p2_03_replay_merge_preserves_other_bundle_trajectories() -> None:
    spec = _spec()
    runtime_a = h.HarnessRuntime(spec, trace_id="trace-p203-aaaaaa", task_id="task-a")
    result_a = asyncio.run(runtime_a.run(["answer-a"]))
    runtime_b = h.HarnessRuntime(spec, trace_id="trace-p203-bbbbbb", task_id="task-b")
    result_b = asyncio.run(runtime_b.run(["answer-b"]))
    bundle = tr.EvalBundle(
        trajectories=[result_a.trajectory, result_b.trajectory],
        snapshots={**result_a.bundle.snapshots, **result_b.bundle.snapshots},
        cassette=result_a.bundle.cassette,
        artifacts=result_a.bundle.artifacts,
        execution_metadata=result_a.bundle.execution_metadata,
    )

    engine = rp.ReplayEngine(harness_spec=spec)
    resumed = asyncio.run(
        engine.stateful_resume(
            bundle, "trace-p203-aaaaaa", 0, runtime_a.checkpoint_store, ["answer-a-again"]
        )
    )
    assert resumed.success is True and resumed.status == "completed"
    assert engine.last_bundle is not None
    other = [t for t in engine.last_bundle.trajectories if t.trace_id == "trace-p203-bbbbbb"]
    assert len(other) == 1 and other[0].steps[0].content == "answer-b"
    trace_ids = {t.trace_id for t in engine.last_bundle.trajectories}
    assert resumed.replay_trace_id in trace_ids and len(engine.last_bundle.trajectories) == 3


def test_p101_shared_procedural_memory_cannot_bypass_clean_room() -> None:
    shared = h.ProceduralMemory()
    clean = h.MemoryManager(
        h.MemoryPolicySpec(isolation_mode="clean_room", enable_l3_procedural=False),
        procedural_memory=shared,
    )
    continual = h.MemoryManager(
        h.MemoryPolicySpec(isolation_mode="continual_ablation", enable_l3_procedural=True),
        train_task_ids=("train-1",),
        eval_task_ids=("eval-1",),
        procedural_memory=shared,
    )
    with pytest.raises(h.MemoryContaminationError):
        clean.procedural_memory.record(task_id="train-1", split="train", content="bypass")
    entry = continual.procedural_memory.record(task_id="train-1", split="train", content="ok")
    assert entry.task_id == "train-1"
    with pytest.raises(h.MemoryContaminationError):
        clean.procedural_memory.record(task_id="train-1", split="train", content="still blocked")


def test_p106_restored_budget_guard_never_collides_reservation_ids() -> None:
    guard = h.ConcurrentBudgetGuard(1.0)
    r1 = asyncio.run(guard.reserve(0.3))
    r2 = asyncio.run(guard.reserve(0.2))
    snap = guard.snapshot_state()

    restored = h.ConcurrentBudgetGuard(1.0)
    restored.restore_state(snap)
    r3 = asyncio.run(restored.reserve(0.1))
    assert r3 not in {r1, r2}
    snap_after = restored.snapshot_state()
    assert len(snap_after["reservations"]) == 3
    assert snap_after["reserved_usd"] == pytest.approx(sum(snap_after["reservations"].values()))
    assert snap_after["reserved_usd"] == pytest.approx(0.6)


def test_p201a_budget_settle_rejects_overshoot_above_max() -> None:
    guard = h.ConcurrentBudgetGuard(1.0)
    rid = asyncio.run(guard.reserve(1.0))
    with pytest.raises(h.BudgetExceededError):
        asyncio.run(guard.settle(rid, 1.0 + 5e-13))
    assert guard.spent_usd == 0.0 and guard.reserved_usd == 1.0
