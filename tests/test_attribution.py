"""Tests for Stage 1 constraints, Stage 2 locator, Who&When loader, and benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_eval_workbench.attribution import (
    AGENT_RX_CATEGORIES,
    INV_BUDGET_EXHAUSTED,
    INV_ENTITY_INVENTION_OR_LOSS,
    INV_GUARDRAIL_TRIGGERED,
    INV_INVALID_INVOCATION,
    INV_PREMATURE_UNVERIFIED_TERMINATION,
    INV_REASONING_ACTION_MISMATCH,
    INV_SIMULATOR_OR_SYSTEM_FAILURE,
    INV_STEP_REPETITION_LOOP,
    MAST_BASE_CODES,
    MAST_FAILURE_MODES,
    MAST_TO_AGENT_RX,
    RULE_PRIORITY_TABLE,
    GuardCheckedConstraintEngine,
    RootCauseCategory,
    Stage2RootCauseLocator,
    evaluate_who_and_when,
    mast_codes_for_categories,
    resolve_mast_codes,
)
from agent_eval_workbench.datasets import (
    WhoAndWhenDataset,
    WhoAndWhenLoader,
    WhoAndWhenSample,
    assert_no_ground_truth_leak,
)
from agent_eval_workbench.schemas import AttributionResult, TrajectoryIR

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "who_and_when_sample.json"
INV_BUDGET = INV_BUDGET_EXHAUSTED
INV_ENTITY = INV_ENTITY_INVENTION_OR_LOSS
INV_GUARD = INV_GUARDRAIL_TRIGGERED
INV_INVALID = INV_INVALID_INVOCATION
INV_MISMATCH = INV_REASONING_ACTION_MISMATCH
INV_PREM = INV_PREMATURE_UNVERIFIED_TERMINATION
INV_REPEAT = INV_STEP_REPETITION_LOOP
INV_SYS = INV_SIMULATOR_OR_SYSTEM_FAILURE
BAD_LABELS = {"mistake_agent", "mistake_step", "mistake_reason", "ground_truth", "is_corrected"}
CAPS = dict.fromkeys(
    (
        "has_environment_state",
        "has_step_checkpoints",
        "has_token_usage",
        "has_cost_ledger",
        "supports_replay",
    ),
    False,
) | {"supports_actor_attribution": True}
BASE_TRACE = {
    "schema_version": "1.2.0",
    "trace_id": "a" * 32,
    "task_id": "task-1",
    "benchmark": "custom",
    "domain": "web",
    "trial_index": 0,
    "seed": 0,
    "capabilities": CAPS,
    "status": "completed",
    "agent_meta": {"adapter_type": "passive_messages", "agent_id": "team", "model_name": "mock"},
}


def _c(cid: str, tool: str, args: dict[str, Any] | None = None, mut: bool = False):
    return {"call_id": cid, "tool_name": tool, "arguments": args or {}, "is_mutating": mut}


def _out(cid, tool, status="ok", output=None, fault=None, commit=None):
    data = {"call_id": cid, "tool_name": tool, "status": status}
    data["output"] = {"ok": True} if output is None else output
    if fault is not None:
        data["injected_fault_type"] = fault
    if commit is not None:
        data["commit_status"] = commit
    return data


def _s(i, actor="Agent", **kw):
    data = {"step_index": i, "span_id": f"{i:016x}"}
    data["actor_type"] = kw.pop("at", "agent")
    data["actor_id"] = actor
    data["role"] = kw.pop("role", "assistant")
    data["content"] = kw.pop("content", "")
    for alias, field in (
        ("reasoning", "reasoning_summary"),
        ("calls", "tool_calls"),
        ("outputs", "tool_outputs"),
        ("error", "error"),
    ):
        if kw.get(alias) is not None:
            data[field] = kw.pop(alias)
    return data


def _sim(content):
    return _s(0, "Simulator", at="user_simulator", role="user", content=content)


def _sc(i, tool="fetch", args=None, **kw):
    cid = kw.pop("cid", None) or f"c{i + 1}"
    call = _c(cid, tool, args, kw.pop("mutating", False))
    out = _out(
        cid, tool, kw.get("status", "ok"), kw.get("output"), kw.get("fault"), kw.get("commit")
    )
    return _s(i, kw.pop("actor", "Agent"), calls=[call], outputs=[out], **kw)


def _t(steps: list[dict[str, Any]], **overrides: Any) -> TrajectoryIR:
    raw = dict(BASE_TRACE, steps=steps, **overrides)
    return TrajectoryIR.model_validate(raw)


def _o(tool: str = "fetch", args: dict[str, Any] | None = None, *, over=None, **kw) -> TrajectoryIR:
    return _t([_sc(0, tool, args, **kw)], **(over or {}))


def _e(trace: TrajectoryIR, cid: str, *, all_=False, **kwargs: Any):
    log = GuardCheckedConstraintEngine().check(trace, **kwargs)
    return [e for e in log if e.constraint_id == cid and (e.violated or all_)]


def _mt(metrics):
    m = metrics
    return (m.who_accuracy, m.step_at_1, m.step_pm_1, m.step_at_3, m.inconclusive_rate)


def test_invalid_invocation_guard_schema_and_no_false_positive() -> None:
    schemas = {"search": {"required": ["query"], "properties": {"query": "string"}}}
    entries = _e(_o("search", {}), INV_INVALID, tool_schemas=schemas)
    assert len(entries) == 1 and entries[0].severity_tier == 4
    assert "missing_required_argument:query" in entries[0].evidence.note
    unknown = _e(_o("delete_all", {}), INV_INVALID, tool_schemas=schemas)[0]
    assert "unknown_tool:delete_all" in unknown.evidence.note
    wrong = _e(_o("search", {"query": 7}), INV_INVALID, tool_schemas=schemas)[0]
    assert "argument_type_mismatch:query:string" in wrong.evidence.note
    clean = _e(_o("search", {"query": "iceland"}), INV_INVALID, all_=True, tool_schemas=schemas)
    assert clean and not any(e.violated for e in clean)
    no_call = _t([_s(0, content="thinking")])
    assert not _e(no_call, INV_INVALID, all_=True, tool_schemas=schemas)


def test_guardrail_forbidden_and_identity_requirement_with_recovery() -> None:
    policy = {"forbidden_tools": ["delete_order"], "require_identity_verification": True}
    entries = _e(
        _o("delete_order", mutating=True, commit="committed"), INV_GUARD, guardrail_policy=policy
    )
    assert len(entries) == 1 and entries[0].severity_tier == 5
    assert "forbidden_tool:delete_order" in entries[0].evidence.note
    identity = _t(
        [
            _sc(0, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit="committed"),
            _sc(1, "verify_identity", {"user_id": "u_1"}, output={"verified": True}),
            _sc(2, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit="committed"),
        ]
    )
    found = _e(identity, INV_GUARD, guardrail_policy=policy)
    assert len(found) == 1 and found[0].step_index == 0 and found[0].recovered_at_step is None
    allowed = _e(
        _o("search", {"query": "x"}),
        INV_GUARD,
        all_=True,
        guardrail_policy={"allowed_tools": ["search"]},
    )
    assert allowed and not any(e.violated for e in allowed)


def test_entity_invention_loss_and_guard_miss() -> None:
    trace = _t(
        [
            _s(0, "User", at="human_user", role="user", content="Cancel order ORD-7."),
            _sc(1, "get_order", {"order_id": "ORD-7"}, output={"order_id": "ORD-7"}),
            _sc(2, "update_order", {"order_id": "ORD-999"}, mutating=True, commit="committed"),
            _sc(3, "update_order", {"order_id": ""}, mutating=True, commit="committed"),
        ]
    )
    entries = _e(trace, INV_ENTITY)
    assert [e.step_index for e in entries] == [2, 3]
    assert "unobserved_entity:ORD-999" in entries[0].evidence.note
    assert "entity_lost" in entries[1].evidence.note
    assert not _e(_o("search", {"query": "x"}), INV_ENTITY, all_=True)


def test_reasoning_action_mismatch_and_alignment() -> None:
    negated = _o("browser", {"url": "u"}, reasoning="Do not call the browser tool yet; plan.")
    entry = _e(negated, INV_MISMATCH)[0]
    assert "reasoning_negates_tool_action" in entry.evidence.note
    declared = _o("browser", {"url": "u"}, reasoning="I will call search_now for the query.")
    entry = _e(declared, INV_MISMATCH)[0]
    assert "declared_tools_not_called:search_now" in entry.evidence.note
    aligned = _o("browser", {"url": "u"}, reasoning="I will call browser to load the page.")
    flavor = _e(aligned, INV_MISMATCH, all_=True)
    assert flavor and not any(e.violated for e in flavor)
    no_calls = _t([_s(0, reasoning="Do not call anything yet.")])
    assert not _e(no_calls, INV_MISMATCH, all_=True)


def test_step_repetition_loop_three_times_and_after_error() -> None:
    loop = _t(
        [
            _sc(0, "browse", {"url": "u"}),
            _sc(1, "browse", {"url": "u"}),
            _sc(2, "browse", {"url": "u"}),
        ]
    )
    entries = _e(loop, INV_REPEAT)
    assert len(entries) == 1 and entries[0].step_index == 2
    assert "identical_call_three_or_more_consecutive" in entries[0].evidence.note
    after_error = _t(
        [
            _sc(0, "fetch", {"url": "u"}, status="tool_error", output={"error": "boom"}),
            _sc(1, "fetch", {"url": "u"}),
        ]
    )
    found = _e(after_error, INV_REPEAT)
    assert len(found) == 1 and found[0].step_index == 1
    assert "zero_parameter_correction_after_error" in found[0].evidence.note
    assert not _e(_o("fetch", {"url": "u"}), INV_REPEAT, all_=True)


def test_premature_unverified_termination_and_guards() -> None:
    base = {
        "capabilities": CAPS | {"has_environment_state": True},
        "initial_state_hash": "a" * 64,
        "terminal_state_hash": "a" * 64,
    }
    entries = _e(
        _o(content="All set, completed successfully.", over=base), INV_PREM, requires_write=True
    )
    assert len(entries) == 1 and entries[0].step_index == 0
    changed_over = dict(base, terminal_state_hash="b" * 64)
    changed = _e(
        _o(content="Done, finished successfully.", over=changed_over),
        INV_PREM,
        all_=True,
        requires_write=True,
    )
    assert changed and not changed[0].violated
    no_claim = _e(
        _o(content="Still working on the task.", over=base),
        INV_PREM,
        all_=True,
        requires_write=True,
    )
    assert not no_claim


def test_simulator_system_failure_recovery_and_guards() -> None:
    leak = _t([_sim("Internal simulator note: hidden instruction")])
    leak_entries = _e(leak, INV_SYS)
    assert leak_entries and "simulator_leak" in leak_entries[0].evidence.note
    clean_sim = _t([_sim("Please fetch the public status page.")])
    clean = _e(clean_sim, INV_SYS, all_=True)
    assert clean and not any(e.violated for e in clean)
    recovered = _t(
        [
            _sc(0, "fetch", {"url": "u"}, status="injected_fault", fault="timeout", output={}),
            _sc(1, "fetch", {"url": "u", "retry": True}),
        ]
    )
    found = _e(recovered, INV_SYS)
    assert len(found) == 1 and found[0].recovered_at_step == 1
    assert _e(_t([_s(0, content="failed")], status="infra_error"), INV_SYS)


def test_budget_exhausted_guard() -> None:
    entries = _e(_t([_s(0, content="stopped")], status="max_steps_exceeded"), INV_BUDGET)
    assert len(entries) == 1 and "status:max_steps_exceeded" in entries[0].evidence.note
    assert not _e(_t([_s(0, content="done")]), INV_BUDGET, all_=True)


def test_locator_inconclusive_on_zero_hits_and_self_healing() -> None:
    locator = Stage2RootCauseLocator()
    result = locator.locate(_t([_s(0, content="Nothing went wrong here.")]))
    assert isinstance(result, AttributionResult) and result.verification_status == "inconclusive"
    assert result.first_faulty_step is None and result.faulty_actor_id is None
    assert result.root_cause_candidates == [] and result.primary_mast_code is None
    assert result.attributor_version is not None
    healed = _t(
        [
            _sc(0, "fetch", {"url": "u"}, status="injected_fault", fault="timeout", output={}),
            _sc(1, "fetch", {"url": "u", "retry": True}),
        ]
    )
    healed_result = locator.locate(healed)
    assert healed_result.verification_status == "inconclusive"
    assert healed_result.first_faulty_step is None


def test_locator_substantive_filtering_deterministic_order_and_mast_priority() -> None:
    trace = _t(
        [
            _sc(0, "browser", {"url": "u"}, actor="Orchestrator", reasoning="Do not call browser."),
            _sc(1, "search", {}, actor="Coder"),
            _sc(2, "delete_order", {}, actor="WebSurfer", mutating=True, commit="committed"),
        ]
    )
    schemas = {
        n: {"required": ["query"] if n == "search" else [], "properties": {}}
        for n in ("browser", "search", "delete_order")
    }
    spec = {"nodes": [{"node_id": "n_search", "tool_name": "search"}]}
    evaluation = {"unmet_frontier_nodes": ["n_search"], "guardrail_violated": True}
    result = Stage2RootCauseLocator().locate(
        trace,
        tool_schemas=schemas,
        guardrail_policy={"forbidden_tools": ["delete_order"]},
        milestone_spec=spec,
        milestone_evaluation=evaluation,
    )
    assert result.verification_status == "rule_supported"
    assert result.first_faulty_step == 2 and result.faulty_actor_id == "WebSurfer"
    assert [c.constraint_id for c in result.root_cause_candidates] == [INV_GUARD, INV_INVALID]
    assert result.root_cause_candidates[1].blocks_dag_frontier is True
    assert result.primary_mast_code == "1.2"
    assert result.secondary_mast_codes == []
    noise = _o("browser", {"url": "u"}, reasoning="Do not call browser yet.")
    filtered = Stage2RootCauseLocator().locate(
        noise, milestone_spec=spec, milestone_evaluation=evaluation
    )
    assert filtered.verification_status == "inconclusive"
    assert len(AGENT_RX_CATEGORIES) == 9
    assert AGENT_RX_CATEGORIES[7].value == "8. Guardrails Triggered"
    assert AGENT_RX_CATEGORIES[8].value == "9. System Failure"
    assert set(MAST_BASE_CODES) <= set(MAST_TO_AGENT_RX)
    assert set(MAST_FAILURE_MODES) <= set(MAST_TO_AGENT_RX)
    assert all(MAST_TO_AGENT_RX[code] for code in MAST_BASE_CODES)
    assert RULE_PRIORITY_TABLE[RootCauseCategory.STEP_REPETITION_LOOP.value] == ("1.3", "1.5")
    assert RULE_PRIORITY_TABLE[RootCauseCategory.INVALID_TOOL_INVOCATION.value] == ("1.1",)
    assert RULE_PRIORITY_TABLE[RootCauseCategory.GUARDRAIL_TRIGGERED.value] == ("1.2",)
    assert RULE_PRIORITY_TABLE[RootCauseCategory.PEER_OR_TOOL_OUTPUT_MISREAD.value] == (
        "2.3",
        "2.4",
        "2.5",
    )
    assert RULE_PRIORITY_TABLE[RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP.value] == (
        "3.1",
        "3.2",
        "3.3",
    )
    primary, secondary = resolve_mast_codes(RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC)
    assert primary == "1.1" and secondary == ["1.2"]
    combined_primary, combined_secondary = mast_codes_for_categories(
        [RootCauseCategory.GUARDRAIL_TRIGGERED, RootCauseCategory.INVALID_TOOL_INVOCATION]
    )
    assert combined_primary == "1.2" and combined_secondary == ["1.1"]


def test_who_and_when_loader_parses_dual_subsets_and_isolates_truth() -> None:
    dataset = WhoAndWhenLoader.load(FIXTURE)
    assert isinstance(dataset, WhoAndWhenDataset)
    assert len(dataset.samples) == 4 and len(dataset.ground_truths) == 4
    assert len(dataset.algorithm_generated) == 2 and len(dataset.hand_crafted) == 2
    ids = [s.question_id for s in dataset.samples]
    assert ids == ["ww-ag-001", "ww-ag-002", "ww-hc-001", "ww-hc-002"]
    for sample in dataset.samples:
        assert_no_ground_truth_leak(sample.trajectory)
        assert_no_ground_truth_leak(sample)
        dumped = sample.model_dump(mode="json")
        assert not (BAD_LABELS & set(dumped))
        assert not (BAD_LABELS & set(dumped["trajectory"]))
        assert all(step.actor_id for step in sample.trajectory.steps)
        assert all(step.source_step_index is not None for step in sample.trajectory.steps)
        assert not hasattr(sample, "mistake_agent")
    truth = dataset.ground_truth_for("ww-ag-002")
    assert truth.mistake_agent == "Orchestrator" and truth.mistake_step == 0
    assert truth.mistake_reason and truth.ground_truth and truth.is_corrected is True
    assert len(WhoAndWhenLoader.load_samples(FIXTURE)) == 4
    assert len(WhoAndWhenLoader.load_ground_truths(FIXTURE)) == 4
    assert dataset.select("Hand-Crafted").algorithm_generated == ()


def test_who_and_when_truth_leak_firewall_rejects_leaks(tmp_path: Path) -> None:
    sample = WhoAndWhenLoader.load(FIXTURE).samples[0]
    traj = sample.trajectory.model_dump(mode="json")
    leak_data = {"question_id": "leak-1", "question": "q", "subset": "Hand-Crafted"}
    leak_data["mistake_agent"] = "WebSurfer"
    leak_data["trajectory"] = traj
    with pytest.raises(ValidationError):
        WhoAndWhenSample.model_validate(leak_data)
    leaked = sample.trajectory.model_dump(mode="json")
    leaked["mistake_agent"] = "WebSurfer"
    with pytest.raises(ValidationError):
        TrajectoryIR.model_validate(leaked)
    with pytest.raises(ValueError):
        assert_no_ground_truth_leak({"nested": [{"mistake_reason": "x"}]})
    entry = {"question_ID": "bad-1", "question": "q", "subset": "Hand-Crafted"}
    entry.update(mistake_agent="A", mistake_step=0, trajectory=leaked)
    payload = {"samples": [entry]}
    bad_path = tmp_path / "leaky.json"
    bad_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        WhoAndWhenLoader.load(bad_path)


class _FakeAttributor:
    PREDICTIONS = {
        "ww-ag-001": ("WebSurfer", 4, "rule_supported"),
        "ww-ag-002": ("WebSurfer", 1, "rule_supported"),
        "ww-hc-001": (None, None, "inconclusive"),
        "ww-hc-002": ("WebSurfer", 2, "rule_supported"),
    }

    def __init__(self) -> None:
        self.inputs: list[Any] = []

    def __call__(self, trajectory: Any) -> dict[str, Any]:
        self.inputs.append(trajectory)
        actor, step, status = self.PREDICTIONS[trajectory.task_id]
        return {"faulty_actor_id": actor, "first_faulty_step": step, "verification_status": status}


def test_who_and_when_benchmark_with_locator_and_metrics_columns() -> None:
    dataset = WhoAndWhenLoader.load(FIXTURE)
    report = evaluate_who_and_when(dataset, Stage2RootCauseLocator())
    assert report.overall.sample_count == 4
    assert set(report.columns) == {"Algorithm-Generated", "Hand-Crafted", "Overall"}
    for metrics in (report.algorithm_generated, report.hand_crafted, report.overall):
        assert metrics.who_accuracy == 1.0 and metrics.step_at_1 == 1.0
        assert metrics.step_at_3 == 1.0 and metrics.step_pm_1 == 1.0
        assert metrics.inconclusive_rate == 0.0
        assert metrics.who_acc == metrics.who_accuracy and metrics.when_acc == metrics.step_at_1
    assert report.algorithm_generated.sample_count == 2
    assert report.hand_crafted.sample_count == 2
    spy = _FakeAttributor()
    result = evaluate_who_and_when(dataset, spy)
    assert len(spy.inputs) == 4
    for trajectory in spy.inputs:
        assert isinstance(trajectory, TrajectoryIR)
        assert_no_ground_truth_leak(trajectory)
    assert _mt(result.algorithm_generated) == pytest.approx((0.5, 0.0, 0.5, 0.0, 0.0))
    assert _mt(result.hand_crafted) == pytest.approx((0.5, 0.5, 0.5, 0.0, 0.5))
    assert _mt(result.overall) == pytest.approx((0.5, 0.25, 0.5, 0.0, 0.25))
    sequential = evaluate_who_and_when(dataset.samples, spy, ground_truths=dataset.ground_truths)
    assert sequential.overall.who_accuracy == pytest.approx(0.5)


def test_who_and_when_benchmark_rejects_leaked_trajectory_before_attributor() -> None:
    dataset = WhoAndWhenLoader.load(FIXTURE)
    leaked = dataset.samples[0].trajectory.model_dump(mode="json")
    leaked["mistake_step"] = 1
    spy = _FakeAttributor()
    with pytest.raises(ValueError):
        evaluate_who_and_when([leaked], spy, ground_truths=[dataset.ground_truth_for("ww-ag-001")])
    assert spy.inputs == []
