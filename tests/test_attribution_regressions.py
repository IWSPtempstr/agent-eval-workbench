"""Regression tests for Phase 2B Fix Batch 1 (D-01..D-11 and D-17)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench.attribution import (
    AGENT_RX_CATEGORIES,
    INV_BUDGET_EXHAUSTED,
    INV_ENTITY_INVENTION_OR_LOSS,
    INV_GUARDRAIL_TRIGGERED,
    INV_INVALID_INVOCATION,
    INV_PREMATURE_UNVERIFIED_TERMINATION,
    INV_REASONING_ACTION_MISMATCH,
    INV_SIMULATOR_OR_SYSTEM_FAILURE,
    MAST_BASE_CODES,
    MAST_EXT_CODES,
    MAST_FAILURE_MODES,
    MAST_TO_AGENT_RX,
    GuardCheckedConstraintEngine,
    RootCauseCategory,
    Stage2RootCauseLocator,
    evaluate_who_and_when,
)
from agent_eval_workbench.attribution.taxonomy import ValidationLogEntry, normalize_tool_schemas
from agent_eval_workbench.datasets import (
    WhoAndWhenDataset,
    WhoAndWhenGroundTruth,
    WhoAndWhenLoader,
    WhoAndWhenSubset,
    assert_no_ground_truth_leak,
)
from agent_eval_workbench.harness import HarnessRuntime, ToolDefinition
from agent_eval_workbench.schemas import TrajectoryIR

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIX = FIXTURES / "who_and_when_sample.json"
RAW_AG = FIXTURES / "who_and_when_raw_algorithm.json"
RAW_HC = FIXTURES / "who_and_when_raw_hand_crafted.json"
INV_BUDGET = INV_BUDGET_EXHAUSTED
INV_ENTITY = INV_ENTITY_INVENTION_OR_LOSS
INV_GUARD = INV_GUARDRAIL_TRIGGERED
INV_INVALID = INV_INVALID_INVOCATION
INV_MISMATCH = INV_REASONING_ACTION_MISMATCH
INV_PREM = INV_PREMATURE_UNVERIFIED_TERMINATION
INV_SYS = INV_SIMULATOR_OR_SYSTEM_FAILURE
TRUTH_KEYS = frozenset(
    "mistake_agent mistake_step mistake_reason ground_truth is_correct is_corrected".split()
)
ALGO, HAND = WhoAndWhenSubset.ALGORITHM_GENERATED, WhoAndWhenSubset.HAND_CRAFTED


def _caps(env=False):
    keys = "has_environment_state has_step_checkpoints has_token_usage".split()
    caps = dict.fromkeys(keys, False)
    caps.update(has_cost_ledger=False, supports_replay=False, supports_actor_attribution=True)
    caps["has_environment_state"] = env
    return caps


def _trace(steps, **over):
    raw = {"schema_version": "1.2.0", "trace_id": "a" * 32, "task_id": "task-1"}
    raw.update(benchmark="custom", domain="web", trial_index=0, seed=0)
    raw.update(capabilities=over.pop("capabilities", _caps()), steps=steps)
    meta = {"adapter_type": "passive_messages", "agent_id": "team", "model_name": "mock"}
    raw.update(agent_meta=meta, status=over.pop("status", "completed"))
    raw.update(over)
    return TrajectoryIR.model_validate(raw)


def _step(i, actor="Agent", **kw):
    step = {"step_index": i, "span_id": f"{i:016x}", "actor_type": kw.pop("at", "agent")}
    step.update(actor_id=actor, role=kw.pop("role", "assistant"), content=kw.pop("content", ""))
    step.update(kw)
    return step


def _call(cid, tool, args=None, mut=False):
    return {"call_id": cid, "tool_name": tool, "arguments": args or {}, "is_mutating": mut}


def _out(cid, tool, **kw):
    out = {"call_id": cid, "tool_name": tool, "status": kw.pop("status", "ok")}
    out["output"] = kw.pop("output", {"ok": True})
    for key in ("commit_status", "injected_fault_type"):
        if kw.get(key) is not None:
            out[key] = kw.pop(key)
    return out


def _sc(i, tool="fetch", args=None, **kw):
    cid = kw.pop("cid", f"c{i + 1}")
    mut = kw.pop("mutating", False)
    out_kw = {"status": kw.pop("status", "ok"), "output": kw.pop("output", {"ok": True})}
    if "commit_status" in kw:
        out_kw["commit_status"] = kw.pop("commit_status")
    if "fault" in kw or "injected_fault_type" in kw:
        out_kw["injected_fault_type"] = kw.pop("fault", kw.pop("injected_fault_type", None))
    step = _step(i, kw.pop("actor", "Agent"), **kw)
    step["tool_calls"] = [_call(cid, tool, args, mut)]
    step["tool_outputs"] = [_out(cid, tool, **out_kw)]
    return step


def _one(tool="fetch", args=None, **kw):
    return _trace([_sc(0, tool, args, **kw)])


def _bad_step(tool="search", args=None, message="missing required argument: query"):
    return _sc(0, tool, args or {}, status="tool_error", output={"error": message})


def _bad(tool="search", args=None, message="missing required argument: query"):
    return _trace([_bad_step(tool, args, message)])


def _node(node_id, tool, **args):
    return {"nodes": [{"node_id": node_id, "tool_name": tool, "required_args": args}]}


def _frontier(node_id):
    return {"unmet_frontier_nodes": [node_id], "guardrail_violated": False}


def _check(trace, cid, **kw):
    log = GuardCheckedConstraintEngine().check(trace, **kw)
    return [entry for entry in log if entry.constraint_id == cid]


def _viol(trace, cid, **kw):
    return [entry for entry in _check(trace, cid, **kw) if entry.violated]


METRIC_KEYS = "who_accuracy step_at_1 step_pm_1 step_at_3 inconclusive_rate".split()


def _metric_tuple(metrics):
    return tuple(getattr(metrics, key) for key in METRIC_KEYS)


def _same_metrics(actual, expected):
    assert _metric_tuple(actual.overall) == pytest.approx(_metric_tuple(expected.overall))


def _expect_error(samples, truths):
    with pytest.raises(ValueError):
        evaluate_who_and_when(samples, lambda _: {}, ground_truths=truths)


def _clean_payload(payload):
    if isinstance(payload, dict):
        return not (TRUTH_KEYS & set(payload)) and _clean_payload(payload.get("trajectory"))
    return True


def test_d01_raw_history_normalization_and_dual_subset_directory(tmp_path: Path) -> None:
    ag = WhoAndWhenLoader.load(RAW_AG)
    sample, truth = ag.samples[0], ag.ground_truths[0]
    assert sample.question_id == "ww-raw-ag-001"
    assert sample.subset is ALGO
    assert truth.mistake_agent == "WebSurfer" and truth.mistake_step == 2
    assert truth.is_correct is False and truth.is_corrected is False and truth.ground_truth
    steps = sample.trajectory.steps
    assert [step.source_step_index for step in steps] == [1, 2, 3, 4, 5]
    assert [step.role for step in steps] == ["user", "assistant", "assistant", "tool", "assistant"]
    assert [step.actor_type for step in steps] == [
        "human_user",
        "agent",
        "agent",
        "tool_env",
        "agent",
    ]
    assert steps[2].actor_id == "WebSurfer" and steps[0].actor_id == "User"
    assert steps[2].tool_calls[0].tool_name == "search"
    assert steps[2].tool_calls[0].arguments == {"query": "Reykjavik population"}
    assert steps[3].tool_outputs[0].call_id == "raw-ag-c1"
    assert_no_ground_truth_leak(sample.trajectory) and _clean_payload(
        sample.model_dump(mode="json")
    )
    hc = WhoAndWhenLoader.load(RAW_HC)
    hs, ht = hc.samples[0], hc.ground_truths[0]
    assert hs.subset is HAND and ht.is_corrected is False
    assert hs.trajectory.steps[1].actor_id == "Coder"
    assert hs.trajectory.steps[1].tool_calls[0].arguments == {"script": "print(1"}
    normalized = WhoAndWhenGroundTruth(question_id="x", is_correct="false", mistake_step="2")
    assert normalized.is_correct is False and normalized.mistake_step == 2
    root = tmp_path / "official"
    (root / "Algorithm-Generated").mkdir(parents=True)
    (root / "Hand-Crafted").mkdir(parents=True)
    (root / "Algorithm-Generated" / "ag.json").write_text(RAW_AG.read_text(), encoding="utf-8")
    (root / "Hand-Crafted" / "hc.json").write_text(RAW_HC.read_text(), encoding="utf-8")
    combined = WhoAndWhenLoader.load(root)
    assert len(combined.samples) == 2 and len(combined.ground_truths) == 2
    assert {x.subset for x in combined.samples} == {ALGO, HAND}


def test_d02_step_at_3_uses_ranked_distinct_candidates() -> None:
    dataset = WhoAndWhenLoader.load(FIX)
    sample = dataset.select("Algorithm-Generated").samples[0]
    truth = dataset.ground_truth_for(sample.question_id)
    assert truth.mistake_step == 1

    def run(candidates: list[int], pred: int = 4):
        def attributor(_trajectory: Any):
            cands = [{"step_index": step} for step in candidates]
            out = {"first_faulty_step": pred, "faulty_actor_id": "WebSurfer"}
            out.update(verification_status="rule_supported", root_cause_candidates=cands)
            return out

        return evaluate_who_and_when([sample], attributor, ground_truths=[truth])

    assert run([4, 0, 2]).overall.step_at_3 == 0.0
    assert run([4, 4, 2, 1]).overall.step_at_3 == 1.0
    assert run([0, 2, 3, 1]).overall.step_at_3 == 0.0
    nearby = run([2], pred=2).overall
    assert nearby.step_at_3 == 0.0 and nearby.step_pm_1 == 1.0 and nearby.step_at_1 == 0.0


def test_d03_embedded_json_leak_firewall_blocks_before_attributor() -> None:
    leaks = (
        {"content": json.dumps({"mistake_agent": "WebSurfer"})},
        {"arguments": {"query": json.dumps({"mistake_step": 1})}},
        {"output": 'prefix {"mistake_reason": "hidden"} suffix'},
    )
    for payload in leaks:
        with pytest.raises(ValueError):
            assert_no_ground_truth_leak(payload)
    assert_no_ground_truth_leak({"content": json.dumps({"answer": "safe"})})
    dataset = WhoAndWhenLoader.load(FIX)
    sample, truth = dataset.samples[0], dataset.ground_truths[0]
    leaked = sample.trajectory.model_dump(mode="json")
    leaked["steps"][1]["content"] = json.dumps({"mistake_step": 1})
    wrapper = {"question_id": sample.question_id, "subset": "Algorithm-Generated"}
    wrapper["trajectory"] = leaked
    seen: list[Any] = []

    def spy(trajectory: Any):
        seen.append(trajectory)
        return {"verification_status": "inconclusive"}

    with pytest.raises(ValueError):
        evaluate_who_and_when([wrapper], spy, ground_truths=[truth])
    assert seen == []


def test_d06_distinct_taxonomy_frozen_mapping_and_agent_rx_category() -> None:
    from agent_eval_workbench.attribution.taxonomy import RULE_PRIORITY_TABLE, AgentRxCategory

    assert len(RootCauseCategory) == 10 and len(AGENT_RX_CATEGORIES) == 9
    assert AGENT_RX_CATEGORIES[7] is AgentRxCategory.GUARDRAILS_TRIGGERED
    assert AGENT_RX_CATEGORIES[8] is AgentRxCategory.SYSTEM_FAILURE
    assert len(MAST_BASE_CODES) == 14 and MAST_EXT_CODES
    assert set(MAST_BASE_CODES) <= set(MAST_TO_AGENT_RX)
    assert set(MAST_FAILURE_MODES) <= set(MAST_TO_AGENT_RX)
    assert RULE_PRIORITY_TABLE[RootCauseCategory.STEP_REPETITION_LOOP.value] == ("1.3", "1.5")
    assert RULE_PRIORITY_TABLE[RootCauseCategory.PEER_OR_TOOL_OUTPUT_MISREAD.value] == (
        "2.3",
        "2.4",
        "2.5",
    )
    assert RULE_PRIORITY_TABLE[RootCauseCategory.INVALID_TOOL_INVOCATION.value] == ("1.1",)
    assert RULE_PRIORITY_TABLE[RootCauseCategory.GUARDRAIL_TRIGGERED.value] == ("1.2",)
    assert RULE_PRIORITY_TABLE[RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP.value] == (
        "3.1",
        "3.2",
        "3.3",
    )
    assert RULE_PRIORITY_TABLE[RootCauseCategory.DISOBEY_TASK_OR_ROLE_SPEC.value] == ("1.1", "1.2")
    result = Stage2RootCauseLocator().locate(_bad())
    top = result.root_cause_candidates[0]
    assert top.agent_rx_category == AgentRxCategory.INVALID_INVOCATION.value
    assert result.agent_rx_category == AgentRxCategory.INVALID_INVOCATION.value
    assert top.agent_rx_category in {category.value for category in AGENT_RX_CATEGORIES}
    err = {"category": "infra_error", "message": "down"}
    sim = _trace([_step(0, "Sandbox", at="tool_env", role="tool", error=err)], status="infra_error")
    sim_top = Stage2RootCauseLocator().locate(sim).root_cause_candidates[0]
    assert sim_top.category == "simulator_or_system_failure"
    assert sim_top.agent_rx_category == AgentRxCategory.SYSTEM_FAILURE.value


def test_d07_entity_guard_and_schema_success_false_positives() -> None:
    entries = _check(_one("lookup", {"order_id": "o_1001"}), INV_ENTITY)
    assert len(entries) == 1 and entries[0].guard_matched is False and entries[0].violated is False
    schemas = {"search": {"required": ["query"], "properties": {"query": "string"}}}
    success = _one("search", {"query": "x"}, output="Validation successful")
    assert not _viol(success, INV_INVALID, tool_schemas=schemas)
    failure = _bad("search", {"query": "x"}, "schema validation failed")
    assert _viol(failure, INV_INVALID, tool_schemas=schemas)


def test_d07_mismatch_premature_budget_and_tool_env_fault() -> None:
    no_refund = _one("query", {"query": "status"}, reasoning_summary="不要退款、应查询。")
    assert not _viol(no_refund, INV_MISMATCH)
    targeted = _one(
        "query", {"query": "status"}, reasoning_summary="不要调用退款工具，应调用查询工具。"
    )
    assert not _viol(targeted, INV_MISMATCH)
    mismatch = _one(
        "browser", {"url": "u"}, reasoning_summary="Do not call the browser tool yet; plan."
    )
    assert _viol(mismatch, INV_MISMATCH)
    over = dict(capabilities=_caps(True), initial_state_hash="a" * 64, terminal_state_hash="a" * 64)
    user_done = _trace([_step(0, "User", at="human_user", role="user", content="Done")], **over)
    assert not _viol(user_done, INV_PREM, requires_write=True)
    assistant_done = _trace([_step(0, "Agent", content="Done")], **over)
    assert _viol(assistant_done, INV_PREM, requires_write=True)
    telemetry = {"circuit_breaker_triggered": "guardrail_halted"}
    halted = _trace(
        [_step(0, content="halted")], status="guardrail_halted", harness_telemetry=telemetry
    )
    assert _viol(halted, INV_GUARD) and not _viol(halted, INV_BUDGET)
    err = {"category": "infra_error", "message": "down"}
    env_fault = _trace([_step(0, "Sandbox", at="tool_env", role="tool", error=err)])
    found = _viol(env_fault, INV_SYS)
    assert found and found[0].step_index == 0 and "step_error:infra_error" in found[0].evidence.note


def test_d08_self_healing_step_target_schema_and_committed_write() -> None:
    outs = [_out("c1", "fetch", status="injected_fault", output={}, injected_fault_type="timeout")]
    outs.append(_out("c2", "fetch"))
    tools_calls = [_call("c1", "fetch", {"url": "u"}), _call("c2", "fetch", {"url": "u"})]
    same_step = _trace([_step(0, tool_calls=tools_calls, tool_outputs=outs)])
    found = _viol(same_step, INV_SYS)
    assert found and found[0].recovered_at_step is None
    fail_a = _sc(0, "fetch", {"url": "A"}, status="injected_fault", fault="timeout", output={})
    wrong_target = _trace([fail_a, _sc(1, "fetch", {"url": "B"})])
    assert _viol(wrong_target, INV_SYS)[0].recovered_at_step is None
    same_target = _trace([fail_a, _sc(1, "fetch", {"url": "A", "retry": True})])
    assert _viol(same_target, INV_SYS)[0].recovered_at_step == 1
    schemas = {"search": {"required": ["query"], "properties": {"query": "string"}}}
    bad_schema = _trace([_bad_step(), _sc(1, "search", {})])
    entries = _viol(bad_schema, INV_INVALID, tool_schemas=schemas)
    assert len(entries) == 2 and all(entry.recovered_at_step is None for entry in entries)
    policy = {"require_identity_verification": True}
    committed = _trace(
        [
            _sc(0, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit_status="committed"),
            _sc(1, "verify_identity", {"user_id": "u"}, output={"verified": True}),
            _sc(2, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit_status="committed"),
        ]
    )
    guard = _viol(committed, INV_GUARD, guardrail_policy=policy)
    assert len(guard) == 1 and guard[0].step_index == 0 and guard[0].recovered_at_step is None


def test_d09_locator_guard_filter_target_frontier_and_terminal_symptom() -> None:
    locator = Stage2RootCauseLocator()
    violation = _bad("fetch", {"order_id": "ORD-7"}, "missing required argument")
    masked = ValidationLogEntry(
        step_index=0, constraint_id=INV_ENTITY, guard_matched=False, violated=True, severity_tier=4
    )
    filtered = locator.locate(violation, validation_log=[masked])
    assert filtered.verification_status == "inconclusive" and filtered.validation_log == []
    evaluation = _frontier("n_fetch")
    spec8 = _node("n_fetch", "fetch", order_id="ORD-8")
    res8 = locator.locate(violation, milestone_spec=spec8, milestone_evaluation=evaluation)
    assert res8.verification_status == "inconclusive"
    assert res8.validation_log[0].blocks_dag_frontier is False
    spec7 = _node("n_fetch", "fetch", order_id="ORD-7")
    res7 = locator.locate(violation, milestone_spec=spec7, milestone_evaluation=evaluation)
    assert res7.verification_status == "rule_supported"
    assert res7.validation_log[0].blocks_dag_frontier is True
    terminal_step = _sc(0, "browser", {"url": "u"}, reasoning_summary="Do not call browser.")
    terminal = _trace([terminal_step], status="max_steps_exceeded")
    result = locator.locate(
        terminal,
        milestone_spec=_node("n_search", "search"),
        milestone_evaluation=_frontier("n_search"),
    )
    assert result.verification_status == "rule_supported"
    assert [candidate.constraint_id for candidate in result.root_cause_candidates] == [INV_BUDGET]
    assert result.terminal_symptom == "max_steps_exceeded"


def test_d10_schema_input_schema_identity_false_and_delayed_results() -> None:
    schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    td = ToolDefinition(name="search", description="d", input_schema=schema, handler=lambda a: a)
    public = td.to_public_schema()
    normalized = normalize_tool_schemas([public])
    assert normalized["search"] == {"required": {"query"}, "properties": {"query": "string"}}
    assert _viol(_bad(), INV_INVALID, tool_schemas=[public])
    policy = {"require_identity_verification": True}
    false_identity = _trace(
        [
            _sc(0, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit_status="committed"),
            _sc(1, "verify_identity", {"user_id": "u"}, output={"verified": False}),
            _sc(2, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit_status="committed"),
        ]
    )
    found = _viol(false_identity, INV_GUARD, guardrail_policy=policy)
    assert [e.step_index for e in found] == [0, 2]
    step0 = _step(0, tool_calls=[_call("v1", "verify_identity", {"user_id": "u"})])
    step1 = _sc(1, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit_status="committed")
    step1["tool_outputs"].append(_out("v1", "verify_identity", output={"verified": True}))
    step2 = _sc(2, "cancel_order", {"order_id": "ORD-1"}, mutating=True, commit_status="committed")
    delayed = _trace([step0, step1, step2])
    assert [entry.step_index for entry in _viol(delayed, INV_GUARD, guardrail_policy=policy)] == [1]


def _tool_def(name, risk):
    schema = {"type": "object"}
    tool = ToolDefinition(name=name, description="d", input_schema=schema, handler=lambda a: a)
    return tool.model_copy(update={"risk_level": risk})


def test_d10_runtime_records_actual_is_mutating() -> None:
    async def scenario():
        tools = [_tool_def("read_tool", "read_only"), _tool_def("write_tool", "mutating")]
        runtime = HarnessRuntime(tools=tools, trace_id="trace-is-mutating-0001")
        calls = [
            dict(call_id=cid, tool_name=tool, arguments={})
            for cid, tool in (("c1", "read_tool"), ("c2", "write_tool"))
        ]
        done = dict(content="done", cost_usd=None, tool_calls=[])
        script = [dict(content=None, cost_usd=None, tool_calls=calls), done]
        result = await runtime.run(script)
        return result.trajectory

    trajectory = asyncio.run(scenario())
    assert [call.is_mutating for call in trajectory.steps[0].tool_calls] == [False, True]


def test_d11_benchmark_joins_by_question_id_and_d17_confidence_none() -> None:
    dataset = WhoAndWhenLoader.load(FIX)
    predictions = {"ww-ag-001": ("WebSurfer", 1), "ww-ag-002": ("Orchestrator", 2)}
    predictions.update({"ww-hc-001": ("Coder", 1), "ww-hc-002": ("WebSurfer", 2)})

    def attributor(trajectory: Any):
        actor, step = predictions[trajectory.task_id]
        out = {"faulty_actor_id": actor, "first_faulty_step": step}
        out["verification_status"] = "rule_supported"
        return out

    ev = evaluate_who_and_when
    base = ev(dataset, attributor)
    rev_truths = tuple(reversed(dataset.ground_truths))
    reversed_ds = WhoAndWhenDataset(samples=dataset.samples, ground_truths=rev_truths)
    _same_metrics(ev(reversed_ds, attributor), base)
    reversed_samples = list(reversed(dataset.samples))
    _same_metrics(ev(reversed_samples, attributor, ground_truths=list(rev_truths)), base)
    _same_metrics(
        ev(list(dataset.samples), attributor, ground_truths=dataset.ground_truth_by_id), base
    )
    _expect_error(dataset.samples, dataset.ground_truths[:-1])
    _expect_error([dataset.samples[0], dataset.samples[0]], dataset.ground_truths)
    _expect_error(dataset.samples, list(dataset.ground_truths) + [dataset.ground_truths[0]])
    conflicting = dict(dataset.ground_truth_by_id)
    conflicting["ww-ag-001"] = dataset.ground_truth_for("ww-ag-002")
    _expect_error(dataset.samples, conflicting)
    unknown = list(dataset.ground_truths) + [WhoAndWhenGroundTruth(question_id="unknown-id")]
    _expect_error(dataset.samples, unknown)
    result = Stage2RootCauseLocator().locate(_bad())
    assert result.verification_status == "rule_supported" and result.confidence is None
    candidates = result.root_cause_candidates
    assert candidates and all(candidate.confidence is None for candidate in candidates)


def test_who_and_when_hc_role_actor_id_and_cross_subset_collision(tmp_path: Path) -> None:
    ag_dir = tmp_path / "Algorithm-Generated"
    hc_dir = tmp_path / "Hand-Crafted"
    ag_dir.mkdir()
    hc_dir.mkdir()
    (ag_dir / "1.json").write_text(
        json.dumps(
            {
                "question_ID": "shared-1",
                "question": "q1",
                "history": [{"role": "user", "content": "hi"}, {"name": "Coder", "content": "x"}],
                "mistake_agent": "Coder",
                "mistake_step": 1,
                "mistake_reason": "r1",
            }
        ),
        encoding="utf-8",
    )
    (hc_dir / "1.json").write_text(
        json.dumps(
            {
                "question_ID": "shared-1",
                "question": "q2",
                "history": [
                    {"role": "human", "content": "hi"},
                    {"role": "Orchestrator (thought)", "content": "plan"},
                    {"role": "Orchestrator (-> WebSurfer)", "content": "go"},
                    {"role": "WebSurfer", "content": "browse"},
                ],
                "mistake_agent": "Orchestrator",
                "mistake_step": 1,
                "mistake_reason": "r2",
            }
        ),
        encoding="utf-8",
    )
    ds = WhoAndWhenLoader.load(tmp_path)
    assert len(ds) == 2
    ids = {s.question_id for s in ds}
    assert ids == {"algorithm_generated:shared-1", "hand_crafted:shared-1"}
    hc = next(s for s in ds if s.subset.value == "hand_crafted")
    assert [step.actor_id for step in hc.trajectory.steps] == [
        "User",
        "Orchestrator",
        "Orchestrator",
        "WebSurfer",
    ]


def test_ground_truth_firewall_blocks_deeply_nested_encoded_json() -> None:
    nested: Any = {"mistake_agent": "Coder", "mistake_step": 1, "mistake_reason": "leak"}
    for _ in range(9):
        nested = json.dumps(nested)
    with pytest.raises(ValueError, match="ground truth"):
        assert_no_ground_truth_leak({"content": nested})

    too_deep: Any = {"safe": "ok"}
    for _ in range(14):
        too_deep = json.dumps(too_deep)
    with pytest.raises(ValueError, match="nesting too deep"):
        assert_no_ground_truth_leak({"content": too_deep})


def test_d08_cross_step_tool_output_error_and_recovery() -> None:
    trace_err = _trace(
        [
            _step(0, "A", tool_calls=[_call("c1", "search", {"q": "x"})]),
            _step(
                1,
                "Env",
                at="tool_env",
                role="tool",
                tool_outputs=[
                    {
                        "call_id": "c1",
                        "tool_name": "search",
                        "status": "tool_error",
                        "output": "missing required argument: q",
                    }
                ],
            ),
        ]
    )
    violations = [
        e
        for e in GuardCheckedConstraintEngine().check(trace_err)
        if e.constraint_id == INV_INVALID and e.violated
    ]
    assert violations and violations[0].step_index == 0

    trace_rec = _trace(
        [
            _step(
                0,
                "A",
                tool_calls=[_call("c1", "fetch", {"url": "A"})],
                tool_outputs=[
                    {
                        "call_id": "c1",
                        "tool_name": "fetch",
                        "status": "injected_fault",
                        "output": "timeout",
                        "injected_fault_type": "timeout",
                    }
                ],
            ),
            _step(1, "A", tool_calls=[_call("c2", "fetch", {"url": "A"})]),
            _step(
                2,
                "Env",
                at="tool_env",
                role="tool",
                tool_outputs=[
                    {"call_id": "c2", "tool_name": "fetch", "status": "ok", "output": "done"}
                ],
            ),
        ]
    )
    sim_v = [
        e
        for e in GuardCheckedConstraintEngine().check(trace_rec)
        if e.constraint_id == INV_SIMULATOR_OR_SYSTEM_FAILURE and e.violated
    ]
    assert sim_v and sim_v[0].recovered_at_step == 2


def test_d09_frontier_matching_respects_arg_match_mode() -> None:
    from agent_eval_workbench.evaluation import (
        MilestoneDAGSpec,
        MilestoneEvaluation,
        MilestoneNode,
    )

    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="n1",
                tool_name="fetch",
                required_args={"order_id": "ORD-7"},
                arg_match_mode="superset",
            )
        ],
    )
    ev = MilestoneEvaluation(
        progress_score=0.0,
        efficiency_score=None,
        guardrail_violated=False,
        guardrail_violations=[],
        satisfied_nodes=[],
        unsatisfied_nodes=["n1"],
        unmet_frontier_nodes=["n1"],
        matched_events=[],
        milestone_dag_passed=False,
    )
    trace = _trace(
        [
            _step(
                0,
                "A",
                tool_calls=[_call("c1", "fetch", {"order_id": "ORD-7", "user_id": "u1"})],
                tool_outputs=[
                    {
                        "call_id": "c1",
                        "tool_name": "fetch",
                        "status": "tool_error",
                        "output": "invalid argument: bad user",
                    }
                ],
            )
        ]
    )
    res = Stage2RootCauseLocator().locate(trace, milestone_spec=spec, milestone_evaluation=ev)
    assert res.verification_status == "rule_supported"
    assert res.root_cause_candidates[0].blocks_dag_frontier is True

    ignore_spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="n1",
                tool_name="fetch",
                required_args={"order_id": "ORD-7"},
                arg_match_mode="ignore",
            )
        ],
    )
    empty_trace = _trace(
        [
            _step(
                0,
                "A",
                tool_calls=[_call("c1", "fetch", {})],
                tool_outputs=[
                    {
                        "call_id": "c1",
                        "tool_name": "fetch",
                        "status": "tool_error",
                        "output": "invalid argument: missing order",
                    }
                ],
            )
        ]
    )
    res_ignore = Stage2RootCauseLocator().locate(
        empty_trace, milestone_spec=ignore_spec, milestone_evaluation=ev
    )
    assert res_ignore.verification_status == "rule_supported"
    assert res_ignore.root_cause_candidates[0].blocks_dag_frontier is True

    exact_empty_spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="n1",
                tool_name="fetch",
                required_args={},
                arg_match_mode="exact",
            )
        ],
    )
    nonempty_trace = _trace(
        [
            _step(
                0,
                "A",
                tool_calls=[_call("c1", "fetch", {"order_id": "ORD-7"})],
                tool_outputs=[
                    {
                        "call_id": "c1",
                        "tool_name": "fetch",
                        "status": "tool_error",
                        "output": "invalid argument: unexpected order",
                    }
                ],
            )
        ]
    )
    res_exact_empty = Stage2RootCauseLocator().locate(
        nonempty_trace, milestone_spec=exact_empty_spec, milestone_evaluation=ev
    )
    assert res_exact_empty.verification_status == "inconclusive"
    assert all(c.blocks_dag_frontier is not True for c in res_exact_empty.root_cause_candidates)


def test_d05_runtime_on_step_end_hook_receives_redacted_step() -> None:
    import asyncio

    from agent_eval_workbench import harness as h
    from agent_eval_workbench.security import SecretRedactor

    marker = "SYNTH_RUNTIME_HOOK_SECRET_987654"
    redactor = SecretRedactor(extra_literals=[marker])
    spec = h.HarnessSpec(
        name="d05-hook",
        version="1",
        context=h.ContextPolicySpec(
            strategy="raw_append",
            max_messages=10,
            max_chars=10000,
            offload_threshold_chars=4096,
        ),
    )
    runtime = h.HarnessRuntime(spec, redactor=redactor, trace_id="trace-d05-hook-01")
    captured: list[Any] = []
    runtime.hooks.register("on_step_end", lambda payload: captured.append(payload["step"]))
    asyncio.run(runtime.run([f"leaked value {marker}"]))
    assert captured
    for rec in captured:
        assert marker not in json.dumps(rec.model_dump(mode="json"))
