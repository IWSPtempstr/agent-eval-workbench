"""T-014 tests for paired counterfactual replay and interventions."""

from __future__ import annotations

import asyncio
import json

import pytest

from agent_eval_workbench import harness as h
from agent_eval_workbench import replay as rp
from agent_eval_workbench import sandbox as sb

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}


def _spec():
    context = h.ContextPolicySpec(
        strategy="raw_append", max_messages=20, max_chars=4096, offload_threshold_chars=2048
    )
    return h.HarnessSpec(name="counterfactual-harness", version="1.0.0", context=context)


def _fake_sk():
    return "s" + "k-" + "abcdefghijklmnop"


def _counter_tool(sandbox):
    def bump(args):
        sandbox.state["counter"] = sandbox.state.get("counter", 0) + args["n"]
        return {"counter": sandbox.state["counter"]}

    return h.ToolDefinition(
        name="bump",
        description="bump counter",
        risk_level="read_only",
        handler=bump,
        input_schema=SCHEMA,
    )


def _source(trace_id, final="wrong"):
    sandbox = sb.StatefulSandbox({"counter": 0})
    runtime = h.HarnessRuntime(
        _spec(),
        tools=[_counter_tool(sandbox)],
        sandbox=sandbox,
        system_prompt="sys",
        tool_schema={},
        trace_id=trace_id,
        task_id="task-counterfactual",
    )
    responses = [
        {
            "content": None,
            "tool_calls": [{"call_id": "c1", "tool_name": "bump", "arguments": {"n": 1}}],
        },
        {"content": final},
    ]
    result = asyncio.run(runtime.run(responses))
    return result.bundle, runtime.checkpoint_store, result.trajectory


def _engine(**extra):
    sandbox = sb.StatefulSandbox({"counter": 0})
    return rp.ReplayEngine(
        harness_spec=_spec(),
        tools=[_counter_tool(sandbox)],
        sandbox=sandbox,
        system_prompt="sys",
        tool_schema={},
        **extra,
    )


def _blob(messages):
    return " ".join(str(message.get("content") or "") for message in messages or [])


def _hinted_responder(messages=None, step_index=None, **kwargs):
    return {"content": "right" if "HINT" in _blob(messages) else "wrong"}


def _right_grader(trajectory):
    return trajectory.steps[-1].content == "right"


def test_counterfactual_improved_is_replay_supported_and_cache_bypassed():
    trace_id = "counterfactual-source-improve"
    bundle, store, trajectory = _source(trace_id)
    original_ckpt = store.get(trajectory.steps[0].checkpoint_ref)
    patch = rp.CounterfactualPatch(inject_hint="HINT")
    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=patch,
            trials_per_arm=3,
            model_responder=_hinted_responder,
            grader=_right_grader,
        )
    )
    assert report.source_trace_id == trace_id
    assert report.from_step == 1
    assert report.checkpoint_ref == trajectory.steps[0].checkpoint_ref
    assert report.trials_per_arm == 3
    assert report.outcome == "improved"
    assert report.attribution_verification_status == "replay_supported"
    assert report.control_success_rate == pytest.approx(0.0)
    assert report.treatment_success_rate == pytest.approx(1.0)
    assert report.delta_success_rate == pytest.approx(1.0)
    assert report.control_gradable_count == 3
    assert report.treatment_gradable_count == 3
    assert [run.trial_index for run in report.control_runs] == [0, 1, 2]
    assert [run.trial_index for run in report.treatment_runs] == [0, 1, 2]
    assert [run.seed for run in report.control_runs] == [0, 1, 2]
    assert [run.seed for run in report.control_runs] == [run.seed for run in report.treatment_runs]
    assert all(run.arm == "control" and run.passed is False for run in report.control_runs)
    assert all(run.arm == "treatment" and run.passed is True for run in report.treatment_runs)
    for run in report.control_runs + report.treatment_runs:
        assert run.terminal_status == "completed"
        replay = run.replay_run
        assert replay.replay_mode == "counterfactual_replay"
        assert replay.replay_from_step == 1
        assert replay.checkpoint_ref == trajectory.steps[0].checkpoint_ref
        assert replay.cache_bypassed is True
        assert replay.replay_trajectory.cache_bypassed is True
        assert replay.replay_result["cache_bypassed"] is True
        assert replay.replay_trajectory.parent_trace_id == trace_id
    control_manifest = report.control_runs[0].replay_run
    treatment_manifest = report.treatment_runs[0].replay_run
    assert control_manifest.inject_hint is None and control_manifest.counterfactual_patch is None
    assert treatment_manifest.inject_hint == "HINT"
    assert treatment_manifest.counterfactual_patch["inject_hint"] == "HINT"
    assert store.get(trajectory.steps[0].checkpoint_ref) == original_ckpt
    assert report.patch == patch


def test_counterfactual_unchanged_and_degraded_real_three_states():
    trace_id = "counterfactual-source-tri-state"
    bundle, store, _ = _source(trace_id)

    unchanged = asyncio.run(
        rp.PairedCounterfactualRunner(_engine()).run(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="UNUSED"),
            trials_per_arm=2,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "wrong"},
            grader=_right_grader,
        )
    )
    assert unchanged.outcome == "unchanged"
    assert unchanged.control_success_rate == pytest.approx(0.0)
    assert unchanged.treatment_success_rate == pytest.approx(0.0)
    assert unchanged.delta_success_rate == pytest.approx(0.0)
    assert unchanged.attribution_verification_status == "inconclusive"

    def degrading_responder(messages=None, step_index=None, **kwargs):
        return {"content": "wrong" if "HINT" in _blob(messages) else "right"}

    degraded = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="HINT"),
            trials_per_arm=2,
            model_responder=degrading_responder,
            grader=_right_grader,
        )
    )
    assert degraded.outcome == "degraded"
    assert degraded.control_success_rate == pytest.approx(1.0)
    assert degraded.treatment_success_rate == pytest.approx(0.0)
    assert degraded.delta_success_rate == pytest.approx(-1.0)
    assert degraded.attribution_verification_status == "inconclusive"


def test_counterfactual_ungradable_and_zero_gradable_return_inconclusive():
    trace_id = "counterfactual-source-ungradable"
    bundle, store, _ = _source(trace_id)
    patch = rp.CounterfactualPatch(inject_hint="HINT")

    all_ungradable = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=patch,
            trials_per_arm=3,
            model_responder=_hinted_responder,
            grader=lambda trajectory: None,
        )
    )
    assert all_ungradable.outcome == "inconclusive"
    assert all_ungradable.control_success_rate is None
    assert all_ungradable.treatment_success_rate is None
    assert all_ungradable.delta_success_rate is None
    assert all_ungradable.control_gradable_count == 0
    assert all_ungradable.treatment_gradable_count == 0
    assert all(run.passed is None for run in all_ungradable.control_runs)
    assert all(run.passed is None for run in all_ungradable.treatment_runs)
    assert all_ungradable.attribution_verification_status == "inconclusive"

    def control_ungradable(arm, trajectory):
        return None if arm == "control" else trajectory.steps[-1].content == "right"

    one_arm_empty = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=patch,
            trials_per_arm=2,
            model_responder=_hinted_responder,
            grader=control_ungradable,
        )
    )
    assert one_arm_empty.outcome == "inconclusive"
    assert one_arm_empty.control_gradable_count == 0
    assert one_arm_empty.control_success_rate is None
    assert one_arm_empty.treatment_gradable_count == 2
    assert one_arm_empty.treatment_success_rate == pytest.approx(1.0)
    assert one_arm_empty.delta_success_rate is None
    assert one_arm_empty.attribution_verification_status == "inconclusive"


def test_counterfactual_patch_kinds_are_applied_and_secrets_redacted():
    trace_id = "counterfactual-source-patch"
    bundle, store, trajectory = _source(trace_id)
    secret = _fake_sk()
    patch = rp.CounterfactualPatch(
        override_system_prompt="new system " + secret,
        inject_hint="guidance " + secret,
        patch_memory={"note": "memory " + secret},
        override_context_policy={
            "strategy": "sliding_window",
            "max_messages": 2,
            "max_chars": 4096,
            "offload_threshold_chars": 2048,
        },
    )
    captured = []

    def responder(messages=None, step_index=None, **kwargs):
        captured.append(messages)
        return {"content": "done"}

    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=patch,
            trials_per_arm=1,
            model_responder=responder,
            grader=lambda trajectory: True,
        )
    )
    assert report.outcome == "unchanged"
    assert report.control_success_rate == pytest.approx(1.0)
    assert report.treatment_success_rate == pytest.approx(1.0)
    assert secret not in json.dumps(report.model_dump(mode="json"))
    assert "REDACTED" in report.patch.override_system_prompt
    assert "REDACTED" in report.patch.inject_hint
    assert "REDACTED" in report.patch.patch_memory["note"]
    assert report.patch.override_context_policy["strategy"] == "sliding_window"
    control_messages, treatment_messages = captured[0], captured[1]
    assert control_messages[0]["content"] == "sys"
    assert "new system" in treatment_messages[0]["content"]
    assert secret not in json.dumps(treatment_messages)
    assert any("guidance" in str(m.get("content")) for m in treatment_messages)
    assert any("working_memory" in str(m.get("content")) for m in treatment_messages)
    assert any("[REDACTED_SECRET]" in str(m.get("content")) for m in treatment_messages)
    control_replay = report.control_runs[0].replay_run
    treatment_replay = report.treatment_runs[0].replay_run
    assert control_replay.override_context_policy is None
    assert "new system" in treatment_replay.override_system_prompt
    assert "guidance" in treatment_replay.inject_hint
    assert "memory" in treatment_replay.patch_memory["note"]
    assert treatment_replay.override_context_policy["max_messages"] == 2
    control_ckpt_ref = control_replay.replay_trajectory.steps[-1].checkpoint_ref
    treatment_ckpt_ref = treatment_replay.replay_trajectory.steps[-1].checkpoint_ref
    control_ckpt = store.get(control_ckpt_ref)
    treatment_ckpt = store.get(treatment_ckpt_ref)
    assert len(control_ckpt.context_state["messages"]) == 3
    assert len(treatment_ckpt.context_state["messages"]) == 2
    assert secret not in json.dumps(treatment_ckpt.model_dump(mode="json"))
    source_checkpoint = store.get(trajectory.steps[0].checkpoint_ref)
    assert source_checkpoint.memory_state["working"]["entries"] == []
    assert source_checkpoint.context_state["messages"][0]["role"] == "assistant"


def test_counterfactual_detects_source_checkpoint_mutation_and_preserves_bundle():
    trace_id = "counterfactual-source-immutable"
    bundle, store, trajectory = _source(trace_id)
    bundle_before = bundle.model_dump(mode="json")
    bundle_id = bundle.bundle_id
    reference = trajectory.steps[0].checkpoint_ref
    original_ckpt = store.get(reference)
    raw = original_ckpt.model_dump(mode="json")
    raw["db_state"] = {"counter": 999}
    raw["db_state_hash"] = ""
    raw["checkpoint_sha256"] = ""
    tampered = h.StepCheckpoint.model_validate(raw)

    def tamper(_payload):
        store.put(tampered)

    engine = _engine(hooks=h.RuntimeHooks(on_step_start=tamper))
    with pytest.raises(rp.CounterfactualImmutabilityError):
        asyncio.run(
            engine.counterfactual_replay(
                bundle,
                trace_id,
                1,
                store,
                patch=rp.CounterfactualPatch(inject_hint="HINT"),
                trials_per_arm=1,
                model_responder=lambda messages=None, step_index=None, **kw: {"content": "ok"},
                grader=lambda trajectory: True,
            )
        )
    assert bundle.model_dump(mode="json") == bundle_before
    assert bundle.bundle_id == bundle_id
    assert store.get(reference) == tampered
    assert store.get(reference) != original_ckpt
    # A clean run against an untouched store still leaves sources intact.
    fresh_bundle, fresh_store, fresh_trajectory = _source("counterfactual-source-clean-ok")
    fresh_before = fresh_bundle.model_dump(mode="json")
    clean_ref = fresh_trajectory.steps[0].checkpoint_ref
    clean_ckpt = fresh_store.get(clean_ref)
    asyncio.run(
        _engine().counterfactual_replay(
            fresh_bundle,
            "counterfactual-source-clean-ok",
            1,
            fresh_store,
            patch=rp.CounterfactualPatch(
                override_system_prompt="clean sys",
                inject_hint="clean hint",
                patch_memory={"slot": {"v": 1}},
                override_context_policy={"strategy": "raw_append"},
            ),
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "ok"},
            grader=lambda trajectory: True,
        )
    )
    assert fresh_bundle.model_dump(mode="json") == fresh_before
    assert fresh_store.get(clean_ref) == clean_ckpt
