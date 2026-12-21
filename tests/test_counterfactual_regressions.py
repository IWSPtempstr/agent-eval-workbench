"""Phase 2B Fix Batch 2 regressions for D-04, D-05, D-12..D-17."""

from __future__ import annotations

import asyncio
import json

import pytest

from agent_eval_workbench import harness as h
from agent_eval_workbench import replay as rp
from agent_eval_workbench import sandbox as sb
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}
SENSITIVE_MARKER = "SYNTH-CANARY-D05-DO-NOT-LEAK-9f3a2b7c"


def _spec(max_messages=20):
    context = h.ContextPolicySpec(
        strategy="raw_append",
        max_messages=max_messages,
        max_chars=4096,
        offload_threshold_chars=2048,
    )
    return h.HarnessSpec(name="cf-regression-harness", version="1.0.0", context=context)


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


def _source(
    trace_id,
    responses=None,
    *,
    sandbox_state=None,
    initial_user_message=None,
    checkpoint_store=None,
    system_prompt="sys",
    redactor=None,
):
    sandbox = sb.StatefulSandbox(sandbox_state if sandbox_state is not None else {"counter": 0})
    kw = {
        "tools": [_counter_tool(sandbox)],
        "sandbox": sandbox,
        "system_prompt": system_prompt,
        "tool_schema": {},
        "trace_id": trace_id,
        "task_id": "task-cf-regressions",
        "checkpoint_store": checkpoint_store,
    }
    if redactor is not None:
        kw["redactor"] = redactor
    runtime = h.HarnessRuntime(_spec(), **kw)
    if responses is None:
        responses = [
            {
                "content": None,
                "tool_calls": [{"call_id": "c1", "tool_name": "bump", "arguments": {"n": 1}}],
            },
            {"content": "wrong"},
        ]
    run_kwargs = {}
    if initial_user_message is not None:
        run_kwargs["initial_user_message"] = initial_user_message
    result = asyncio.run(runtime.run(responses, **run_kwargs))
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


def _source_with_two_tool_steps(trace_id):
    responses = [
        {
            "content": None,
            "tool_calls": [{"call_id": "c1", "tool_name": "bump", "arguments": {"n": 1}}],
        },
        {
            "content": None,
            "tool_calls": [{"call_id": "c2", "tool_name": "bump", "arguments": {"n": 1}}],
        },
        {"content": "done"},
    ]
    return _source(trace_id, responses)


def test_d04_paired_stats_ignore_arms_without_common_gradable_pairs():
    trace_id = "cf-d04-no-common-pair"
    bundle, store, _ = _source(trace_id)

    def grader(arm, trial_index):
        if arm == "control":
            return {0: False, 1: None}[trial_index]
        return {0: None, 1: True}[trial_index]

    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="HINT"),
            trials_per_arm=2,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
            grader=grader,
        )
    )
    assert report.control_gradable_count == 1
    assert report.treatment_gradable_count == 1
    assert report.control_success_rate == pytest.approx(0.0)
    assert report.treatment_success_rate == pytest.approx(1.0)
    assert report.delta_success_rate is None
    assert report.outcome == "inconclusive"
    assert report.attribution_verification_status == "inconclusive"
    assert report.paired_gradable_count == 0
    assert report.paired_coverage == pytest.approx(0.0)
    assert report.improved_pair_count == 0
    assert report.degraded_pair_count == 0
    assert report.unchanged_pair_count == 0


def test_d04_paired_delta_uses_common_gradable_pairs_and_counts_directions():
    trace_id = "cf-d04-common-pairs"
    bundle, store, _ = _source(trace_id)
    control_values = [False, True, None]
    treatment_values = [None, True, True]

    def grader(arm, trial_index):
        values = control_values if arm == "control" else treatment_values
        return values[trial_index]

    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="HINT"),
            trials_per_arm=3,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
            grader=grader,
        )
    )
    assert report.paired_gradable_count == 1
    assert report.paired_coverage == pytest.approx(1 / 3)
    assert report.delta_success_rate == pytest.approx(0.0)
    assert report.outcome == "unchanged"
    assert report.attribution_verification_status == "inconclusive"
    assert report.unchanged_pair_count == 1
    assert report.improved_pair_count == 0
    assert report.degraded_pair_count == 0
    assert report.control_success_rate == pytest.approx(0.5)
    assert report.treatment_success_rate == pytest.approx(1.0)

    directional = {
        "control": [False, True, False, None],
        "treatment": [True, False, False, True],
    }
    directional_report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="HINT"),
            trials_per_arm=4,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
            grader=lambda arm, trial_index: directional[arm][trial_index],
        )
    )
    assert directional_report.paired_gradable_count == 3
    assert directional_report.paired_coverage == pytest.approx(0.75)
    assert directional_report.delta_success_rate == pytest.approx(0.0)
    assert directional_report.outcome == "unchanged"
    assert directional_report.improved_pair_count == 1
    assert directional_report.degraded_pair_count == 1
    assert directional_report.unchanged_pair_count == 1


def test_d05_active_redactor_scrubs_derived_trace_checkpoints_and_files(tmp_path):
    trace_id = "cf-d05-redaction"
    store = h.CheckpointStore(tmp_path)
    bundle, store, trajectory = _source(trace_id, checkpoint_store=store)
    redactor = SecretRedactor(extra_literals=[SENSITIVE_MARKER], include_env=False)
    captured = []

    def responder(messages=None, step_index=None, **kwargs):
        captured.append(messages)
        return {"content": f"answer {SENSITIVE_MARKER}"}

    patch = rp.CounterfactualPatch(
        override_system_prompt=f"system {SENSITIVE_MARKER}",
        inject_hint=f"hint {SENSITIVE_MARKER}",
        patch_memory={"note": f"memory {SENSITIVE_MARKER}"},
    )
    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=patch,
            trials_per_arm=1,
            model_responder=responder,
            grader=lambda replay_trajectory: True,
            redactor=redactor,
        )
    )
    serialized = json.dumps(report.model_dump(mode="json"))
    assert SENSITIVE_MARKER not in serialized
    assert REDACTED_TOKEN in serialized
    for run in report.control_runs + report.treatment_runs:
        replay_run = run.replay_run
        assert SENSITIVE_MARKER not in json.dumps(replay_run.model_dump(mode="json"))
        assert replay_run.replay_trajectory is not None
        for step in replay_run.replay_trajectory.steps:
            ckpt = store.get(step.checkpoint_ref)
            assert SENSITIVE_MARKER not in json.dumps(ckpt.model_dump(mode="json"))
    assert all(SENSITIVE_MARKER not in json.dumps(messages) for messages in captured)
    for path in tmp_path.iterdir():
        assert SENSITIVE_MARKER not in path.read_text(encoding="utf-8")
    assert store.get(trajectory.steps[0].checkpoint_ref) is not None


def test_d05_runtime_propagates_redactor_to_injected_components():
    redactor = SecretRedactor(extra_literals=[SENSITIVE_MARKER], include_env=False)
    sandbox = sb.StatefulSandbox({"counter": 0})
    context_manager = h.ContextManager(_spec(), system_prompt="sys", tool_schema={})
    memory_manager = h.MemoryManager(_spec().memory)
    registry = h.ToolRegistry()
    registry.register(_counter_tool(sandbox))
    pipeline = h.ToolMiddlewarePipeline(registry, _spec().tools)
    runtime = h.HarnessRuntime(
        _spec(),
        sandbox=sandbox,
        context_manager=context_manager,
        memory_manager=memory_manager,
        tool_pipeline=pipeline,
        system_prompt="sys",
        tool_schema={},
        trace_id=f"trace-d05-runtime-{SENSITIVE_MARKER[:8]}",
        redactor=redactor,
    )
    result = asyncio.run(runtime.run([{"content": f"final {SENSITIVE_MARKER}"}]))
    assert SENSITIVE_MARKER not in json.dumps(result.trajectory.model_dump(mode="json"))
    assert SENSITIVE_MARKER not in json.dumps(result.bundle.model_dump(mode="json"))
    assert context_manager._redactor is redactor
    assert memory_manager._redactor is redactor
    assert pipeline._redactor is redactor
    assert runtime.checkpoint_store._redactor is redactor


def test_d12_multi_trace_initial_checkpoint_and_initial_message_preserved():
    spec = _spec()
    shared_store = h.CheckpointStore()
    sandbox_a = sb.StatefulSandbox({"counter": 100})
    sandbox_b = sb.StatefulSandbox({"counter": 200})
    runtime_a = h.HarnessRuntime(
        spec,
        tools=[_counter_tool(sandbox_a)],
        sandbox=sandbox_a,
        system_prompt="sys",
        tool_schema={},
        trace_id="trace-d12-aaaaaaaaaa",
        checkpoint_store=shared_store,
    )
    result_a = asyncio.run(runtime_a.run(["answer-a"], initial_user_message="ORIGINAL-TASK-A"))
    runtime_b = h.HarnessRuntime(
        spec,
        tools=[_counter_tool(sandbox_b)],
        sandbox=sandbox_b,
        system_prompt="sys",
        tool_schema={},
        trace_id="trace-d12-bbbbbbbbbb",
        checkpoint_store=shared_store,
    )
    result_b = asyncio.run(runtime_b.run(["answer-b"], initial_user_message="ORIGINAL-TASK-B"))
    combined_meta = dict(result_a.bundle.execution_metadata)
    bundle = result_a.bundle.model_validate(
        {
            **result_a.bundle.model_dump(mode="json"),
            "trajectories": [
                result_a.trajectory.model_dump(mode="json"),
                result_b.trajectory.model_dump(mode="json"),
            ],
            "snapshots": {
                **result_a.bundle.snapshots,
                **result_b.bundle.snapshots,
            },
            "execution_metadata": combined_meta,
            "bundle_id": None,
        }
    )
    initial_ref_b = "ckpt://trace-d12-bbbbbbbbbb/0/initial"
    initial_b = shared_store.get(initial_ref_b)
    assert initial_b.context_state["messages"][0]["content"] == "ORIGINAL-TASK-B"
    assert result_a.bundle.execution_metadata["initial_checkpoint_ref"] != initial_ref_b

    captured = []

    def responder(messages=None, step_index=None, **kwargs):
        captured.append(messages)
        return {"content": "resumed-b"}

    engine = rp.ReplayEngine(harness_spec=spec, system_prompt="sys", tool_schema={})
    resumed = asyncio.run(
        engine.stateful_resume(
            bundle,
            "trace-d12-bbbbbbbbbb",
            0,
            shared_store,
            responder,
        )
    )
    assert resumed.success is True
    assert resumed.replay_trajectory.steps[-1].content == "resumed-b"
    assert resumed.replay_trajectory.seed == result_b.trajectory.seed
    assert resumed.replay_trajectory.trial_index == result_b.trajectory.trial_index
    blob = json.dumps(captured[0])
    assert "ORIGINAL-TASK-B" in blob and "ORIGINAL-TASK-A" not in blob


def test_d12_store_snapshot_identity_mismatch_rejects_replay():
    trace_id = "cf-d12-identity-check"
    bundle, store, trajectory = _source(trace_id)
    ref = trajectory.steps[0].checkpoint_ref
    original = store.get(ref)
    raw = original.model_dump(mode="json")
    raw["db_state"] = {"counter": 999}
    raw["db_state_hash"] = ""
    raw["checkpoint_sha256"] = ""
    tampered = h.StepCheckpoint.model_validate(raw)
    store.put(tampered)
    assert store.get(ref) == tampered
    engine = _engine()
    with pytest.raises((h.CheckpointIntegrityError, ValueError)):
        asyncio.run(
            engine.stateful_resume(
                bundle, trace_id, 1, store, lambda messages=None, step_index=None, **kw: "x"
            )
        )
    with pytest.raises((h.CheckpointIntegrityError, ValueError)):
        asyncio.run(
            _engine().counterfactual_replay(
                bundle,
                trace_id,
                1,
                store,
                model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
                grader=lambda replay_trajectory: True,
            )
        )


def test_d13_seed_trial_and_cache_bypassed_reach_responder_and_checkpoints():
    trace_id = "cf-d13-context-check"
    bundle, store, _ = _source(trace_id)
    calls = []

    def responder(
        messages=None,
        step_index=None,
        seed=None,
        trial_index=None,
        cache_bypassed=None,
        context=None,
        **kwargs,
    ):
        calls.append((seed, trial_index, cache_bypassed, context))
        return {"content": "ok"}

    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="HINT"),
            seeds=[7, 11],
            model_responder=responder,
            grader=lambda replay_trajectory: True,
        )
    )
    assert len(calls) == 4
    observed = {
        (seed, trial_index, cache_bypassed) for seed, trial_index, cache_bypassed, _ in calls
    }
    assert observed == {(7, 0, True), (11, 1, True)}
    for seed, trial_index, cache_bypassed, context in calls:
        assert cache_bypassed is True
        assert context["seed"] == seed and context["trial_index"] == trial_index
        assert context["cache_bypassed"] is True
    for run in report.control_runs + report.treatment_runs:
        replay = run.replay_run
        assert replay.replay_trajectory.seed == run.seed
        assert replay.replay_trajectory.trial_index == run.trial_index
        ckpt = store.get(replay.replay_trajectory.steps[-1].checkpoint_ref)
        assert ckpt.rng_seed == run.seed

    def legacy_responder(messages=None, step_index=None):
        return {"content": "legacy-ok"}

    legacy = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            trials_per_arm=1,
            model_responder=legacy_responder,
            grader=lambda replay_trajectory: True,
        )
    )
    assert legacy.control_runs[0].terminal_status == "completed"
    assert legacy.control_runs[0].replay_run.replay_trajectory.steps[-1].content == "legacy-ok"

    cached = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {
                "content": "stale",
                "cache_hit": True,
            },
            grader=lambda replay_trajectory: True,
        )
    )
    assert all(run.terminal_status == "error" for run in cached.control_runs)
    assert all("cached response" in run.replay_run.error["message"] for run in cached.control_runs)


def test_d14_grader_tampering_source_store_is_rejected_and_history_preserved():
    trace_id = "cf-d14-immutability"
    bundle, store, trajectory = _source(trace_id)
    reference = trajectory.steps[0].checkpoint_ref
    original = store.get(reference)
    raw = original.model_dump(mode="json")
    raw["db_state"] = {"counter": 777}
    raw["db_state_hash"] = ""
    raw["checkpoint_sha256"] = ""
    tampered = h.StepCheckpoint.model_validate(raw)

    def tampering_grader(replay_trajectory):
        store.put(tampered)
        return True

    with pytest.raises(rp.CounterfactualImmutabilityError):
        asyncio.run(
            _engine().counterfactual_replay(
                bundle,
                trace_id,
                1,
                store,
                trials_per_arm=1,
                model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
                grader=tampering_grader,
            )
        )
    assert store.get(reference) == tampered

    history_bundle, history_store, source_trajectory = _source("cf-d14-history-check")
    source_ref = source_trajectory.steps[0].checkpoint_ref
    first = asyncio.run(
        _engine().counterfactual_replay(
            history_bundle,
            "cf-d14-history-check",
            1,
            history_store,
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "first"},
            grader=lambda replay_trajectory: True,
        )
    )
    first_refs = [
        step.checkpoint_ref for step in first.control_runs[0].replay_run.replay_trajectory.steps[1:]
    ]
    assert first_refs and all(ref != source_ref for ref in first_refs)
    assert all(ref.startswith("ckpt://counterfactual/") for ref in first_refs)
    first_payloads = {ref: history_store.get(ref).model_dump(mode="json") for ref in first_refs}
    second = asyncio.run(
        _engine().counterfactual_replay(
            history_bundle,
            "cf-d14-history-check",
            1,
            history_store,
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "second"},
            grader=lambda replay_trajectory: True,
        )
    )
    second_refs = [
        step.checkpoint_ref
        for step in second.control_runs[0].replay_run.replay_trajectory.steps[1:]
    ]
    assert set(first_refs).isdisjoint(second_refs)
    for ref in first_refs:
        assert history_store.get(ref).model_dump(mode="json") == first_payloads[ref]


def test_d15_apply_policy_and_override_context_policy_before_model_call():
    policy = h.ContextPolicySpec(
        strategy="raw_append",
        max_messages=10,
        max_chars=4096,
        offload_threshold_chars=2048,
    )
    manager = h.ContextManager(policy, system_prompt="sys", tool_schema={})
    for index in range(5):
        manager.add_message("user", f"m{index}")
    assert len(manager.messages) == 5
    new_policy = policy.model_copy(update={"strategy": "sliding_window", "max_messages": 2})
    manager.apply_policy(new_policy)
    assert manager.policy == new_policy
    assert len(manager.messages) == 2
    assert [m.content for m in manager.messages] == ["m3", "m4"]
    assert manager.compaction_events[-1].removed_count == 3

    trace_id = "cf-d15-context-policy"
    bundle, store, _ = _source_with_two_tool_steps(trace_id)
    captured = []

    def responder(messages=None, step_index=None, **kwargs):
        captured.append(messages)
        return {"content": "done"}

    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            2,
            store,
            patch=rp.CounterfactualPatch(
                override_context_policy={"strategy": "sliding_window", "max_messages": 2}
            ),
            trials_per_arm=1,
            model_responder=responder,
            grader=lambda replay_trajectory: True,
        )
    )
    treatment = report.treatment_runs[0].replay_run
    assert treatment.override_context_policy["strategy"] == "sliding_window"
    assert treatment.inject_hint is None and report.patch.inject_hint is None
    control_messages, treatment_messages = captured[0], captured[1]
    assert len(control_messages) > len(treatment_messages)
    assert len(treatment_messages) == 3
    treatment_ckpt = store.get(treatment.replay_trajectory.steps[-1].checkpoint_ref)
    assert len(treatment_ckpt.context_state["messages"]) == 2


def test_d16_passed_is_ungradable_none_and_distinct_from_success():
    trace_id = "cf-d16-passed-check"
    bundle, store, _ = _source(trace_id)

    failing = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
            grader=lambda replay_trajectory: False,
        )
    )
    for run in failing.control_runs + failing.treatment_runs:
        assert run.replay_run.success is True
        assert run.replay_run.passed is False
        assert run.passed is False

    ungradable = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
            grader=lambda replay_trajectory: {"verdict": "ungradable"},
        )
    )
    for run in ungradable.control_runs + ungradable.treatment_runs:
        assert run.replay_run.success is True
        assert run.replay_run.passed is None
        assert run.passed is None

    no_grader = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            trials_per_arm=1,
            model_responder=lambda messages=None, step_index=None, **kw: {"content": "x"},
        )
    )
    for run in no_grader.control_runs + no_grader.treatment_runs:
        assert run.replay_run.success is True
        assert run.replay_run.passed is None
    assert no_grader.delta_success_rate is None
    assert no_grader.outcome == "inconclusive"


def test_d17_responders_are_explicitly_honored_and_validated():
    trace_id = "cf-d17-responders"
    bundle, store, _ = _source(trace_id)
    seen = {"control": 0, "treatment": 0}

    def control_responder(messages=None, step_index=None, **kw):
        seen["control"] += 1
        return {"content": "wrong"}

    def treatment_responder(messages=None, step_index=None, **kw):
        seen["treatment"] += 1
        return {"content": "right"}

    report = asyncio.run(
        _engine().counterfactual_replay(
            bundle,
            trace_id,
            1,
            store,
            patch=rp.CounterfactualPatch(inject_hint="HINT"),
            trials_per_arm=1,
            responders={"control": control_responder, "treatment": treatment_responder},
            grader=lambda replay_trajectory: replay_trajectory.steps[-1].content == "right",
        )
    )
    assert seen == {"control": 1, "treatment": 1}
    assert report.control_success_rate == pytest.approx(0.0)
    assert report.treatment_success_rate == pytest.approx(1.0)
    assert report.outcome == "improved"

    with pytest.raises(TypeError):
        asyncio.run(
            _engine().counterfactual_replay(
                bundle,
                trace_id,
                1,
                store,
                trials_per_arm=1,
                responders=["not", "a", "mapping"],
                grader=lambda replay_trajectory: True,
            )
        )
    with pytest.raises(ValueError):
        asyncio.run(
            _engine().counterfactual_replay(
                bundle,
                trace_id,
                1,
                store,
                trials_per_arm=1,
                responders={"control": control_responder, "other": treatment_responder},
                grader=lambda replay_trajectory: True,
            )
        )
    with pytest.raises(ValueError):
        asyncio.run(
            _engine().counterfactual_replay(
                bundle,
                trace_id,
                1,
                store,
                trials_per_arm=1,
                control_responder=control_responder,
                responders={"control": control_responder},
                grader=lambda replay_trajectory: True,
            )
        )
