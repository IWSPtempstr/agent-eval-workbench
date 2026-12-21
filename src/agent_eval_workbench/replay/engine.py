"""Replay engine: exact recorded replay and stateful checkpoint resume."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping

from agent_eval_workbench.gateway.client import CassetteMismatchError
from agent_eval_workbench.harness.checkpoint import CheckpointIntegrityError
from agent_eval_workbench.harness.runtime import HarnessRuntime
from agent_eval_workbench.harness.spec import HarnessSpec
from agent_eval_workbench.schemas import trajectory as tr
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import ReplayRun

__all__ = ["CassetteMismatchError", "ReplayEngine"]


def _replay_id(mode, source_trace_id, from_step):
    key = f"{mode}:{source_trace_id}:{from_step}".encode()
    return hashlib.sha256(key).hexdigest()[:32]


def _find_trajectory(bundle, trace_id):
    for trajectory in bundle.trajectories:
        if trajectory.trace_id == trace_id:
            return trajectory
    raise ValueError(f"trace_id not found in bundle: {trace_id}")


def _snapshot_payload(bundle, ref):
    snapshot = (bundle.snapshots or {}).get(ref)
    if snapshot is None:
        return None
    return snapshot.model_dump(mode="json") if hasattr(snapshot, "model_dump") else snapshot


def _ref_matches_trace(bundle, ref, trace_id):
    snapshot = _snapshot_payload(bundle, ref)
    if isinstance(snapshot, Mapping) and snapshot.get("trace_id") is not None:
        return snapshot.get("trace_id") == trace_id
    return trace_id in ref


def _initial_checkpoint_ref(bundle, trajectory):
    trace_id = trajectory.trace_id
    meta = bundle.execution_metadata or {}
    table = meta.get("initial_checkpoint_refs")
    if isinstance(table, Mapping):
        candidate = table.get(trace_id)
        if isinstance(candidate, str) and candidate:
            return candidate
    snapshots = bundle.snapshots or {}
    candidates = sorted(
        ref
        for ref, snapshot in snapshots.items()
        if "initial" in ref
        and isinstance(snapshot, Mapping)
        and (
            snapshot.get("trace_id") == trace_id
            or (snapshot.get("trace_id") is None and trace_id in ref)
        )
    )
    if candidates:
        return candidates[0]
    meta_ref = meta.get("initial_checkpoint_ref")
    if isinstance(meta_ref, str) and meta_ref and _ref_matches_trace(bundle, meta_ref, trace_id):
        return meta_ref
    if isinstance(meta_ref, str) and meta_ref and len(bundle.trajectories) == 1:
        snapshot = _snapshot_payload(bundle, meta_ref)
        if not isinstance(snapshot, Mapping) or snapshot.get("trace_id") in (None, trace_id):
            return meta_ref
    return f"ckpt://{trace_id}/0/initial"


def _load_checkpoint(bundle, trajectory, from_step, store):
    if from_step < 0 or from_step > len(trajectory.steps):
        raise ValueError("from_step is out of range for trajectory")
    if from_step == 0:
        ref = _initial_checkpoint_ref(bundle, trajectory)
    else:
        ref = trajectory.steps[from_step - 1].checkpoint_ref
    if not ref:
        raise ValueError("missing checkpoint_ref for requested replay start")
    checkpoint = store.get(ref)
    snapshot = _snapshot_payload(bundle, ref)
    if snapshot is not None and canonical_json(snapshot) != canonical_json(
        checkpoint.model_dump(mode="json")
    ):
        raise CheckpointIntegrityError(
            f"checkpoint {ref!r} in store does not match source bundle snapshot"
        )
    return checkpoint


def _recorded_responses(trajectory, responses, from_step):
    if responses is None:
        out = {}
        for step in trajectory.steps[from_step:]:
            if step.actor_type != "agent":
                continue
            calls = []
            for call in step.tool_calls:
                d = {"call_id": call.call_id, "tool_name": call.tool_name}
                d["arguments"] = dict(call.arguments)
                calls.append(d)
            out[str(step.step_index)] = {"content": step.content, "tool_calls": calls}
        return out
    if isinstance(responses, Mapping):
        return {str(key): value for key, value in responses.items()}
    return {str(from_step + index): value for index, value in enumerate(responses)}


def _semantic(step):
    data = step.model_dump(mode="json", exclude={"span_id", "checkpoint_ref"})
    for key in ("pre_state_snapshot", "post_state_snapshot"):
        snap = data.get(key)
        if snap:
            d = {"state_hash": snap["state_hash"]}
            d["summary"] = snap.get("summary")
            data[key] = d
    return data


def _diff(original, replayed, from_step):
    issues = []
    expected_steps = list(original.steps[from_step:])
    actual_steps = list(replayed.steps)
    if original.status != replayed.status:
        issues.append({"field": "status", "expected": original.status, "actual": replayed.status})
    if original.terminal_state_hash != replayed.terminal_state_hash:
        issues.append({"field": "terminal_state_hash"})
    if len(expected_steps) != len(actual_steps):
        issues.append({"field": "step_count", "expected": len(expected_steps)})
        issues[-1]["actual"] = len(actual_steps)
    for expected, actual in zip(expected_steps, actual_steps, strict=False):
        if _semantic(expected) != _semantic(actual):
            issue = {"field": "step", "step_index": expected.step_index}
            issue.update(expected=_semantic(expected), actual=_semantic(actual))
            issues.append(issue)
    return issues


def _merge_trajectory(
    original,
    resumed,
    replay_id,
    trace_id,
    mode,
    from_step,
    *,
    seed=None,
    trial_index=None,
    cache_bypassed=None,
    redactor=None,
):
    raw = original.model_dump(mode="json")
    raw.update(
        trace_id=replay_id,
        parent_trace_id=trace_id,
        replay_mode=mode,
        replay_from_step=from_step,
        seed=resumed.seed if seed is None else seed,
        trial_index=resumed.trial_index if trial_index is None else trial_index,
    )
    steps = list(original.steps[:from_step]) + list(resumed.steps)
    raw["steps"] = [step.model_dump(mode="json") for step in steps]
    raw["status"] = resumed.status
    raw["terminal_state_hash"] = resumed.terminal_state_hash
    if cache_bypassed is not None:
        raw["cache_bypassed"] = cache_bypassed
    if resumed.runtime_cost_snapshot is not None:
        raw["runtime_cost_snapshot"] = resumed.runtime_cost_snapshot.model_dump(mode="json")
    if redactor is not None:
        raw = redactor.redact_obj(raw)
    return tr.TrajectoryIR.model_validate(raw)


def _merge_bundle(bundle, replay_bundle, trajectory):
    snaps = {**(bundle.snapshots or {}), **(replay_bundle.snapshots or {})}
    meta = {**(bundle.execution_metadata or {}), **(replay_bundle.execution_metadata or {})}
    trajectories = [t for t in bundle.trajectories if t.trace_id != trajectory.trace_id]
    trajectories.append(trajectory)
    return tr.EvalBundle(
        trajectories=trajectories,
        snapshots=snaps,
        cassette=bundle.cassette,
        artifacts=bundle.artifacts,
        execution_metadata=meta,
    )


class ReplayEngine:
    """Replays trajectories from stored checkpoints with exact or stateful resume."""

    def __init__(self, spec=None, **config):
        self.spec = spec or config.get("harness_spec")
        self.defaults = dict(config)
        if spec is not None:
            self.defaults["harness_spec"] = spec
        self.last_bundle = None

    def _build_runtime(self, config, bundle, trajectory, checkpoint, replay_id, store, from_step):
        meta = bundle.execution_metadata or {}
        if not config.get("system_prompt") and meta.get("system_prompt") is not None:
            config["system_prompt"] = meta["system_prompt"]
        if "tool_schema" not in config and meta.get("tool_schema") is not None:
            config["tool_schema"] = meta["tool_schema"]
        config.setdefault("agent_id", trajectory.agent_meta.agent_id)
        config.setdefault("model_name", trajectory.agent_meta.model_name)
        if config.get("trial_index") is None:
            config["trial_index"] = trajectory.trial_index
        if config.get("seed") is None:
            config["seed"] = trajectory.seed
        spec = config.pop("harness_spec", None) or config.pop("spec", None)
        if spec is None and meta.get("harness_spec"):
            spec = HarnessSpec.model_validate(meta["harness_spec"])
        factory = config.pop("runtime_factory", None)
        if factory is not None:
            runtime = factory()
            redactor = config.get("redactor")
            if redactor is not None and hasattr(runtime, "_bind_redactor"):
                runtime._bind_redactor(redactor)
        else:
            config["checkpoint_store"] = store
            config["trace_id"] = replay_id
            runtime = HarnessRuntime(spec, **config)
        runtime.checkpoint_store = store
        runtime.trace_id = replay_id
        runtime.restore_from_checkpoint(checkpoint)
        runtime._next_step_index = from_step
        return runtime

    async def exact_replay(
        self,
        bundle,
        trace_id,
        from_step,
        checkpoint_store,
        recorded_responses=None,
        **kwargs,
    ):
        config = {**self.defaults, **kwargs}
        raise_on_mismatch = config.pop("raise_on_mismatch", False)
        trajectory = _find_trajectory(bundle, trace_id)
        checkpoint = _load_checkpoint(bundle, trajectory, from_step, checkpoint_store)
        recorded = _recorded_responses(trajectory, recorded_responses, from_step)
        replay_id = config.pop("replay_trace_id", None) or _replay_id(
            "exact_replay", trace_id, from_step
        )
        try:
            runtime = self._build_runtime(
                config, bundle, trajectory, checkpoint, replay_id, checkpoint_store, from_step
            )
            cursor = {"index": 0}

            async def replay_responder(messages=None, step_index=None, **extra):
                index = step_index if step_index is not None else from_step + cursor["index"]
                cursor["index"] += 1
                key = str(index)
                if key not in recorded:
                    raise CassetteMismatchError(f"missing recorded response for step {key}")
                return copy.deepcopy(recorded[key])

            remaining = len(trajectory.steps) - from_step
            result = await runtime.run(
                replay_responder,
                trace_id=replay_id,
                max_new_steps=remaining,
                initial_state_hash=trajectory.initial_state_hash,
            )
            merged = _merge_trajectory(
                trajectory,
                result.trajectory,
                replay_id,
                trace_id,
                "exact_replay",
                from_step,
                seed=result.trajectory.seed,
                trial_index=result.trajectory.trial_index,
                redactor=getattr(runtime, "redactor", None),
            )
            issues = _diff(trajectory, result.trajectory, from_step)
        except Exception as exc:
            if raise_on_mismatch:
                raise CassetteMismatchError(str(exc)) from exc
            return self._failure(
                trace_id, replay_id, from_step, checkpoint, "exact_replay", exc, bundle, trajectory
            )
        replay_bundle = _merge_bundle(bundle, result.bundle, merged)
        if issues:
            if raise_on_mismatch:
                raise CassetteMismatchError("exact replay diverged from recorded trajectory")
            return ReplayRun(
                source_trace_id=trace_id,
                parent_trace_id=trace_id,
                replay_trace_id=replay_id,
                replay_mode="exact_replay",
                replay_from_step=from_step,
                checkpoint_ref=checkpoint.checkpoint_ref,
                passed=False,
                success=False,
                status="mismatch",
                error={"type": "CassetteMismatchError", "message": "step mismatch"},
                diff_summary={"steps": issues},
                trajectory=trajectory,
                replay_trajectory=merged,
                replay_bundle_id=replay_bundle.bundle_id,
            )
        return ReplayRun(
            source_trace_id=trace_id,
            parent_trace_id=trace_id,
            replay_trace_id=replay_id,
            replay_mode="exact_replay",
            replay_from_step=from_step,
            checkpoint_ref=checkpoint.checkpoint_ref,
            passed=True,
            success=True,
            status=merged.status,
            trajectory=trajectory,
            replay_trajectory=merged,
            replay_bundle_id=replay_bundle.bundle_id,
        )

    async def stateful_resume(
        self,
        bundle,
        trace_id,
        from_step,
        checkpoint_store,
        model_responder,
        **kwargs,
    ):
        config = {**self.defaults, **kwargs}
        trajectory = _find_trajectory(bundle, trace_id)
        checkpoint = _load_checkpoint(bundle, trajectory, from_step, checkpoint_store)
        replay_id = config.pop("replay_trace_id", None) or _replay_id(
            "stateful_resume", trace_id, from_step
        )
        try:
            runtime = self._build_runtime(
                config, bundle, trajectory, checkpoint, replay_id, checkpoint_store, from_step
            )
            result = await runtime.run(
                model_responder,
                trace_id=replay_id,
                initial_state_hash=trajectory.initial_state_hash,
            )
            merged = _merge_trajectory(
                trajectory,
                result.trajectory,
                replay_id,
                trace_id,
                "stateful_resume",
                from_step,
                seed=result.trajectory.seed,
                trial_index=result.trajectory.trial_index,
                redactor=getattr(runtime, "redactor", None),
            )
            merged_bundle = _merge_bundle(bundle, result.bundle, merged)
        except Exception as exc:
            return self._failure(
                trace_id,
                replay_id,
                from_step,
                checkpoint,
                "stateful_resume",
                exc,
                bundle,
                trajectory,
            )
        self.last_bundle = merged_bundle
        status = merged.status
        return ReplayRun(
            source_trace_id=trace_id,
            parent_trace_id=trace_id,
            replay_trace_id=replay_id,
            replay_mode="stateful_resume",
            replay_from_step=from_step,
            checkpoint_ref=checkpoint.checkpoint_ref,
            passed=status == "completed",
            success=True,
            status=status,
            trajectory=trajectory,
            replay_trajectory=merged,
            replay_bundle_id=merged_bundle.bundle_id,
            replay_result={"steps_added": len(result.trajectory.steps)},
        )

    async def counterfactual_replay(
        self,
        bundle,
        trace_id,
        from_step,
        checkpoint_store,
        patch=None,
        *,
        trials_per_arm=None,
        seeds=None,
        model_responder=None,
        responder=None,
        control_responder=None,
        treatment_responder=None,
        responders=None,
        grader=None,
        evaluator=None,
        redactor=None,
        runner=None,
        **kwargs,
    ):
        from agent_eval_workbench.replay.counterfactual import PairedCounterfactualRunner

        active_runner = runner or PairedCounterfactualRunner(self, redactor=redactor)
        return await active_runner.run(
            bundle,
            trace_id,
            from_step,
            checkpoint_store,
            patch,
            trials_per_arm=trials_per_arm,
            seeds=seeds,
            model_responder=model_responder,
            responder=responder,
            control_responder=control_responder,
            treatment_responder=treatment_responder,
            responders=responders,
            grader=grader,
            evaluator=evaluator,
            redactor=redactor,
            **kwargs,
        )

    def _failure(self, trace_id, replay_id, from_step, checkpoint, mode, exc, bundle, trajectory):
        return ReplayRun(
            source_trace_id=trace_id,
            parent_trace_id=trace_id,
            replay_trace_id=replay_id,
            replay_mode=mode,
            replay_from_step=from_step,
            checkpoint_ref=checkpoint.checkpoint_ref,
            passed=False,
            success=False,
            status="error",
            error={"type": type(exc).__name__, "message": str(exc)},
            trajectory=trajectory,
            replay_bundle_id=bundle.bundle_id,
        )
