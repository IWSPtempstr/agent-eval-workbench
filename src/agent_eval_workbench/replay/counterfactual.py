"""Paired counterfactual replay with redacted single-step interventions."""

from __future__ import annotations

import copy
import hashlib
import inspect
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from agent_eval_workbench.harness.artifacts import PrefixStabilityGuard
from agent_eval_workbench.harness.spec import ContextPolicySpec
from agent_eval_workbench.replay.engine import (
    ReplayEngine,
    _find_trajectory,
    _load_checkpoint,
    _merge_bundle,
    _merge_trajectory,
)
from agent_eval_workbench.schemas import trajectory as tr
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.schemas.results import ReplayRun
from agent_eval_workbench.security import SecretRedactor

CounterfactualOutcome = Literal["improved", "unchanged", "degraded", "inconclusive"]


class CounterfactualImmutabilityError(RuntimeError, ValueError):
    """Raised when a counterfactual run mutates source checkpoints or bundles."""


class CounterfactualPatch(StrictImmutableModel):
    override_system_prompt: str | None = None
    inject_hint: str | None = None
    patch_memory: Any = None
    override_context_policy: Any = None

    def redacted(self, redactor: SecretRedactor | None = None) -> CounterfactualPatch:
        raw = self.model_dump(mode="json")
        for key in ("patch_memory", "override_context_policy"):
            value = getattr(self, key)
            if hasattr(value, "model_dump"):
                raw[key] = value.model_dump(mode="json")
        return CounterfactualPatch.model_validate((redactor or SecretRedactor()).redact_obj(raw))


class CounterfactualTrialResult(StrictImmutableModel):
    arm: Literal["control", "treatment"]
    trial_index: int = Field(ge=0)
    seed: int
    replay_run: ReplayRun
    passed: bool | None = None
    terminal_status: str = Field(min_length=1)


class CounterfactualReport(StrictImmutableModel):
    source_trace_id: str = Field(min_length=1)
    from_step: int = Field(ge=0)
    checkpoint_ref: str = Field(min_length=1)
    trials_per_arm: int = Field(ge=1)
    patch: CounterfactualPatch = Field(default_factory=CounterfactualPatch)
    control_runs: list[CounterfactualTrialResult] = Field(default_factory=list)
    treatment_runs: list[CounterfactualTrialResult] = Field(default_factory=list)
    control_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    treatment_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    delta_success_rate: float | None = None
    outcome: CounterfactualOutcome = "inconclusive"
    control_gradable_count: int = Field(default=0, ge=0)
    treatment_gradable_count: int = Field(default=0, ge=0)
    attribution_verification_status: Literal["replay_supported", "inconclusive"] = "inconclusive"


def _rebuild_prefix(runtime, prompt: str, policy: ContextPolicySpec) -> None:
    cm = runtime.context_manager
    cm._system_prompt = prompt
    guard = PrefixStabilityGuard(
        prompt, runtime.tool_schema, enforce_static_prefix=policy.enforce_static_prefix
    )
    cm.prefix_guard = guard
    cm.static_prefix_sha256 = guard.static_prefix_sha256


def _apply_context_policy(runtime, override: Any) -> None:
    cm = runtime.context_manager
    if isinstance(override, Mapping):
        merged = cm.policy.model_dump(mode="json")
        merged.update(dict(override))
        policy = ContextPolicySpec.model_validate(merged)
    elif hasattr(override, "model_dump"):
        policy = ContextPolicySpec.model_validate(override.model_dump(mode="json"))
    else:
        raise ValueError("override_context_policy must be a mapping or ContextPolicySpec")
    cm.policy = policy
    cm._patterns = tuple(re.compile(p, re.IGNORECASE) for p in policy.protected_entity_patterns)
    _rebuild_prefix(runtime, cm._system_prompt, policy)


def _apply_memory(runtime, patch_memory: Any) -> None:
    if not isinstance(patch_memory, Mapping):
        raise ValueError("patch_memory must be a mapping")
    working = runtime.memory_manager.working_memory
    for key, value in patch_memory.items():
        working.set(str(key), copy.deepcopy(value))


def _apply_patch(runtime, patch: CounterfactualPatch) -> None:
    if patch.override_context_policy is not None:
        _apply_context_policy(runtime, patch.override_context_policy)
    if patch.override_system_prompt is not None:
        runtime.system_prompt = patch.override_system_prompt
        _rebuild_prefix(runtime, patch.override_system_prompt, runtime.context_manager.policy)
    if patch.patch_memory is not None:
        _apply_memory(runtime, patch.patch_memory)
    if patch.inject_hint is not None:
        runtime.context_manager.add_message("user", patch.inject_hint, name="counterfactual_hint")


def _coerce_passed(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if not isinstance(value, Mapping) or value.get("verdict") == "ungradable":
        return None
    for key in ("passed", "workbench_passed", "benchmark_passed"):
        if isinstance(value.get(key), bool):
            return value[key]
    return {"pass": True, "fail": False}.get(value.get("verdict"))


async def _call_grader(grader: Any, context: Mapping[str, Any]) -> bool | None:
    status = context["terminal_status"]
    if grader is None or (context["replay_trajectory"] is None and status == "error"):
        return None if status == "error" else status == "completed"
    try:
        params = inspect.signature(grader).parameters
    except (TypeError, ValueError):
        params = {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        outcome = grader(**dict(context))
    else:
        kwargs = {name: context[name] for name in params if name in context}
        if kwargs:
            outcome = grader(**kwargs)
        else:
            kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            positional = [p for p in params.values() if p.kind in kinds]
            outcome = grader(context["replay_trajectory"]) if positional else grader()
    if inspect.isawaitable(outcome):
        outcome = await outcome
    return _coerce_passed(outcome)


def _trial_replay_id(trace_id, from_step, arm, index, seed, patch: CounterfactualPatch) -> str:
    payload = [trace_id, from_step, arm, index, seed, patch.model_dump(mode="json")]
    key = canonical_json({"mode": "counterfactual_replay", "payload": payload}).encode()
    return hashlib.sha256(key).hexdigest()[:32]


def _normalize_seeds(trials_per_arm, seeds) -> tuple[int, tuple[int, ...]]:
    if seeds is not None:
        items = tuple(seeds)
        if not items or any(type(seed) is not int for seed in items):
            raise ValueError("seeds must be a non-empty list of integers")
        if trials_per_arm is not None and len(items) != trials_per_arm:
            raise ValueError("seeds length must match trials_per_arm")
        return len(items), items
    count = 1 if trials_per_arm is None else trials_per_arm
    if type(count) is not int or count < 1:
        raise ValueError("trials_per_arm must be a positive integer")
    return count, tuple(range(count))


def _snapshot(bundle, checkpoint) -> tuple[str, str]:
    return (
        canonical_json(bundle.model_dump(mode="json")),
        canonical_json(checkpoint.model_dump(mode="json")),
    )


def _assert_unchanged(label, bundle, checkpoint, store, baseline) -> None:
    bundle_raw, ckpt_raw = baseline
    if canonical_json(bundle.model_dump(mode="json")) != bundle_raw:
        raise CounterfactualImmutabilityError(f"source EvalBundle mutated {label}")
    if canonical_json(checkpoint.model_dump(mode="json")) != ckpt_raw:
        raise CounterfactualImmutabilityError(f"original StepCheckpoint mutated {label}")
    try:
        stored = store.get(checkpoint.checkpoint_ref)
    except Exception as exc:
        raise CounterfactualImmutabilityError(f"stored StepCheckpoint mutated {label}") from exc
    if canonical_json(stored.model_dump(mode="json")) != ckpt_raw:
        raise CounterfactualImmutabilityError(f"stored StepCheckpoint mutated {label}")


def _arm_stats(runs: Sequence[CounterfactualTrialResult]) -> tuple[int, float | None]:
    gradable = [run.passed for run in runs if run.passed is not None]
    if not gradable:
        return 0, None
    return len(gradable), sum(1 for value in gradable if value) / len(gradable)


class PairedCounterfactualRunner:
    """Runs paired control/treatment trials from one shared pre-step checkpoint."""

    def __init__(self, engine=None, *, redactor: SecretRedactor | None = None, **engine_config):
        if engine is None:
            engine = ReplayEngine(**engine_config)
        elif not isinstance(engine, ReplayEngine) and not hasattr(engine, "_build_runtime"):
            engine = ReplayEngine(engine, **engine_config)
        self.engine = engine
        self.redactor = redactor or engine.defaults.get("redactor") or SecretRedactor()

    async def run(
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
        grader=None,
        evaluator=None,
        redactor=None,
        **kwargs,
    ) -> CounterfactualReport:
        control_responder = kwargs.pop("control_responder", None)
        treatment_responder = kwargs.pop("treatment_responder", None)
        kwargs.pop("responders", None)
        active_redactor = redactor or self.redactor
        raw_patch = patch or CounterfactualPatch()
        if isinstance(raw_patch, Mapping):
            raw_patch = CounterfactualPatch.model_validate(dict(raw_patch))
        if not isinstance(raw_patch, CounterfactualPatch):
            raise TypeError("patch must be a CounterfactualPatch or mapping")
        redacted_patch = raw_patch.redacted(active_redactor)
        trial_count, seed_list = _normalize_seeds(trials_per_arm, seeds)
        trajectory = _find_trajectory(bundle, trace_id)
        checkpoint = _load_checkpoint(bundle, trajectory, from_step, checkpoint_store)
        baseline = _snapshot(bundle, checkpoint)
        active_grader = grader if grader is not None else evaluator
        config = {**self.engine.defaults, **kwargs}
        if (meta := bundle.execution_metadata or {}).get("system_prompt") is not None:
            config["system_prompt"] = meta["system_prompt"]
        fallback = model_responder if model_responder is not None else responder
        arm_responders = {
            "control": control_responder or fallback,
            "treatment": treatment_responder or fallback,
        }

        paired: dict[str, list[CounterfactualTrialResult]] = {}
        for arm in ("control", "treatment"):
            trials: list[CounterfactualTrialResult] = []
            for trial_index, seed in enumerate(seed_list):
                replay_id = _trial_replay_id(
                    trace_id, from_step, arm, trial_index, seed, redacted_patch
                )
                fields = redacted_patch.model_dump(mode="json") if arm == "treatment" else {}
                _assert_unchanged("before trial", bundle, checkpoint, checkpoint_store, baseline)
                runtime = merged = merged_bundle = error = replay_result = None
                try:
                    run_config = dict(config)
                    run_config["seed"], run_config["trial_index"] = seed, trial_index
                    runtime = self.engine._build_runtime(
                        run_config,
                        bundle,
                        trajectory,
                        checkpoint,
                        replay_id,
                        checkpoint_store,
                        from_step,
                    )
                    runtime.trial_index, runtime.seed = trial_index, seed
                    if arm == "treatment":
                        _apply_patch(runtime, redacted_patch)
                    result = await runtime.run(
                        arm_responders[arm],
                        trace_id=replay_id,
                        initial_state_hash=trajectory.initial_state_hash,
                        trial_index=trial_index,
                        seed=seed,
                    )
                    merged = _merge_trajectory(
                        trajectory,
                        result.trajectory,
                        replay_id,
                        trace_id,
                        "counterfactual_replay",
                        from_step,
                    )
                    merged = tr.TrajectoryIR.model_validate(
                        {**merged.model_dump(mode="json"), "cache_bypassed": True}
                    )
                    merged_bundle = _merge_bundle(bundle, result.bundle, merged)
                    status = merged.status
                    replay_result = {
                        "steps_added": len(result.trajectory.steps),
                        "cache_bypassed": True,
                        "arm": arm,
                    }
                except Exception as exc:
                    status = "error"
                    error = {
                        "type": type(exc).__name__,
                        "message": active_redactor.redact_text(str(exc)),
                    }
                _assert_unchanged("after trial", bundle, checkpoint, checkpoint_store, baseline)
                run = ReplayRun(
                    source_trace_id=trace_id,
                    parent_trace_id=trace_id,
                    replay_trace_id=replay_id,
                    replay_mode="counterfactual_replay",
                    replay_from_step=from_step,
                    checkpoint_ref=checkpoint.checkpoint_ref,
                    cache_bypassed=True,
                    counterfactual_patch=fields or None,
                    override_system_prompt=fields.get("override_system_prompt"),
                    inject_hint=fields.get("inject_hint"),
                    patch_memory=fields.get("patch_memory"),
                    override_context_policy=fields.get("override_context_policy"),
                    passed=status == "completed",
                    success=status != "error",
                    error=error,
                    status=status,
                    trajectory=trajectory,
                    replay_trajectory=merged,
                    replay_bundle_id=merged_bundle.bundle_id if merged_bundle else bundle.bundle_id,
                    replay_result=replay_result,
                )
                context = {
                    "trajectory": merged,
                    "replay_trajectory": merged,
                    "run": run,
                    "replay_run": run,
                    "result": run,
                    "bundle": merged_bundle,
                    "arm": arm,
                    "trial_index": trial_index,
                    "seed": seed,
                    "patch": redacted_patch,
                    "terminal_status": status,
                    "db_state": runtime.sandbox.get_state() if runtime is not None else None,
                }
                passed = await _call_grader(active_grader, context)
                trials.append(
                    CounterfactualTrialResult(
                        arm=arm,
                        trial_index=trial_index,
                        seed=seed,
                        replay_run=run,
                        passed=passed,
                        terminal_status=status,
                    )
                )
            paired[arm] = trials
        control_runs, treatment_runs = paired["control"], paired["treatment"]
        control_count, control_rate = _arm_stats(control_runs)
        treatment_count, treatment_rate = _arm_stats(treatment_runs)
        if control_count == 0 or treatment_count == 0:
            delta, outcome, verification = None, "inconclusive", "inconclusive"
        else:
            delta = treatment_rate - control_rate
            outcome = "improved" if delta > 0 else "degraded" if delta < 0 else "unchanged"
            verification = "replay_supported" if outcome == "improved" else "inconclusive"
        return CounterfactualReport(
            source_trace_id=trace_id,
            from_step=from_step,
            checkpoint_ref=checkpoint.checkpoint_ref,
            trials_per_arm=trial_count,
            patch=redacted_patch,
            control_runs=control_runs,
            treatment_runs=treatment_runs,
            control_success_rate=control_rate,
            treatment_success_rate=treatment_rate,
            delta_success_rate=delta,
            outcome=outcome,
            control_gradable_count=control_count,
            treatment_gradable_count=treatment_count,
            attribution_verification_status=verification,
        )

    counterfactual_replay = run


__all__ = [
    "CounterfactualImmutabilityError",
    "CounterfactualOutcome",
    "CounterfactualPatch",
    "CounterfactualReport",
    "CounterfactualTrialResult",
    "PairedCounterfactualRunner",
]
