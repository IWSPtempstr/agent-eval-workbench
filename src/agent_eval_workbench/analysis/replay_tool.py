"""Policy-gated asynchronous counterfactual replay facade and shared budget ledger."""

from __future__ import annotations

import asyncio
import copy
import inspect
import math
import shlex
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench import cli_run_exec as _exec
from agent_eval_workbench.analysis import formats as _fmt
from agent_eval_workbench.analysis.io_safety import (
    AnalysisError,
    redact_deep,
    resolve_and_read_json,
)
from agent_eval_workbench.cli_replay import _SnapshotCheckpointStore
from agent_eval_workbench.harness.checkpoint import StepCheckpoint
from agent_eval_workbench.replay import CounterfactualPatch, PairedCounterfactualRunner
from agent_eval_workbench.replay.engine import ReplayEngine
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor

_STR_KEYS = ("override_system_prompt", "inject_hint", "override_context_policy")
_ALLOWED = frozenset((*_STR_KEYS, "patch_memory"))
_TRAJ_KEYS = ("trajectories", "traces", "trajectory_irs")
_BUNDLE_KEYS = (
    *_TRAJ_KEYS,
    "snapshots",
    "state_snapshots",
    "cassette",
    "artifacts",
    "execution_metadata",
)


@dataclass(frozen=True)
class ReplayPolicy:
    """Server-side replay authorization and cost ceiling policy."""

    allow_live: bool = False
    max_budget_usd: float | None = None
    max_trials_per_arm: int = 1
    cost_per_trial_upper_bound_usd: float | None = None
    responder: Any | None = None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(value: Any) -> bool:
    return _finite(value) and float(value) > 0.0


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "error_code": code, "message": message, **extra}


def _safe_validation_detail(exc: BaseException) -> str:
    """Return field locations and error types only, never raw input values."""
    if isinstance(exc, ValidationError):
        parts: list[str] = []
        for item in exc.errors(include_input=False, include_url=False):
            loc = ".".join(str(x) for x in item.get("loc", ())) or "root"
            parts.append(f"{loc}:{item.get('type', 'invalid')}")
        return "; ".join(parts[:8]) or "schema_validation_failed"
    return type(exc).__name__


class SharedBudgetLedger:
    """Process-wide async-locked reservation and conservative settlement ledger."""

    def __init__(self, max_budget_usd: float | None) -> None:
        self.max_budget_usd = max_budget_usd
        self._lock = asyncio.Lock()
        self.spent_usd = 0.0
        self.reserved_usd = 0.0

    async def reserve(self, amount_usd: float) -> bool:
        if not _finite(amount_usd) or amount_usd < 0 or not _positive(self.max_budget_usd):
            return False
        async with self._lock:
            if self.spent_usd + self.reserved_usd + float(amount_usd) > float(self.max_budget_usd):
                return False
            self.reserved_usd += float(amount_usd)
            return True

    async def release_unused(self, reserved_usd: float) -> None:
        if not _finite(reserved_usd) or reserved_usd < 0:
            return
        async with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - float(reserved_usd))

    async def settle(self, reserved_usd: float, actual_usd: float | None) -> None:
        amount = max(0.0, float(reserved_usd)) if _finite(reserved_usd) else 0.0
        async with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - amount)
            if _finite(actual_usd) and float(actual_usd) >= 0.0:
                self.spent_usd += float(actual_usd)
            else:
                self.spent_usd += amount


def _remaining(ledger: SharedBudgetLedger) -> float | None:
    if not _finite(ledger.max_budget_usd):
        return None
    return max(0.0, float(ledger.max_budget_usd) - ledger.spent_usd - ledger.reserved_usd)


def _budget_failure(
    active: SecretRedactor,
    ledger: SharedBudgetLedger,
    trace_id: str,
    trials: int,
    reason: str,
) -> dict[str, Any]:
    return redact_deep(
        {
            "status": "budget_exceeded",
            "reason": reason,
            "trace_id": trace_id,
            "trials": trials,
            "reserved_usd": 0.0,
            "spent_usd": ledger.spent_usd,
            "remaining_usd": _remaining(ledger),
        },
        active,
    )


def _cli_hint(resolved: Path, trace_id: str, from_step: int) -> str:
    return " ".join(
        [
            "agenteval replay",
            shlex.quote(str(resolved)),
            "--trace-id",
            shlex.quote(trace_id),
            "--from-step",
            shlex.quote(str(from_step)),
            "--mode",
            "counterfactual_replay",
        ]
    )


def _validate_intervention(intervention: Any) -> str | None:
    if not isinstance(intervention, dict):
        return "intervention must be an object"
    if any(not isinstance(k, str) or k not in _ALLOWED for k in intervention):
        return "intervention contains unsupported keys"
    for key in _STR_KEYS:
        if key in intervention and not isinstance(intervention[key], str):
            return f"intervention[{key!r}] must be a string"
    if "patch_memory" in intervention and not isinstance(intervention["patch_memory"], dict):
        return "intervention['patch_memory'] must be an object"
    return None


def _validate_bundle(doc: Mapping[str, Any]) -> EvalBundle:
    try:
        return EvalBundle.model_validate(dict(doc))
    except (ValidationError, ValueError, TypeError):
        subset = {key: doc[key] for key in _BUNDLE_KEYS if key in doc}
        if not any(key in subset for key in _TRAJ_KEYS):
            raise
        return EvalBundle.model_validate(subset)


def _target_ref(
    doc: Mapping[str, Any], indexed: _fmt.IndexedTrace, trace_id: str, from_step: int
) -> tuple[str | None, str | None]:
    if from_step == 0:
        meta = doc.get("execution_metadata")
        meta = meta if isinstance(meta, Mapping) else {}
        refs = meta.get("initial_checkpoint_refs")
        ref = refs.get(trace_id) if isinstance(refs, Mapping) else None
        if not isinstance(ref, str) or not ref:
            ref = meta.get("initial_checkpoint_ref")
        return (ref if isinstance(ref, str) and ref else f"ckpt://{trace_id}/0/initial"), None
    ordered = sorted(indexed.steps_by_index)
    if from_step - 1 >= len(ordered):
        return None, "from_step is out of range"
    ref = indexed.steps_by_index[ordered[from_step - 1]].get("checkpoint_ref")
    return (ref if isinstance(ref, str) and ref else None), None


def _build_engine(tau_task: Any) -> ReplayEngine:
    if tau_task is None:
        return ReplayEngine()
    env, _ = _exec.build_domain_env(
        tau_task.model_dump(mode="json"),
        fault_rate=0.0,
        seed=0,
        task_id=tau_task.task_id,
    )
    return ReplayEngine(
        tools=_exec.build_domain_tools(env, domain=tau_task.domain, task_id=tau_task.task_id),
        sandbox=env,
    )


def _call_responder(fn: Any, messages: Any, step_index: Any, extra: Mapping[str, Any]) -> Any:
    if not callable(fn):
        raise TypeError("policy.responder must be callable")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(messages=messages, step_index=step_index, **dict(extra))
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(messages=messages, step_index=step_index, **dict(extra))
    if "messages" in params or "step_index" in params:
        values = {"messages": messages, "step_index": step_index, **extra}
        return fn(**{k: v for k, v in values.items() if k in params})
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    positional = [p for p in params.values() if p.kind in kinds]
    if len(positional) >= 2:
        return fn(messages, step_index)
    return fn(messages) if positional else fn()


async def run_counterfactual_replay(
    bundle_path: str,
    trace_id: str,
    from_step: int,
    intervention: dict[str, Any],
    trials: int = 1,
    *,
    policy: ReplayPolicy,
    budget_ledger: SharedBudgetLedger | None = None,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    """Execute a server-policy-gated counterfactual replay with conservative accounting."""
    active = redactor or SecretRedactor()
    if not _fmt.is_strict_nonneg_int(from_step):
        return redact_deep(_error("invalid_from_step", "invalid from_step"), active)
    if type(trials) is not int or trials < 1:
        return redact_deep(_error("invalid_trials", "trials must be integer >= 1"), active)
    if not isinstance(trace_id, str) or not trace_id.strip():
        return redact_deep(_error("invalid_trace_id", "trace_id required"), active)
    if (problem := _validate_intervention(intervention)) is not None:
        return redact_deep(_error("invalid_intervention", problem), active)
    try:
        resolved, doc = resolve_and_read_json(bundle_path, root_dir=root_dir)
        traces, _warnings = _fmt.index_raw_trajectories(doc)
    except AnalysisError as exc:
        return redact_deep(_error(exc.code, exc.message), active)
    indexed = traces.get(trace_id)
    if indexed is None:
        return redact_deep(
            _error("trace_not_found", "trace_id not found", trace_id=trace_id), active
        )

    caps = indexed.capabilities if isinstance(indexed.capabilities, Mapping) else {}
    if caps.get("supports_replay") is not True:
        return redact_deep(
            {
                "status": "not_applicable",
                "reason": "replay_not_supported",
                "trace_id": trace_id,
                "capabilities": dict(caps),
            },
            active,
        )
    ref, ref_error = _target_ref(doc, indexed, trace_id, from_step)
    if ref_error is not None:
        return redact_deep(_error("invalid_from_step", ref_error), active)
    snapshots = doc.get("snapshots")
    snapshots = doc.get("state_snapshots") if snapshots is None else snapshots
    snapshots = {} if snapshots is None else snapshots
    if not isinstance(snapshots, Mapping):
        return redact_deep(_error("corrupt_bundle", "snapshots must be object"), active)
    if not ref or ref not in snapshots or snapshots[ref] is None:
        return redact_deep(
            {
                "status": "not_applicable",
                "reason": "missing_snapshot",
                "trace_id": trace_id,
                "from_step": from_step,
                "checkpoint_ref": ref,
            },
            active,
        )
    snapshot = snapshots[ref]
    snapshot = snapshot.model_dump(mode="json") if hasattr(snapshot, "model_dump") else snapshot
    try:
        model = StepCheckpoint.model_validate(snapshot)
    except Exception as exc:  # noqa: BLE001 - never echo raw input values
        detail = _safe_validation_detail(exc)
        return redact_deep(
            _error(
                "corrupt_snapshot", f"invalid checkpoint snapshot ({detail})", checkpoint_ref=ref
            ),
            active,
        )
    if model.checkpoint_ref != ref:
        return redact_deep(
            _error("corrupt_snapshot", "checkpoint_ref mismatch", checkpoint_ref=ref), active
        )
    try:
        bundle = _validate_bundle(doc)
    except (ValidationError, ValueError, TypeError) as exc:
        detail = _safe_validation_detail(exc)
        return redact_deep(_error("corrupt_bundle", f"invalid EvalBundle ({detail})"), active)
    try:
        store = _SnapshotCheckpointStore(bundle.snapshots or {})
    except Exception as exc:  # noqa: BLE001 - never echo raw input values
        detail = _safe_validation_detail(exc)
        return redact_deep(
            _error("corrupt_snapshot", f"invalid checkpoint store ({detail})"), active
        )

    if not policy.allow_live or policy.responder is None:
        hint = _cli_hint(resolved, trace_id, from_step)
        return redact_deep(
            {
                "status": "live_disabled",
                "trace_id": trace_id,
                "from_step": from_step,
                "checkpoint_ref": ref,
                "suggested_cli": hint,
                "cli_command": hint,
            },
            active,
        )
    ok_budget = (
        type(policy.max_trials_per_arm) is int
        and policy.max_trials_per_arm >= 1
        and trials <= policy.max_trials_per_arm
        and _positive(policy.max_budget_usd)
        and _positive(policy.cost_per_trial_upper_bound_usd)
    )
    ledger = (
        budget_ledger if budget_ledger is not None else SharedBudgetLedger(policy.max_budget_usd)
    )
    if not ok_budget:
        return _budget_failure(active, ledger, trace_id, trials, "invalid budget policy")
    reserve = 2.0 * trials * float(policy.cost_per_trial_upper_bound_usd)
    if not await ledger.reserve(reserve):
        return _budget_failure(active, ledger, trace_id, trials, "insufficient replay budget")

    dispatched = {"flag": False}
    accounted = {"flag": False}

    async def account() -> None:
        if accounted["flag"]:
            return
        accounted["flag"] = True
        if dispatched["flag"]:
            await ledger.settle(reserve, None)
        else:
            await ledger.release_unused(reserve)

    async def wrapped(messages: Any = None, step_index: Any = None, **kwargs: Any) -> Any:
        dispatched["flag"] = True
        outcome = _call_responder(policy.responder, messages, step_index, kwargs)
        return await outcome if inspect.isawaitable(outcome) else outcome

    try:
        patch = CounterfactualPatch(
            **{k: copy.deepcopy(v) if k == "patch_memory" else v for k, v in intervention.items()}
        )
        task_map = _exec.task_map_from_metadata(bundle.execution_metadata)
        bundle_traj = next(
            (item for item in bundle.trajectories if item.trace_id == trace_id), None
        )
        tau_task = task_map.get(bundle_traj.task_id) if bundle_traj is not None else None
        grader = _exec.benchmark_reward_grader(tau_task)
        engine = _build_engine(tau_task)
        with tempfile.TemporaryDirectory(prefix="agenteval-analysis-") as _tmp:
            runner = PairedCounterfactualRunner(engine, redactor=active)
            report = await runner.run(
                bundle,
                trace_id,
                from_step,
                store,
                patch,
                trials_per_arm=trials,
                control_responder=wrapped,
                treatment_responder=wrapped,
                grader=grader,
            )
    except asyncio.CancelledError:
        await account()
        raise
    except Exception as exc:  # noqa: BLE001 - never echo raw input values
        await account()
        detail = _safe_validation_detail(exc)
        return redact_deep(
            _error(
                "replay_failed",
                f"counterfactual replay failed ({detail})",
                trace_id=trace_id,
                reserved_usd=reserve,
                spent_usd=ledger.spent_usd,
                remaining_usd=_remaining(ledger),
            ),
            active,
        )

    await account()
    return redact_deep(
        {
            "status": "ok",
            "trace_id": trace_id,
            "from_step": from_step,
            "trials": trials,
            "checkpoint_ref": report.checkpoint_ref,
            "paired_gradable_count": report.paired_gradable_count,
            "outcome": report.outcome,
            "attribution_verification_status": report.attribution_verification_status,
            "dispatched": dispatched["flag"],
            "reserved_usd": reserve,
            "spent_usd": ledger.spent_usd,
            "remaining_usd": _remaining(ledger),
            "warnings": [],
        },
        active,
    )


__all__ = ["ReplayPolicy", "SharedBudgetLedger", "run_counterfactual_replay"]
