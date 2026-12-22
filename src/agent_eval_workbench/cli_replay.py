"""Replay CLI command wiring for exact, stateful, and counterfactual replay modes."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agent_eval_workbench.cli_bundle_model import resolve_bundle_file
from agent_eval_workbench.cli_common import (
    CassetteMismatchCliError,
    CLIConfigError,
    load_json_or_jsonl,
    parse_json_stdin_style,
    redact_payload,
    write_json_file,
)
from agent_eval_workbench.harness.checkpoint import (
    CheckpointError,
    CheckpointNotFoundError,
    StepCheckpoint,
)
from agent_eval_workbench.replay import (
    CounterfactualPatch,
    PairedCounterfactualRunner,
    ReplayEngine,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor


class _SnapshotCheckpointStore:
    """In-memory checkpoint store backed by EvalBundle snapshots for replay."""

    def __init__(self, snapshots: Mapping[str, Any]) -> None:
        self._checkpoints: dict[str, dict[str, Any]] = {}
        for ref, raw in snapshots.items():
            value = self._coerce(ref, raw)
            self._checkpoints[str(ref)] = value

    @staticmethod
    def _coerce(ref: str, raw: Any) -> dict[str, Any]:
        try:
            if isinstance(raw, StepCheckpoint):
                return raw.model_dump(mode="json")
            if not isinstance(raw, Mapping):
                raise ValueError("snapshot is not a mapping")
            model = StepCheckpoint.model_validate(dict(raw))
        except Exception as exc:  # noqa: BLE001 - corrupt snapshot becomes config error
            raise CLIConfigError(f"invalid checkpoint snapshot {ref!r}: {exc}") from exc
        if model.checkpoint_ref != ref:
            raise CLIConfigError(
                f"checkpoint_ref mismatch for snapshot {ref!r}: {model.checkpoint_ref!r}"
            )
        return model.model_dump(mode="json")

    def get(self, ref: str) -> StepCheckpoint:
        if ref not in self._checkpoints:
            raise CheckpointNotFoundError(ref)
        raw = copy.deepcopy(self._checkpoints[ref])
        try:
            return StepCheckpoint.model_validate(raw)
        except Exception as exc:  # noqa: BLE001
            raise CLIConfigError(f"tampered checkpoint {ref!r}: {exc}") from exc

    def put(self, checkpoint: StepCheckpoint, *, overwrite: bool = True) -> str:
        if not isinstance(checkpoint, StepCheckpoint):
            raise TypeError("checkpoint must be a StepCheckpoint")
        payload = checkpoint.model_dump(mode="json")
        ref = checkpoint.checkpoint_ref
        existing = self._checkpoints.get(ref)
        if (
            not overwrite
            and existing is not None
            and canonical_json(existing) != canonical_json(payload)
        ):
            raise CheckpointError(f"refusing to overwrite checkpoint {ref!r}")
        self._checkpoints[ref] = payload
        return ref

    has = __contains__ = lambda self, ref: ref in self._checkpoints  # type: ignore[assignment]
    exists = contains = has


def _load_bundle(path: str | Path) -> tuple[Path, EvalBundle]:
    resolved = resolve_bundle_file(path)
    document = load_json_or_jsonl(resolved)
    if not isinstance(document, Mapping):
        raise CLIConfigError(f"bundle document must be a JSON object: {resolved}")
    try:
        bundle = EvalBundle.model_validate(dict(document))
    except (ValidationError, ValueError, TypeError):
        keys = (
            "trajectories",
            "traces",
            "trajectory_irs",
            "snapshots",
            "state_snapshots",
            "cassette",
            "artifacts",
            "execution_metadata",
        )
        subset = {key: document[key] for key in keys if key in document}
        if not any(key in subset for key in ("trajectories", "traces", "trajectory_irs")):
            raise CLIConfigError(f"bundle document has no trajectories: {resolved}") from None
        try:
            bundle = EvalBundle.model_validate(subset)
        except (ValidationError, ValueError, TypeError) as exc:
            raise CLIConfigError(f"invalid EvalBundle in {resolved}: {exc}") from None
    return resolved, bundle


def _resolve_trace(bundle: EvalBundle, trace_id: str | None) -> str:
    if trace_id:
        if not any(traj.trace_id == trace_id for traj in bundle.trajectories):
            raise CLIConfigError(f"trace_id not found in bundle: {trace_id}")
        return trace_id
    if len(bundle.trajectories) == 1:
        return bundle.trajectories[0].trace_id
    if not bundle.trajectories:
        raise CLIConfigError("bundle contains no trajectories")
    raise CLIConfigError("bundle contains multiple traces; pass --trace-id")


def _validate_step(bundle: EvalBundle, trace_id: str, from_step: int) -> None:
    trajectory = next(traj for traj in bundle.trajectories if traj.trace_id == trace_id)
    if from_step < 0 or from_step > len(trajectory.steps):
        raise CLIConfigError(
            f"invalid --from-step {from_step}: trajectory has {len(trajectory.steps)} step(s)"
        )
    snapshots = bundle.snapshots or {}
    if from_step == 0:
        meta = bundle.execution_metadata or {}
        table = meta.get("initial_checkpoint_refs")
        ref = table.get(trace_id) if isinstance(table, Mapping) else None
        if not isinstance(ref, str) or not ref:
            meta_ref = meta.get("initial_checkpoint_ref")
            if (
                isinstance(meta_ref, str)
                and meta_ref
                and (meta_ref in snapshots or len(bundle.trajectories) == 1)
            ):
                ref = meta_ref
            else:
                ref = f"ckpt://{trace_id}/0/initial"
    else:
        ref = trajectory.steps[from_step - 1].checkpoint_ref
    if not ref:
        raise CLIConfigError("missing checkpoint_ref for requested replay start")
    if ref not in snapshots:
        raise CLIConfigError(f"missing checkpoint snapshot for {ref!r}")


def _responder_from_trajectory(trajectory: Any) -> Any:
    recorded: dict[int, dict[str, Any]] = {}
    for step in trajectory.steps:
        if step.actor_type == "agent" or step.role == "assistant":
            recorded[step.step_index] = {
                "content": step.content,
                "tool_calls": [
                    {
                        "call_id": call.call_id,
                        "tool_name": call.tool_name,
                        "arguments": dict(call.arguments),
                    }
                    for call in step.tool_calls
                ],
            }

    def responder(messages: Any = None, step_index: int | None = None, **kwargs: Any) -> Any:
        if step_index is not None and step_index in recorded:
            return copy.deepcopy(recorded[step_index])
        if step_index is not None and str(step_index) in recorded:
            return copy.deepcopy(recorded[str(step_index)])
        return {"content": "replay complete", "tool_calls": []}

    return responder


def _resolve_prompt_or_file(value: str) -> str:
    candidate = Path(value)
    try:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    except OSError:
        pass
    return value


def _resolve_context_policy(value: str) -> dict[str, Any]:
    candidate = Path(value)
    if candidate.is_file():
        try:
            loaded = parse_json_stdin_style(candidate.read_text(encoding="utf-8"))
        except OSError as exc:
            raise CLIConfigError(f"unable to read context policy {candidate}: {exc}") from exc
        if isinstance(loaded, Mapping) and isinstance(loaded.get("context"), Mapping):
            return dict(loaded["context"])
        if isinstance(loaded, Mapping):
            return dict(loaded)
        raise CLIConfigError("override context policy file must contain a JSON object")
    search_dirs = [
        Path("configs/harnesses"),
        Path(__file__).resolve().parents[2] / "configs" / "harnesses",
    ]
    for directory in search_dirs:
        for name in (value, f"{value}.yaml", f"{value}.yml"):
            path = directory / name
            if path.is_file():
                try:
                    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
                except (OSError, yaml.YAMLError) as exc:
                    raise CLIConfigError(f"invalid harness YAML {path}: {exc}") from exc
                if isinstance(loaded, Mapping) and isinstance(loaded.get("context"), Mapping):
                    return dict(loaded["context"])
                if isinstance(loaded, Mapping):
                    return dict(loaded)
    if value in {"raw_append", "sliding_window", "entity_anchored_compaction"}:
        return {"strategy": value}
    raise CLIConfigError(f"unknown --override-context-policy value: {value!r}")


def _parse_patch_memory(value: str | None) -> Any:
    if value is None:
        return None
    raw = load_json_or_jsonl(value) if Path(value).is_file() else parse_json_stdin_style(value)
    if not isinstance(raw, Mapping):
        raise CLIConfigError("--patch-memory must be a JSON object")
    return dict(raw)


def _build_patch(
    *,
    override_system_prompt: str | None,
    inject_hint: str | None,
    patch_memory: str | None,
    override_context_policy: str | None,
) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    if override_system_prompt is not None:
        patch["override_system_prompt"] = _resolve_prompt_or_file(override_system_prompt)
    if inject_hint is not None:
        patch["inject_hint"] = inject_hint
    memory = _parse_patch_memory(patch_memory)
    if memory is not None:
        patch["patch_memory"] = memory
    if override_context_policy is not None:
        patch["override_context_policy"] = _resolve_context_policy(override_context_policy)
    return patch


def execute_replay(
    bundle_path: str | Path,
    *,
    trace_id: str | None = None,
    from_step: int,
    mode: str = "exact_replay",
    override_system_prompt: str | None = None,
    inject_hint: str | None = None,
    patch_memory: str | None = None,
    override_context_policy: str | None = None,
    trials: int = 1,
    out: str | Path | None = None,
) -> Path:
    """Run a replay mode and persist a redacted replay artifact beside the source bundle."""

    if mode not in {"exact_replay", "stateful_resume", "counterfactual_replay"}:
        raise CLIConfigError(f"unsupported replay mode: {mode}")
    if trials < 1:
        raise CLIConfigError("--trials must be >= 1")
    source_path, bundle = _load_bundle(bundle_path)
    resolved_trace = _resolve_trace(bundle, trace_id)
    _validate_step(bundle, resolved_trace, from_step)
    trajectory = next(traj for traj in bundle.trajectories if traj.trace_id == resolved_trace)
    store = _SnapshotCheckpointStore(bundle.snapshots or {})
    engine = ReplayEngine()
    output_path = (
        Path(out) if out is not None else source_path.with_name(f"{source_path.stem}.replay.json")
    )
    redactor = SecretRedactor()
    if mode == "exact_replay":
        try:
            run = asyncio.run(engine.exact_replay(bundle, resolved_trace, from_step, store))
        except (CheckpointError, ValidationError, ValueError, TypeError, KeyError) as exc:
            raise CLIConfigError(f"exact replay failed: {exc}") from exc
        if run.status == "mismatch":
            raise CassetteMismatchCliError("exact replay diverged from recorded trajectory")
        if run.success is False:
            raise CLIConfigError(f"exact replay failed: {run.error}")
        payload: dict[str, Any] = run.model_dump(mode="json")
        payload["source_bundle_id"] = bundle.bundle_id
        payload["replay_bundle"] = None
    elif mode == "stateful_resume":
        responder = _responder_from_trajectory(trajectory)
        try:
            run = asyncio.run(
                engine.stateful_resume(bundle, resolved_trace, from_step, store, responder)
            )
        except (CheckpointError, ValidationError, ValueError, TypeError, KeyError) as exc:
            raise CLIConfigError(f"stateful resume failed: {exc}") from exc
        if run.success is False:
            raise CLIConfigError(f"stateful resume failed: {run.error}")
        payload = run.model_dump(mode="json")
        payload["source_bundle_id"] = bundle.bundle_id
        if engine.last_bundle is not None:
            payload["replay_bundle"] = engine.last_bundle.model_dump(mode="json")
    else:
        patch_data = _build_patch(
            override_system_prompt=override_system_prompt,
            inject_hint=inject_hint,
            patch_memory=patch_memory,
            override_context_policy=override_context_policy,
        )
        patch = CounterfactualPatch.model_validate(patch_data)
        responder = _responder_from_trajectory(trajectory)

        def grader(replay_trajectory: Any = None) -> bool | None:
            if replay_trajectory is None:
                return None
            return replay_trajectory.status == "completed"

        runner = PairedCounterfactualRunner(engine, redactor=redactor)
        try:
            report = asyncio.run(
                runner.run(
                    bundle,
                    resolved_trace,
                    from_step,
                    store,
                    patch,
                    trials_per_arm=trials,
                    control_responder=responder,
                    treatment_responder=responder,
                    grader=grader,
                )
            )
        except (CheckpointError, ValidationError, ValueError, TypeError, KeyError) as exc:
            raise CLIConfigError(f"counterfactual replay failed: {exc}") from exc
        payload = report.model_dump(mode="json")
        payload["source_bundle_id"] = bundle.bundle_id
    cleaned = redact_payload(payload, redactor, context="replay output")
    write_json_file(output_path, cleaned, redactor=redactor)
    return output_path
