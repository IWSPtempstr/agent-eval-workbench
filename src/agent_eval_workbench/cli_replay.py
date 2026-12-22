"""Replay CLI command wiring for exact, stateful, and counterfactual replay modes."""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections.abc import Mapping, Sequence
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
from agent_eval_workbench.cli_run_exec import (
    benchmark_reward_grader,
    build_domain_env,
    build_domain_tools,
    load_target_object,
    task_map_from_metadata,
)
from agent_eval_workbench.gateway.client import CassetteMismatchError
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


def _message_text(messages: Any) -> str:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return ""
    parts: list[str] = []
    for message in messages:
        if isinstance(message, Mapping):
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            name = message.get("name")
            if isinstance(name, str):
                parts.append(name)
        else:
            parts.append(str(message))
    return "\n".join(parts)


def _messages_sequence(messages: Any) -> list[Mapping[str, Any]]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return []
    return [item for item in messages if isinstance(item, Mapping)]


def _has_injected_hint(messages: Any) -> bool:
    for message in _messages_sequence(messages):
        if message.get("name") == "counterfactual_hint":
            return True
    return False


def _responder_from_trajectory(
    trajectory: Any,
    *,
    from_step: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> Any:
    """Match recorded responses by step and validate prompt/messages inputs.

    Never fabricates a fallback completion: an unmatched step or altered input
    raises an explicit CassetteMismatchError, which paired replay records as an
    ungradable/error trial.
    """

    recorded: dict[int, dict[str, Any]] = {}
    prior_content: dict[int, list[str]] = {}
    accumulated: list[str] = []
    for step in trajectory.steps:
        prior_content[step.step_index] = list(accumulated)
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
            if isinstance(step.content, str) and step.content:
                accumulated.append(step.content)
    expected_system_prompt = None
    if isinstance(metadata, Mapping):
        value = metadata.get("system_prompt")
        if isinstance(value, str):
            expected_system_prompt = value

    def responder(messages: Any = None, step_index: int | None = None, **kwargs: Any) -> Any:
        if step_index is None:
            raise CassetteMismatchError(
                "cassette_mismatch: responder input missing step_index; "
                "no recorded response matches"
            )
        try:
            key = int(step_index)
        except (TypeError, ValueError) as exc:
            raise CassetteMismatchError("cassette_mismatch: invalid step_index") from exc
        if key not in recorded:
            raise CassetteMismatchError(
                f"cassette_mismatch: no recorded response matches step_index={key}"
            )
        if not _messages_sequence(messages):
            raise CassetteMismatchError(
                "cassette_mismatch: no messages supplied to match recorded response"
            )
        if _has_injected_hint(messages):
            raise CassetteMismatchError(
                "cassette_mismatch: injected hint changes context; no recorded response matches"
            )
        if expected_system_prompt is not None:
            system_messages = [
                item
                for item in _messages_sequence(messages)
                if str(item.get("role", "")).lower() == "system"
            ]
            if system_messages and system_messages[0].get("content") != expected_system_prompt:
                raise CassetteMismatchError(
                    "cassette_mismatch: system prompt differs from recorded context"
                )
        text = _message_text(messages)
        for required in prior_content.get(key, []):
            if required and required not in text:
                raise CassetteMismatchError(
                    "cassette_mismatch: message history differs from recorded context"
                )
        return copy.deepcopy(recorded[key])

    return responder


def _intervention_mismatch_responder(reason: str) -> Any:
    def responder(messages: Any = None, step_index: int | None = None, **kwargs: Any) -> Any:
        message = (
            "cassette_mismatch: no recorded response matches "
            f"intervention-modified input ({reason})"
        )
        raise CassetteMismatchError(message)

    return responder


def _invoke_custom_responder(
    fn: Any,
    messages: Any,
    step_index: int | None,
    extra: Mapping[str, Any],
) -> Any:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(messages=messages, step_index=step_index, **dict(extra))
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return fn(messages=messages, step_index=step_index, **dict(extra))
    kwargs: dict[str, Any] = {}
    if "messages" in params:
        kwargs["messages"] = messages
    if "step_index" in params:
        kwargs["step_index"] = step_index
    for name in params:
        if name not in kwargs and name in extra:
            kwargs[name] = extra[name]
    if kwargs:
        return fn(**kwargs)
    positional = [
        param
        for param in params.values()
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if positional:
        return fn(messages)
    return fn()


def _wrap_custom_responder(fn: Any) -> Any:
    async def responder(messages: Any = None, step_index: int | None = None, **kwargs: Any) -> Any:
        outcome = _invoke_custom_responder(fn, messages, step_index, kwargs)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if outcome is None:
            raise CassetteMismatchError(
                "cassette_mismatch: custom responder returned no matching response"
            )
        return outcome

    return responder


def _response_map_rule_matches(
    condition: Mapping[str, Any],
    *,
    text: str,
    system_text: str,
    hint_text: str,
    memory_text: str,
    arm: str,
) -> bool:
    def _strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [str(item) for item in value if item is not None]
        return [str(value)]

    for key, value in condition.items():
        if key == "arm":
            if str(value) != arm:
                return False
        elif key in ("has_intervention", "intervention"):
            if bool(value) is not (arm != "control"):
                return False
        elif key == "contains":
            if any(item not in text for item in _strings(value)):
                return False
        elif key in ("messages_contains", "message_contains"):
            if any(item not in text for item in _strings(value)):
                return False
        elif key in ("system_prompt_contains", "prompt_contains"):
            if any(item not in system_text for item in _strings(value)):
                return False
        elif key in ("hint_contains", "hint"):
            if any(str(item) not in hint_text for item in _strings(value)):
                return False
        elif key in ("memory_contains", "memory"):
            if any(str(item) not in memory_text for item in _strings(value)):
                return False
        elif key in ("not_contains", "forbidden_contains"):
            if any(item in text for item in _strings(value)):
                return False
        else:
            return False
    return True


def _response_map_responder(data: Any, *, arm: str) -> Any:
    rules: list[Mapping[str, Any]] = []
    default_response: Any = None
    if isinstance(data, Mapping):
        raw_rules = data.get("rules")
        if raw_rules is None:
            raw_rules = data.get("responses")
        if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes, Mapping)):
            for item in raw_rules:
                if isinstance(item, Mapping):
                    rules.append(item)
        if "default" in data:
            default_response = data.get("default")
        elif "fallback" in data:
            default_response = data.get("fallback")
        elif any(key in data for key in ("control", "treatment")) and not rules:
            if arm in data:
                default_response = data[arm]
            elif "default" in data:
                default_response = data["default"]
        elif not rules and any(key in data for key in ("content", "tool_calls", "response")):
            default_response = data.get("response", data)

    def responder(messages: Any = None, step_index: int | None = None, **kwargs: Any) -> Any:
        text = _message_text(messages)
        system_parts = [
            str(item.get("content") or "")
            for item in _messages_sequence(messages)
            if str(item.get("role", "")).lower() == "system"
        ]
        hint_parts = [
            str(item.get("content") or "")
            for item in _messages_sequence(messages)
            if item.get("name") == "counterfactual_hint"
            or "hint" in str(item.get("name") or "").lower()
        ]
        memory_parts = [
            str(item.get("content") or "")
            for item in _messages_sequence(messages)
            if "memory" in str(item.get("content") or "").lower()
        ]
        context = {
            "text": text,
            "system_text": "\n".join(system_parts),
            "hint_text": "\n".join(hint_parts) or text,
            "memory_text": "\n".join(memory_parts) or text,
            "arm": arm,
        }
        for rule in rules:
            condition = rule.get("when", rule.get("if", {}))
            if isinstance(condition, Mapping) and _response_map_rule_matches(
                condition,
                text=context["text"],
                system_text=context["system_text"],
                hint_text=context["hint_text"],
                memory_text=context["memory_text"],
                arm=arm,
            ):
                if "response" in rule:
                    return copy.deepcopy(rule["response"])
                return copy.deepcopy(
                    {key: value for key, value in rule.items() if key not in ("when", "if")}
                )
        if default_response is not None:
            return copy.deepcopy(default_response)
        raise CassetteMismatchError(
            "cassette_mismatch: no response-map rule matched the replay input"
        )

    return responder


def _load_response_map(value: Any) -> Any:
    if isinstance(value, (Mapping, list)):
        return value
    text = str(value)
    candidate = Path(text)
    if candidate.is_file():
        data = load_json_or_jsonl(candidate)
        return data
    return parse_json_stdin_style(text)


def _build_replay_engine(task: Any) -> ReplayEngine:
    if task is None:
        return ReplayEngine()
    env, _ = build_domain_env(
        task.model_dump(mode="json"),
        fault_rate=0.0,
        seed=0,
        task_id=task.task_id,
        trial_index=0,
    )
    tools = build_domain_tools(env, domain=task.domain, task_id=task.task_id)
    return ReplayEngine(tools=tools, sandbox=env)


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
    responder: Any = None,
    response_map: Any = None,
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
        task_map = task_map_from_metadata(bundle.execution_metadata)
        tau_task = task_map.get(trajectory.task_id)
        custom_fn: Any = None
        if responder is not None and response_map is not None:
            raise CLIConfigError("pass either responder or response_map, not both")
        if responder is not None:
            target = responder
            if isinstance(target, str):
                target = load_target_object(target)
            if not callable(target):
                raise CLIConfigError("responder must be callable")
            custom_fn = target
        if custom_fn is not None:
            control_responder = _wrap_custom_responder(custom_fn)
            treatment_responder = _wrap_custom_responder(custom_fn)
        elif response_map is not None:
            map_doc = _load_response_map(response_map)
            control_responder = _response_map_responder(map_doc, arm="control")
            treatment_responder = _response_map_responder(map_doc, arm="treatment")
        else:
            source_responder = _responder_from_trajectory(
                trajectory,
                from_step=from_step,
                metadata=bundle.execution_metadata,
            )
            control_responder = source_responder
            interventions = [
                name
                for name, value in (
                    ("override_system_prompt", patch.override_system_prompt),
                    ("inject_hint", patch.inject_hint),
                    ("patch_memory", patch.patch_memory),
                    ("override_context_policy", patch.override_context_policy),
                )
                if value is not None
            ]
            treatment_responder = (
                _intervention_mismatch_responder(",".join(interventions))
                if interventions
                else source_responder
            )
        grader = benchmark_reward_grader(tau_task)
        replay_engine = _build_replay_engine(tau_task) if tau_task is not None else engine
        runner = PairedCounterfactualRunner(replay_engine, redactor=redactor)
        try:
            report = asyncio.run(
                runner.run(
                    bundle,
                    resolved_trace,
                    from_step,
                    store,
                    patch,
                    trials_per_arm=trials,
                    control_responder=control_responder,
                    treatment_responder=treatment_responder,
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
