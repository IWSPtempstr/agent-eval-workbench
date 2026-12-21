"""Who&When dataset loading with physical separation between safe traces and ground truth."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator, Field, field_validator, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.trajectory import TrajectoryIR

_GROUND_TRUTH_KEYS = frozenset(
    "mistake_agent mistake_step mistake_reason ground_truth is_correct is_corrected".split()
)
_STATUSES = frozenset(
    "completed max_steps_exceeded wall_time_exceeded cost_budget_exceeded loop_stall_halted "
    "guardrail_halted infra_error simulator_fault".split()
)
_ACTOR_TYPES = frozenset("system user_simulator human_user agent tool_env".split())
_ERROR_CATEGORIES = frozenset(
    "infra_error tool_schema_error tool_execution_error injected_env_fault guardrail_violation "
    "simulator_or_env_fault".split()
)
_ACTOR_KEYS = ("actor_id", "agent_id", "agent", "agent_name", "name", "sender", "author", "from")
_VALID_COMMIT = {None, "not_mutating", "committed", "commit_unknown", "not_committed"}
_VALID_FAULT = {None, "timeout", "http_503", "corrupted_payload", "rate_limit_429"}


class WhoAndWhenSubset(StrEnum):
    """The two official ICML Who&When subsets."""

    ALGORITHM_GENERATED = "algorithm_generated"
    HAND_CRAFTED = "hand_crafted"

    label = property(lambda self: SUBSET_LABELS[self])


SUBSET_LABELS = dict(zip(WhoAndWhenSubset, ("Algorithm-Generated", "Hand-Crafted"), strict=True))
SUBSET_ORDER: tuple[WhoAndWhenSubset, ...] = tuple(WhoAndWhenSubset)


def normalize_subset(value: WhoAndWhenSubset | str) -> WhoAndWhenSubset:
    if isinstance(value, WhoAndWhenSubset):
        return value
    compact = "".join(str(value).strip().casefold().replace("-", " ").replace("_", " ").split())
    if compact in {"algorithmgenerated", "ag"}:
        return WhoAndWhenSubset.ALGORITHM_GENERATED
    if compact in {"handcrafted", "hc"}:
        return WhoAndWhenSubset.HAND_CRAFTED
    raise ValueError(f"unknown Who&When subset: {value!r}")


def assert_no_ground_truth_leak(payload: Any) -> None:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    decoder = json.JSONDecoder()

    def walk(node: Any, depth: int = 0) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                if str(key) in _GROUND_TRUTH_KEYS:
                    raise ValueError(f"ground truth label leak: {key}")
                walk(value, depth)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item, depth)
        elif isinstance(node, str):
            text = node.strip()
            if not text:
                return
            try:
                decoded = json.loads(text)
            except ValueError:
                decoded = None
            if decoded is not None:
                if depth >= 12:
                    raise ValueError("ground truth firewall: embedded JSON nesting too deep")
                if isinstance(decoded, (Mapping, list, tuple, str)):
                    walk(decoded, depth + 1)
                return
            for index, char in enumerate(text):
                if char in "{[":
                    try:
                        decoded = decoder.raw_decode(text[index:])[0]
                    except (ValueError, TypeError):
                        continue
                    if depth >= 12:
                        raise ValueError("ground truth firewall: embedded JSON nesting too deep")
                    walk(decoded, depth + 1)

    walk(payload, 0)


def _maybe_text(value: Any) -> Any:
    return value.strip() or None if isinstance(value, str) else value


def _maybe_step(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    if isinstance(value, str) and value.strip().casefold() in {"", "none", "null", "n/a", "na"}:
        return None
    return value


_BOOL_VALUES = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}
_BOOL_VALUES.update({"": None, "none": None, "null": None})


def _maybe_bool(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return _BOOL_VALUES.get(value.strip().casefold(), value)


class WhoAndWhenGroundTruth(StrictImmutableModel):
    """Official ground-truth labels physically isolated from attributor inputs."""

    question_id: str = Field(min_length=1)
    mistake_agent: Annotated[str | None, BeforeValidator(_maybe_text)] = None
    mistake_step: Annotated[int | None, BeforeValidator(_maybe_step)] = None
    mistake_reason: Annotated[str | None, BeforeValidator(_maybe_text)] = None
    ground_truth: Annotated[str | None, BeforeValidator(_maybe_text)] = None
    is_correct: Annotated[bool | None, BeforeValidator(_maybe_bool)] = None
    is_corrected: Annotated[bool | None, BeforeValidator(_maybe_bool)] = None


class WhoAndWhenSample(StrictImmutableModel):
    """Safe task sample: contains only inputs eligible to enter the attributor."""

    question_id: str = Field(min_length=1)
    question: str
    subset: Annotated[WhoAndWhenSubset, BeforeValidator(normalize_subset)]
    trajectory: TrajectoryIR

    @model_validator(mode="after")
    def _assert_trajectory_firewall(self) -> WhoAndWhenSample:
        assert_no_ground_truth_leak(self.trajectory)
        return self


class WhoAndWhenDataset(StrictImmutableModel):
    """Separated container holding safe samples and isolated ground truths."""

    samples: tuple[WhoAndWhenSample, ...]
    ground_truths: tuple[WhoAndWhenGroundTruth, ...]

    @field_validator("samples", "ground_truths", mode="before")
    @classmethod
    def _coerce_items(cls, value: Any, info: Any) -> Any:
        model = WhoAndWhenSample if info.field_name == "samples" else WhoAndWhenGroundTruth
        out = []
        for item in value:
            out.append(model.model_validate(dict(item)) if isinstance(item, Mapping) else item)
        return tuple(out)

    @model_validator(mode="after")
    def _validate_alignment(self) -> WhoAndWhenDataset:
        sample_ids = [x.question_id for x in self.samples]
        truth_ids = [x.question_id for x in self.ground_truths]
        if len(sample_ids) != len(set(sample_ids)) or len(truth_ids) != len(set(truth_ids)):
            raise ValueError("duplicate question_id")
        if set(sample_ids) != set(truth_ids):
            raise ValueError("ground_truths question_id set must align with samples")
        return self

    def ground_truth_for(self, question_id: str) -> WhoAndWhenGroundTruth:
        if question_id not in self.ground_truth_by_id:
            raise KeyError(f"unknown question_id: {question_id}")
        return self.ground_truth_by_id[question_id]

    ground_truth_by_id = property(lambda self: {x.question_id: x for x in self.ground_truths})

    def subset_samples(self, subset: WhoAndWhenSubset | str) -> tuple[WhoAndWhenSample, ...]:
        target = normalize_subset(subset)
        return tuple(x for x in self.samples if x.subset is target)

    def select(self, subset: WhoAndWhenSubset | str) -> WhoAndWhenDataset:
        samples = self.subset_samples(subset)
        truths = tuple(self.ground_truth_by_id[x.question_id] for x in samples)
        return WhoAndWhenDataset(samples=samples, ground_truths=truths)

    algorithm_generated = property(
        lambda self: self.subset_samples(WhoAndWhenSubset.ALGORITHM_GENERATED)
    )
    hand_crafted = property(lambda self: self.subset_samples(WhoAndWhenSubset.HAND_CRAFTED))
    trajectories = property(lambda self: tuple(x.trajectory for x in self.samples))

    def __iter__(self):
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)


def _strip_truth(value):
    if isinstance(value, Mapping):
        return {k: _strip_truth(v) for k, v in value.items() if str(k) not in _GROUND_TRUTH_KEYS}
    return type(value)(_strip_truth(x) for x in value) if type(value) in (list, tuple) else value


def _text(value):
    if isinstance(value, list):
        parts = [
            x if isinstance(x, str) else (x.get("text") or x.get("content") or "")
            for x in value
            if isinstance(x, (str, Mapping))
        ]
        return "\n".join(parts) or None
    return value if value is None or isinstance(value, str) else str(value)


def _tool_call(raw, pos, step, used):
    if not isinstance(raw, Mapping):
        return None
    fn = raw.get("function") if isinstance(raw.get("function"), Mapping) else None
    name = (fn or raw).get("name") or raw.get("tool_name")
    args = (fn or raw).get("arguments", raw.get("args", raw.get("input")))
    if not isinstance(name, str) or not name.strip():
        return None
    base = str(raw.get("call_id") or raw.get("id") or f"c{step}_{pos}")
    cid, suffix = base, 1
    while cid in used:
        cid, suffix = f"{base}:{suffix}", suffix + 1
    used.add(cid)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"raw_arguments": args}
    args = dict(args) if isinstance(args, Mapping) else ({} if args is None else {"value": args})
    mut = raw.get("is_mutating")
    call = {"call_id": cid, "tool_name": name.strip(), "arguments": args}
    call["event_order"] = raw.get("event_order")
    call["is_mutating"] = mut if isinstance(mut, bool) else None
    return call


def _output_record(raw, cid, names, default):
    raw = raw if isinstance(raw, Mapping) else {"output": raw}
    call_id = str(raw.get("call_id") or raw.get("id") or raw.get("tool_call_id") or cid)
    tool = str(raw.get("tool_name") or raw.get("name") or names.get(call_id) or default)
    status = str(raw.get("status") or "ok")
    if status not in {"ok", "tool_error", "injected_fault"}:
        status = "tool_error" if status != "ok" else "ok"
    commit = raw.get("commit_status") if raw.get("commit_status") in _VALID_COMMIT else None
    fault = raw.get("injected_fault_type")
    fault = fault if fault in _VALID_FAULT else None
    output = raw["output"] if "output" in raw else raw.get("content", raw.get("result"))
    rec = {"call_id": call_id, "event_order": raw.get("event_order"), "tool_name": tool}
    rec.update(status=status, commit_status=commit, output=output, injected_fault_type=fault)
    return rec


def _error_info(raw):
    if not isinstance(raw, Mapping):
        return None
    category = raw.get("category") if raw.get("category") in _ERROR_CATEGORIES else None
    info = {"category": category, "code": raw.get("code"), "message": raw.get("message")}
    info["retryable"] = raw["retryable"] if isinstance(raw.get("retryable"), bool) else None
    return info if any(v is not None for v in info.values()) else None


def _history_step(entry, pos, trace, used, names):
    span = hashlib.sha256(f"{trace}:{pos}".encode()).hexdigest()[:16]
    role, actor_type, actor_id, content = "assistant", "agent", "Assistant", _text(entry)
    source, calls, outputs, error, reasoning = pos, [], [], None, None
    if isinstance(entry, Mapping):
        raw_role_orig = str(entry.get("role") or entry.get("type") or "assistant").strip()
        raw_role = raw_role_orig.casefold()
        if raw_role in {"tool", "tool_result", "observation", "function"}:
            role, actor_type, default_actor = "tool", "tool_env", "ToolEnv"
        elif raw_role in {"user", "human", "user_simulator"}:
            role = "user"
            sim = raw_role == "user_simulator"
            actor_type, default_actor = (
                ("user_simulator", "UserSimulator") if sim else ("human_user", "User")
            )
        elif raw_role == "system":
            role, actor_type, default_actor = "system", "system", "System"
        else:
            role, actor_type = "assistant", "agent"
            if raw_role in {"assistant", "agent", "model", ""}:
                default_actor = "Assistant"
            else:
                default_actor = raw_role_orig.split("(", 1)[0].strip() or "Assistant"
        if entry.get("actor_type") in _ACTOR_TYPES:
            actor_type = entry["actor_type"]
        actor_id = default_actor
        for key in _ACTOR_KEYS:
            if isinstance(entry.get(key), str) and entry[key].strip():
                actor_id = entry[key].strip()
                break
        source = entry.get(
            "source_step_index",
            next((entry[k] for k in ("step_index", "step", "index", "turn") if k in entry), pos),
        )
        content = _text(entry.get("content", entry.get("message", entry.get("text"))))
        for pos_call, raw_call in enumerate(entry.get("tool_calls") or entry.get("calls") or []):
            call = _tool_call(raw_call, pos_call, pos, used)
            if call:
                calls.append(call)
                names[call["call_id"]] = call["tool_name"]
        if role == "tool":
            cid = str(entry.get("tool_call_id") or entry.get("call_id") or f"out_{pos}")
            tool = entry.get("tool_name") or entry.get("name") or names.get(cid)
            if isinstance(tool, str) and tool.strip():
                names.setdefault(cid, tool.strip())
            if "output" in entry or content is not None:
                raw_out = {**entry, "output": entry.get("output", content)}
                outputs.append(_output_record(raw_out, cid, names, "tool"))
        for out_pos, raw_out in enumerate(entry.get("tool_outputs") or []):
            raw_cid = raw_out.get("call_id") if isinstance(raw_out, Mapping) else None
            cid = str(raw_cid) if raw_cid else f"out_{pos}_{out_pos}"
            default = calls[-1]["tool_name"] if calls else "tool"
            outputs.append(_output_record(raw_out, cid, names, default))
        error = _error_info(entry.get("error"))
        reasoning = _text(entry["reasoning_summary"]) if entry.get("reasoning_summary") else None
    step = {"step_index": pos, "source_step_index": source, "span_id": span}
    step.update(actor_type=actor_type, actor_id=actor_id, role=role, content=content)
    step.update(reasoning_summary=reasoning, tool_calls=calls, tool_outputs=outputs, error=error)
    return step


def _history_to_trajectory(clean, qid):
    history = clean.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"Who&When sample {qid} missing history or trajectory")
    trace = hashlib.sha256(f"who-and-when:{qid}".encode()).hexdigest()[:32]
    used, names = set(), {}
    steps = [_history_step(entry, pos, trace, used, names) for pos, entry in enumerate(history)]
    status = clean.get("status") if clean.get("status") in _STATUSES else "completed"
    cap_keys = "has_environment_state has_step_checkpoints has_token_usage".split()
    caps = dict.fromkeys(cap_keys, False)
    caps.update(has_cost_ledger=False, supports_replay=False, supports_actor_attribution=True)
    aid = str(clean.get("agent_id") or "who-and-when")
    model = str(clean.get("model_name") or "unknown")
    agent = {"adapter_type": "passive_messages", "agent_id": aid, "model_name": model}
    raw = {"schema_version": "1.2.0", "trace_id": trace, "task_id": qid}
    raw.update(benchmark="who-and-when", domain=str(clean.get("domain") or "multi_agent"))
    raw.update(trial_index=0, seed=0, capabilities=caps, agent_meta=agent)
    raw.update(steps=steps, status=status)
    return raw


def _infer_subset(value):
    text = str(value or "").casefold()
    hand = "hand" in text or "hc_" in text or "_hc" in text or text == "hc"
    algo = "algorithm" in text or "ag_" in text or "_ag" in text or text == "ag"
    subset = WhoAndWhenSubset.HAND_CRAFTED if hand else WhoAndWhenSubset.ALGORITHM_GENERATED
    return subset if hand or algo else None


def _extract_records(payload):
    if isinstance(payload, Mapping):
        is_one = "history" in payload or "trajectory" in payload
        if is_one or ("question_ID" in payload and "question" in payload):
            return [dict(payload)]
        payload = next((payload[k] for k in ("samples", "tasks", "data") if k in payload), None)
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)) or not payload:
        raise ValueError("Who&When fixture samples must be a non-empty list")
    return [dict(item) for item in payload if isinstance(item, Mapping)]


class WhoAndWhenLoader:
    """Parse official Who&When records and strip ground truth into a separate object."""

    @staticmethod
    def load(path: str | Path) -> WhoAndWhenDataset:
        target = Path(path)
        files = [target] if target.is_file() else sorted(target.rglob("*.json"))
        if not files:
            raise ValueError("Who&When directory contains no JSON files")
        records = []
        for file in files:
            rel = file if target.is_file() else file.relative_to(target)
            hint = _infer_subset(rel) or _infer_subset(target)
            payload = json.loads(file.read_text(encoding="utf-8"))
            records.extend((item, hint) for item in _extract_records(payload))
        parsed_entries = []
        subsets_by_qid: dict[str, set[WhoAndWhenSubset]] = {}
        for item, hint in records:
            question_id = item.get("question_ID", item.get("question_id"))
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError("Who&When sample missing question_ID")
            question = item.get("question")
            if not isinstance(question, str):
                raise ValueError(f"Who&When sample {question_id} missing question")
            subset_value = item.get("subset", item.get("subset_type")) or hint
            subset = normalize_subset(subset_value or "algorithm_generated")
            parsed_entries.append((item, question_id, question, subset))
            subsets_by_qid.setdefault(question_id, set()).add(subset)
        samples, truths = [], []
        for item, raw_qid, question, subset in parsed_entries:
            question_id = (
                f"{subset.value}:{raw_qid}" if len(subsets_by_qid[raw_qid]) > 1 else raw_qid
            )
            raw_trajectory = item.get("trajectory")
            if isinstance(raw_trajectory, Mapping):
                assert_no_ground_truth_leak(raw_trajectory)
                trajectory = TrajectoryIR.model_validate(dict(raw_trajectory))
            else:
                built = _history_to_trajectory(_strip_truth(item), question_id)
                assert_no_ground_truth_leak(built)
                trajectory = TrajectoryIR.model_validate(built)
            sample = WhoAndWhenSample(
                question_id=question_id, question=question, subset=subset, trajectory=trajectory
            )
            ic, icorr = item.get("is_correct"), item.get("is_corrected")
            raw_truth = {
                k: item.get(k)
                for k in ("mistake_agent", "mistake_step", "mistake_reason", "ground_truth")
            }
            raw_truth.update(question_id=question_id, is_correct=ic if ic is not None else icorr)
            raw_truth["is_corrected"] = icorr if icorr is not None else ic
            samples.append(sample)
            truths.append(WhoAndWhenGroundTruth.model_validate(raw_truth))
        return WhoAndWhenDataset(samples=tuple(samples), ground_truths=tuple(truths))

    load_samples = staticmethod(lambda path: WhoAndWhenLoader.load(path).samples)
    load_ground_truths = staticmethod(lambda path: WhoAndWhenLoader.load(path).ground_truths)


__all__ = "SUBSET_LABELS SUBSET_ORDER WhoAndWhenDataset WhoAndWhenGroundTruth".split()
__all__ += "WhoAndWhenLoader WhoAndWhenSample WhoAndWhenSubset normalize_subset".split()
__all__ += ["assert_no_ground_truth_leak"]
