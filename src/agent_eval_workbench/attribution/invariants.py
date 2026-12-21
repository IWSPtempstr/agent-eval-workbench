"""Stage 1 guard-checked deterministic step-level constraint engine."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from agent_eval_workbench.attribution.entities import (
    _ACTORS,
    _DEFAULT_IDENTITY_TOOLS,
    _as_dict,
    _collect_entities,
    _entity_args,
    _entity_reasons,
    _get,
    _guardrail_reasons,
    _identity_ok,
    _mismatch_reasons,
    _normalize_target,
    _note,
    _repetition_reasons,
    _simulator_leak_reasons,
    _target_args,
)
from agent_eval_workbench.attribution.taxonomy import (
    CONSTRAINT_SEVERITY,
    ValidationLogEntry,
    _milestone_requires_write,
    invalid_invocation_reasons,
    normalize_tool_schemas,
    schema_error_signal,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import EvidenceReference

INV_INVALID_INVOCATION = "INV_INVALID_INVOCATION"
INV_GUARDRAIL_TRIGGERED = "INV_GUARDRAIL_TRIGGERED"
INV_ENTITY_INVENTION_OR_LOSS = "INV_ENTITY_INVENTION_OR_LOSS"
INV_REASONING_ACTION_MISMATCH = "INV_REASONING_ACTION_MISMATCH"
INV_STEP_REPETITION_LOOP = "INV_STEP_REPETITION_LOOP"
INV_PREMATURE_UNVERIFIED_TERMINATION = "INV_PREMATURE_UNVERIFIED_TERMINATION"
INV_SIMULATOR_OR_SYSTEM_FAILURE = "INV_SIMULATOR_OR_SYSTEM_FAILURE"
INV_BUDGET_EXHAUSTED = "INV_BUDGET_EXHAUSTED"

_BUDGET_STATUSES = frozenset(
    "max_steps_exceeded wall_time_exceeded cost_budget_exceeded loop_stall_halted".split()
)
_SYSTEM_FAULT_CATEGORIES = frozenset(
    "infra_error injected_env_fault simulator_or_env_fault".split()
)
_COMPLETION_RE = re.compile(
    r"\b(?:done|completed?|finished|successfully|all set)\b|已办妥|已完成|完成了|搞定了",
    re.IGNORECASE,
)


def _event(st: dict[str, Any], call: dict[str, Any], out: dict[str, Any] | None, occ: int):
    tool = str(call.get("tool_name") or "")
    args = call.get("arguments") if isinstance(call.get("arguments"), Mapping) else {}
    out = out or {}
    status = out.get("status")
    injected = bool(out.get("injected_fault_type") or status == "injected_fault")
    return {
        "occ": occ,
        "step_index": st["step_index"],
        "call_id": call.get("call_id"),
        "tool_name": tool,
        "arguments": dict(args),
        "signature": (tool, canonical_json(dict(args))),
        "is_mutating": bool(call.get("is_mutating")),
        "output": out,
        "output_value": out.get("output"),
        "ok": status == "ok",
        "commit_status": out.get("commit_status"),
        "failed": status in {"tool_error", "injected_fault"} or injected,
        "injected": injected,
    }


class GuardCheckedConstraintEngine:
    """Evaluate guard-gated deterministic constraints over every step prefix."""

    engine_version = "guard-checked-constraints-1.0.0"

    def check(
        self,
        trajectory: Any,
        *,
        tool_schemas: Any = None,
        guardrail_policy: Mapping[str, Any] | None = None,
        simulator_policy: Mapping[str, Any] | None = None,
        milestone_spec: Any = None,
        requires_write: bool | None = None,
    ) -> list[ValidationLogEntry]:
        raw = _as_dict(trajectory)
        steps: list[dict[str, Any]] = []
        for position, raw_step in enumerate(raw.get("steps") or []):
            step = _as_dict(raw_step)
            step["step_index"] = int(step.get("step_index", position))
            step["calls"] = [_as_dict(call) for call in step.get("tool_calls") or []]
            step["outputs"] = [_as_dict(out) for out in step.get("tool_outputs") or []]
            step["out_by_id"] = {o.get("call_id"): o for o in step["outputs"] if o.get("call_id")}
            step["error"] = _as_dict(step.get("error")) if step.get("error") else {}
            step["events"] = []
            call_ids = {c.get("call_id") for c in step["calls"] if c.get("call_id")}
            step["delayed"] = [o for cid, o in step["out_by_id"].items() if cid not in call_ids]
            steps.append(step)
        steps.sort(key=lambda item: item["step_index"])
        all_outputs: dict[str, tuple[dict[str, Any], int]] = {}
        for step in steps:
            for cid, out in step["out_by_id"].items():
                all_outputs.setdefault(cid, (out, step["step_index"]))
        all_events: list[dict[str, Any]] = []
        for step in steps:
            for call in step["calls"]:
                cid = call.get("call_id")
                out = step["out_by_id"].get(cid)
                out_step = step["step_index"] if out is not None else None
                if out is None and cid in all_outputs:
                    out, out_step = all_outputs[cid]
                event = _event(step, call, out, len(all_events))
                event["output_step_index"] = out_step
                all_events.append(event)
                step["events"].append(event)

        inv, guard, entity, mismatch, repeat, premature, simulator, budget = (
            INV_INVALID_INVOCATION,
            INV_GUARDRAIL_TRIGGERED,
            INV_ENTITY_INVENTION_OR_LOSS,
            INV_REASONING_ACTION_MISMATCH,
            INV_STEP_REPETITION_LOOP,
            INV_PREMATURE_UNVERIFIED_TERMINATION,
            INV_SIMULATOR_OR_SYSTEM_FAILURE,
            INV_BUDGET_EXHAUSTED,
        )
        policy = dict(guardrail_policy or {})
        sim_policy = dict(simulator_policy or {})
        schemas = normalize_tool_schemas(tool_schemas)
        status = str(raw.get("status") or "")
        records: list[tuple[Any, ...]] = []
        violation_occs: set[tuple[str, int]] = set()
        observed_entities: set[str] = set()
        verified_identity = policy.get("identity_verified") is True
        history: list[dict[str, Any]] = []

        def emit(cid, step, violated, note, event=None, target="", guard_matched=True) -> None:
            occ = event["occ"] if event else None
            tool, call_id = (event["tool_name"], event["call_id"]) if event else (None, None)
            obs = event["output_value"] if event else step.get("content")
            records.append(
                (
                    cid,
                    step["step_index"],
                    step["actor_id"],
                    violated,
                    note,
                    occ,
                    tool,
                    call_id,
                    obs,
                    target,
                    None,
                    guard_matched,
                )
            )
            if violated and occ is not None:
                violation_occs.add((cid, occ))

        for position, step in enumerate(steps):
            is_last = position == len(steps) - 1
            events = step["events"]
            prefix_entities = frozenset(observed_entities)
            guard_error = _get(step.get("error") or {}, "category") == "guardrail_violation"
            step_guardrail_violated = False
            for event_index, event in enumerate(events):
                target = _normalize_target(_target_args(event["arguments"]))
                if schemas is not None or schema_error_signal(step, event["output_value"]):
                    reasons = invalid_invocation_reasons(schemas, step, event)
                    emit(inv, step, bool(reasons), _note(reasons, "ok"), event, target)
                if policy or guard_error:
                    reasons = _guardrail_reasons(policy, event, verified_identity, guard_error)
                    step_guardrail_violated |= bool(reasons)
                    emit(guard, step, bool(reasons), _note(reasons, "ok"), event, target)
                eargs = _entity_args(event["arguments"])
                if eargs:
                    if not prefix_entities:
                        emit(
                            entity,
                            step,
                            False,
                            "guard_inactive:no_prefix_entities",
                            event,
                            target,
                            guard_matched=False,
                        )
                    else:
                        reasons = _entity_reasons(eargs, prefix_entities)
                        emit(entity, step, bool(reasons), _note(reasons, "ok"), event, target)
                reasoning = (step.get("reasoning_summary") or "").strip()
                if reasoning:
                    reasons = _mismatch_reasons(reasoning, events)
                    emit(mismatch, step, bool(reasons), _note(reasons, "ok"), event, target)
                prior = history + events[:event_index]
                if any(item["signature"] == event["signature"] for item in prior):
                    reasons = _repetition_reasons(event["signature"], prior)
                    emit(repeat, step, bool(reasons), _note(reasons, "ok"), event, target)

            if step.get("actor_type") == "user_simulator":
                reasons = _simulator_leak_reasons(step.get("content"), sim_policy)
                emit(simulator, step, bool(reasons), _note(reasons, "ok"))

            category = str((step.get("error") or {}).get("category") or "")
            for event in events:
                fault = f"step_error:{category}" if category in _SYSTEM_FAULT_CATEGORIES else None
                if event["injected"]:
                    out = event["output"] or {}
                    kind = out.get("injected_fault_type") or out.get("status")
                    fault = f"injected_fault:{kind}"
                if fault is not None:
                    target = _normalize_target(_target_args(event["arguments"]))
                    emit(simulator, step, True, fault, event, target)
            if category in _SYSTEM_FAULT_CATEGORIES and not events:
                emit(simulator, step, True, f"step_error:{category}")

            if is_last:
                init_hash, terminal_hash = (
                    raw.get("initial_state_hash"),
                    raw.get("terminal_state_hash"),
                )
                if requires_write is not None:
                    needs_write = bool(requires_write)
                elif "requires_write" in policy:
                    needs_write = bool(policy.get("requires_write"))
                elif milestone_spec is not None:
                    needs_write = _milestone_requires_write(milestone_spec)
                else:
                    needs_write = any(e["is_mutating"] for s in steps for e in s["events"])
                final_text = " ".join(
                    text for text in (step.get("content"), step.get("reasoning_summary")) if text
                )
                if (
                    step.get("role") == "assistant"
                    and init_hash
                    and terminal_hash
                    and needs_write
                    and _COMPLETION_RE.search(final_text)
                ):
                    same = str(init_hash).casefold() == str(terminal_hash).casefold()
                    note = "claimed_completion_with_unchanged_terminal_state"
                    emit(premature, step, same, note if same else "terminal_state_changed")
                telemetry = _as_dict(raw.get("harness_telemetry") or {})
                breaker = telemetry.get("circuit_breaker_triggered")
                guard_halt = status == "guardrail_halted" or breaker == "guardrail_halted"
                if status != "guardrail_halted" and (
                    status in _BUDGET_STATUSES or (breaker and breaker != "guardrail_halted")
                ):
                    notes = [f"status:{status}"] if status in _BUDGET_STATUSES else []
                    if breaker and breaker != "guardrail_halted":
                        notes.append(f"circuit_breaker:{breaker}")
                    emit(budget, step, True, "; ".join(notes))
                if status in {"infra_error", "simulator_fault"}:
                    emit(simulator, step, True, f"trajectory_status:{status}")
                if guard_halt and not step_guardrail_violated:
                    emit(guard, step, True, "trajectory_status:guardrail_halted")

            for event in events:
                if (
                    event.get("output_step_index") == step["step_index"]
                    and event["output_value"] is not None
                ):
                    _collect_entities(event["output_value"], observed_entities)
            for out in step["delayed"]:
                if out.get("output") is not None:
                    _collect_entities(out.get("output"), observed_entities)
            if step.get("role") in {"user", "system"} or step.get("actor_type") in _ACTORS:
                _collect_entities(step.get("content") or "", observed_entities)
            id_tools = {str(x) for x in (policy.get("identity_tools") or _DEFAULT_IDENTITY_TOOLS)}
            if any(
                e.get("output_step_index") == step["step_index"]
                and e["ok"]
                and e["tool_name"] in id_tools
                and _identity_ok(e["output_value"])
                for e in events
            ):
                verified_identity = True
            for out in step["delayed"]:
                if (
                    out.get("status") == "ok"
                    and str(out.get("tool_name") or "") in id_tools
                    and _identity_ok(out.get("output"))
                ):
                    verified_identity = True
            history.extend(events)

        if not steps:
            empty = {"step_index": None, "actor_id": None, "content": None}
            if status in _BUDGET_STATUSES:
                emit(INV_BUDGET_EXHAUSTED, empty, True, f"status:{status}")
            if status in {"infra_error", "simulator_fault"}:
                emit(INV_SIMULATOR_OR_SYSTEM_FAILURE, empty, True, f"trajectory_status:{status}")

        events_by_occ = {event["occ"]: event for event in all_events}
        for index, record in enumerate(records):
            if not record[3] or record[5] is None:
                continue
            occ, sid, cid, tool_name, target = record[5], record[1], record[0], record[6], record[9]
            viol_event = events_by_occ.get(occ)
            if (
                cid == INV_GUARDRAIL_TRIGGERED
                and viol_event
                and viol_event["is_mutating"]
                and (
                    viol_event.get("commit_status") == "committed"
                    or (viol_event.get("commit_status") is None and viol_event["ok"])
                )
            ):
                continue
            for candidate in all_events:
                if candidate["occ"] <= occ or candidate["step_index"] <= sid:
                    continue
                if tool_name and candidate["tool_name"] != tool_name:
                    continue
                if target and _normalize_target(_target_args(candidate["arguments"])) != target:
                    continue
                if not candidate["ok"] or (cid, candidate["occ"]) in violation_occs:
                    continue
                rec_step = max(
                    candidate["step_index"],
                    candidate.get("output_step_index") or candidate["step_index"],
                )
                records[index] = record[:10] + (rec_step,) + record[11:]
                break

        entries: list[ValidationLogEntry] = []
        for (
            cid,
            sid,
            actor,
            violated,
            note,
            _occ,
            tool,
            call_id,
            obs,
            _target,
            recovered,
            guard_matched,
        ) in records:
            evidence = EvidenceReference(
                step_index=sid,
                source="guard_checked_constraint_engine",
                quote=note,
                field="validation_log",
                tool_name=tool,
                call_id=call_id,
                constraint_id=cid,
                observation=obs,
                note=note,
            )
            entries.append(
                ValidationLogEntry(
                    step_index=sid,
                    constraint_id=cid,
                    guard_matched=guard_matched,
                    violated=violated,
                    recovered_at_step=recovered,
                    actor_id=actor,
                    evidence=evidence,
                    severity_tier=CONSTRAINT_SEVERITY.get(cid),
                    blocks_dag_frontier=None,
                )
            )
        return entries


__all__ = [
    "GuardCheckedConstraintEngine",
    "INV_BUDGET_EXHAUSTED",
    "INV_ENTITY_INVENTION_OR_LOSS",
    "INV_GUARDRAIL_TRIGGERED",
    "INV_INVALID_INVOCATION",
    "INV_PREMATURE_UNVERIFIED_TERMINATION",
    "INV_REASONING_ACTION_MISMATCH",
    "INV_SIMULATOR_OR_SYSTEM_FAILURE",
    "INV_STEP_REPETITION_LOOP",
]
