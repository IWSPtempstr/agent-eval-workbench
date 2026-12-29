"""Bounded multi-turn read-only decision-point rollout engine (v1.4).

Never executes evaluated-model commands on the host OS. Delegates static
read-only classification and Tier-1 Pre-Mutation Horizon extraction to
``decision_point_readonly`` and falls back to a budget-guarded Trace-Grounded
Simulator for missing read-only observations.
"""

from __future__ import annotations

import inspect
import json
import re
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from agent_eval_workbench.analysis.io_safety import redact_deep
from agent_eval_workbench.evaluation.decision_point_continuation import (
    _MAX_CONTINUATION_WIRE_CHARS,
    ContinuationResult,
    _format_tool_call,
    _prefix_messages,
    _prefix_messages_full,
    _raise_if_cancelled,
    _response_fields,
    _run_awaitable,
    _validate_concurrency,
    _window_wire_messages,
    run_parallel_tasks,
)
from agent_eval_workbench.evaluation.decision_point_readonly import (
    PreMutationObservation,
    classify_tool_call_readonly,
    extract_pre_mutation_observations,
    match_tier1_observation,
    normalize_tool_call,
)
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointInstance,
    DecisionPointRolloutTurn,
    SimulatedToolOutputRecord,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

MAX_SIM_OBS_CHARS = 24_000
DEFAULT_CONTINUATION_MAX_TOKENS = 2048
DEFAULT_SINGLE_TURN_MAX_TOKENS = 2048
DEFAULT_SIMULATOR_MAX_TOKENS = 1024

_SIMULATOR_SYSTEM = (
    "You are a trace-grounded read-only tool output simulator for offline agent evaluation. "
    "Use ONLY the provided redacted prefix and pre-mutation safe_observations. "
    "Never invent fixes, future post-mutation edits, or ungrounded facts. "
    'Return ONLY valid JSON: {"status": "ok" | "tool_error", "output": "<string>"}.'
)


def estimate_wire_upper_bound_usd(
    ledger: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int,
    pricing: Mapping[str, Any] | None,
    offline: bool,
) -> float:
    """Compute conservative UTF-8 byte upper-bound cost for the exact wire payload."""

    if offline:
        return 0.0
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("online dispatch requires positive integer max_tokens")
    if pricing is None:
        from agent_eval_workbench.datasets.decision_point import BudgetExceededError

        raise BudgetExceededError("online dispatch requires explicit pricing")
    wire_payload = {"messages": list(messages), "max_tokens": max_tokens}
    input_tokens = max(1, len(canonical_json(wire_payload).encode("utf-8")))
    return float(
        ledger.estimate_upper_bound_usd(
            input_tokens,
            max_tokens,
            pricing.get("input_price_per_token"),
            pricing.get("output_price_per_token"),
        )
    )


def _call_with_wire_max_tokens(
    caller: Any, messages: Sequence[Mapping[str, Any]], *, max_tokens: int | None
) -> Any:
    complete = getattr(caller, "complete", None)
    if callable(complete):
        raw = (
            complete(messages) if max_tokens is None else complete(messages, max_tokens=max_tokens)
        )
    elif callable(getattr(caller, "generate", None)):
        gen = caller.generate
        raw = gen(messages) if max_tokens is None else gen(messages, max_tokens=max_tokens)
    elif callable(caller):
        raw = caller(messages) if max_tokens is None else caller(messages, max_tokens=max_tokens)
    else:
        raise TypeError("caller must expose complete() or be callable")
    return _run_awaitable(raw) if inspect.isawaitable(raw) else raw


def _parse_simulator_payload(raw: Any, redactor: SecretRedactor) -> tuple[str, str] | None:
    content, _calls = _response_fields(raw)
    if not isinstance(content, str) or not content.strip():
        return None
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, Mapping):
        return None
    status = parsed.get("status")
    output = parsed.get("output")
    if status not in ("ok", "tool_error") or not isinstance(output, str):
        return None
    return status, redactor.redact_text(output)


def _cap_observations_for_sim(
    observations: Sequence[PreMutationObservation], max_chars: int = MAX_SIM_OBS_CHARS
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    used = 0
    for obs in observations:
        entry = {
            "step_index": obs.step_index,
            "tool_name": obs.tool_name,
            "arguments": obs.arguments,
            "status": obs.status,
            "output": obs.output,
        }
        chunk = canonical_json(entry)
        if used + len(chunk) > max_chars:
            remaining = max_chars - used
            if remaining <= 64:
                break
            entry["output"] = obs.output[: remaining - 64] + "...[truncated]"
            serialized.append(entry)
            break
        serialized.append(entry)
        used += len(chunk)
    return serialized


def _ensure_turn_call_ids(
    tool_calls: Sequence[Mapping[str, Any]], turn_index: int
) -> tuple[dict[str, Any], ...]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pos, call in enumerate(tool_calls):
        copied = dict(call)
        cid = copied.get("call_id") or copied.get("id")
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            cid = f"rollout_t{turn_index}_c{pos}"
            while cid in seen:
                cid = f"{cid}_x"
            if "function" in copied:
                copied["id"] = cid
            else:
                copied["call_id"] = cid
        seen.add(cid)
        normalized.append(copied)
    return tuple(normalized)


def extract_historical_rollout_turns(
    trajectory: Any,
    cut_step_index: int,
    max_turns: int,
    redactor: SecretRedactor,
) -> tuple[DecisionPointRolloutTurn, ...]:
    """Extract a comparable 1..H turn historical rollout using the same readonly rules."""

    steps = list(trajectory.steps)
    turns: list[DecisionPointRolloutTurn] = []
    pos = cut_step_index
    turn_idx = 1
    while pos < len(steps) and turn_idx <= max_turns:
        step = steps[pos]
        if step.role != "assistant" and not step.tool_calls and not step.content:
            pos += 1
            continue
        raw_calls = [tc.model_dump(mode="json") for tc in (step.tool_calls or ())]
        red_content = redactor.redact_text(step.content) if isinstance(step.content, str) else None
        red_calls = _ensure_turn_call_ids(
            [dict(redact_deep(c, redactor)) for c in raw_calls], turn_idx
        )
        if not (isinstance(red_content, str) and red_content.strip()) and not red_calls:
            turns.append(
                DecisionPointRolloutTurn(
                    turn_index=turn_idx,
                    response_content=red_content,
                    response_tool_calls=(),
                    tool_outputs=(),
                    stop_reason="empty_response",
                )
            )
            break
        if not red_calls:
            turns.append(
                DecisionPointRolloutTurn(
                    turn_index=turn_idx,
                    response_content=red_content,
                    response_tool_calls=(),
                    tool_outputs=(),
                    stop_reason="no_tool_calls",
                )
            )
            break
        if not all(classify_tool_call_readonly(c) for c in red_calls):
            turns.append(
                DecisionPointRolloutTurn(
                    turn_index=turn_idx,
                    response_content=red_content,
                    response_tool_calls=red_calls,
                    tool_outputs=(),
                    stop_reason="non_readonly_tool_call",
                )
            )
            break
        if turn_idx >= max_turns:
            turns.append(
                DecisionPointRolloutTurn(
                    turn_index=turn_idx,
                    response_content=red_content,
                    response_tool_calls=red_calls,
                    tool_outputs=(),
                    stop_reason="max_turns_reached",
                )
            )
            break
        # Collect immediate 1-to-1 non-injected_fault non-None tool_outputs before next assistant
        outputs_by_id: dict[str, tuple[str, str, str, int]] = {}
        scan = pos + 1
        while scan < len(steps) and steps[scan].role != "assistant":
            for out in steps[scan].tool_outputs or ():
                if out.status != "injected_fault" and out.output is not None and out.call_id:
                    red_out = redact_deep(out.output, redactor)
                    out_str = red_out if isinstance(red_out, str) else canonical_json(red_out)
                    outputs_by_id[out.call_id] = (
                        out.tool_name,
                        out.status,
                        out_str,
                        steps[scan].step_index,
                    )
            scan += 1
        expected_ids = [str(c.get("call_id") or c.get("id")) for c in red_calls]
        if scan >= len(steps) or not all(cid in outputs_by_id for cid in expected_ids):
            turns.append(
                DecisionPointRolloutTurn(
                    turn_index=turn_idx,
                    response_content=red_content,
                    response_tool_calls=red_calls,
                    tool_outputs=(),
                    stop_reason="no_tool_calls",
                )
            )
            break
        paired = tuple(
            SimulatedToolOutputRecord(
                call_id=cid,
                tool_name=outputs_by_id[cid][0],
                status=outputs_by_id[cid][1],  # type: ignore[arg-type]
                output=outputs_by_id[cid][2],
                output_source="historical_pre_mutation",
                source_step_index=outputs_by_id[cid][3],
            )
            for cid in expected_ids
        )
        turns.append(
            DecisionPointRolloutTurn(
                turn_index=turn_idx,
                response_content=red_content,
                response_tool_calls=red_calls,
                tool_outputs=paired,
                stop_reason="continued",
            )
        )
        pos = scan
        turn_idx += 1
    return tuple(turns)


class DecisionPointRolloutRunner:
    """Execute bounded read-only multi-turn continuation rollouts with Tier-1/Tier-2 replay."""

    def __init__(
        self,
        continuation_caller: Any,
        simulator_caller: Any,
        *,
        evaluated_model: str,
        simulator_model: str,
        max_turns: int,
        observations_by_instance: Mapping[str, Sequence[PreMutationObservation]],
        ledger: Any,
        continuation_pricing: Mapping[str, Any] | None = None,
        simulator_pricing: Mapping[str, Any] | None = None,
        continuation_max_tokens: int = DEFAULT_CONTINUATION_MAX_TOKENS,
        simulator_max_tokens: int = DEFAULT_SIMULATOR_MAX_TOKENS,
        offline: bool = False,
        redactor: SecretRedactor | None = None,
        concurrency: int = 1,
        system_appendix: str | None = None,
        old_system_segment: str | None = None,
    ) -> None:
        if not (2 <= max_turns <= 5):
            raise ValueError("DecisionPointRolloutRunner requires 2 <= max_turns <= 5")
        self._concurrency = _validate_concurrency(concurrency)
        self._cont_caller = continuation_caller
        self._sim_caller = simulator_caller
        self._evaluated_model = evaluated_model
        self._simulator_model = simulator_model
        self._max_turns = max_turns
        self._obs_by_id = {k: list(v) for k, v in observations_by_instance.items()}
        self._ledger = ledger
        self._cont_pricing = dict(continuation_pricing) if continuation_pricing else None
        self._sim_pricing = dict(simulator_pricing) if simulator_pricing else None
        self._cont_max_tokens = continuation_max_tokens
        self._sim_max_tokens = simulator_max_tokens
        self._offline = offline
        self._redactor = redactor or SecretRedactor()
        self._system_appendix = system_appendix
        self._old_system_segment = old_system_segment

    def run_instance(
        self,
        instance: DecisionPointInstance,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ContinuationResult:
        from agent_eval_workbench.datasets.decision_point_mining import _extract_content_and_cost

        if self._system_appendix is not None:
            history_messages = list(_prefix_messages_full(instance, self._redactor))
        else:
            history_messages = list(_prefix_messages(instance, self._redactor))
        messages = history_messages
        observations = self._obs_by_id.get(instance.instance_id, [])
        turns: list[DecisionPointRolloutTurn] = []
        turn_usages: list[dict[str, Any] | None] = []
        total_cost = 0.0
        has_cost = False
        for turn_index in range(1, self._max_turns + 1):
            if self._system_appendix is not None:
                from agent_eval_workbench.evaluation.decision_point_appendix import (
                    apply_system_appendix,
                    window_messages_preserving_appendix,
                )

                injected, appendix_indices = apply_system_appendix(
                    history_messages,
                    self._redactor.redact_text(self._system_appendix),
                    old_target_text=(
                        self._redactor.redact_text(self._old_system_segment)
                        if self._old_system_segment is not None
                        else None
                    ),
                )
                wire_msgs = window_messages_preserving_appendix(
                    injected,
                    appendix_indices,
                    max_chars=_MAX_CONTINUATION_WIRE_CHARS,
                )
            else:
                wire_msgs = _window_wire_messages(messages)
            upper = estimate_wire_upper_bound_usd(
                self._ledger,
                wire_msgs,
                max_tokens=self._cont_max_tokens,
                pricing=self._cont_pricing,
                offline=self._offline,
            )
            if cancel_event is not None:
                token = self._ledger.reserve_or_wait(upper, cancel_event)
            else:
                token = self._ledger.reserve(upper)
            if cancel_event is not None and cancel_event.is_set():
                self._ledger.release(token)
                _raise_if_cancelled(cancel_event)
            from agent_eval_workbench.evaluation.decision_point_appendix import (
                extract_usage,
                notify_call_context,
            )

            notify_call_context(
                self._cont_caller,
                role="continuation",
                instance_id=instance.instance_id,
                turn_index=turn_index,
            )
            from agent_eval_workbench.gateway.client import (
                ContentPolicyError,
                ProviderTimeoutError,
            )

            try:
                raw = _call_with_wire_max_tokens(
                    self._cont_caller, wire_msgs, max_tokens=self._cont_max_tokens
                )
            except (ContentPolicyError, ProviderTimeoutError) as exc:
                self._ledger.release(token)
                reason = (
                    "provider_content_policy"
                    if isinstance(exc, ContentPolicyError)
                    else "provider_timeout"
                )
                turns.append(
                    DecisionPointRolloutTurn(
                        turn_index=turn_index,
                        response_content=None,
                        response_tool_calls=(),
                        tool_outputs=(),
                        stop_reason=reason,
                    )
                )
                break
            except BaseException:
                try:
                    self._ledger.settle(token, 0.0 if self._offline else None)
                except BaseException:
                    pass
                raise
            _c, actual_cost = _extract_content_and_cost(
                raw, offline=self._offline, pricing=self._cont_pricing
            )
            settled_cost = self._ledger.settle(token, actual_cost)
            if not self._offline and settled_cost is None:
                from agent_eval_workbench.datasets.decision_point import BudgetExceededError

                raise BudgetExceededError("budget_unknown_cost: continuation response cost missing")
            if isinstance(actual_cost, (int, float)):
                total_cost += float(actual_cost)
                has_cost = True
            turn_usages.append(extract_usage(raw))
            content, raw_calls = _response_fields(raw)
            red_content = self._redactor.redact_text(content) if content is not None else None
            red_calls = _ensure_turn_call_ids(
                [dict(self._redactor.redact_obj(dict(c))) for c in raw_calls], turn_index
            )
            if not (isinstance(red_content, str) and red_content.strip()) and not red_calls:
                turns.append(
                    DecisionPointRolloutTurn(
                        turn_index=turn_index,
                        response_content=red_content,
                        response_tool_calls=(),
                        tool_outputs=(),
                        stop_reason="empty_response",
                    )
                )
                break
            if not red_calls:
                turns.append(
                    DecisionPointRolloutTurn(
                        turn_index=turn_index,
                        response_content=red_content,
                        response_tool_calls=(),
                        tool_outputs=(),
                        stop_reason="no_tool_calls",
                    )
                )
                break
            if not all(classify_tool_call_readonly(c) for c in red_calls):
                turns.append(
                    DecisionPointRolloutTurn(
                        turn_index=turn_index,
                        response_content=red_content,
                        response_tool_calls=red_calls,
                        tool_outputs=(),
                        stop_reason="non_readonly_tool_call",
                    )
                )
                break
            if turn_index >= self._max_turns:
                turns.append(
                    DecisionPointRolloutTurn(
                        turn_index=turn_index,
                        response_content=red_content,
                        response_tool_calls=red_calls,
                        tool_outputs=(),
                        stop_reason="max_turns_reached",
                    )
                )
                break
            # Resolve each read-only call via Tier-1 then Tier-2
            outputs: list[SimulatedToolOutputRecord] = []
            sim_error = False
            for call in red_calls:
                cid = str(call.get("call_id") or call.get("id"))
                name, args, _ = normalize_tool_call(call)
                tool_name = name or "unknown"
                hit = match_tier1_observation(call, observations)
                if hit is not None:
                    outputs.append(
                        SimulatedToolOutputRecord(
                            call_id=cid,
                            tool_name=tool_name,
                            status=hit.status,  # type: ignore[arg-type]
                            output=hit.output,
                            output_source="historical_pre_mutation",
                            source_step_index=hit.step_index,
                        )
                    )
                    continue
                sim_payload = {
                    "instance_id": instance.instance_id,
                    "prefix_messages": [dict(m) for m in history_messages[-6:]],
                    "safe_observations": _cap_observations_for_sim(observations),
                    "prior_rollout_turns": [t.model_dump(mode="json") for t in turns],
                    "current_tool_call": {"tool_name": tool_name, "arguments": args or {}},
                }
                sim_msgs = [
                    {"role": "system", "content": _SIMULATOR_SYSTEM},
                    {"role": "user", "content": canonical_json(sim_payload)},
                ]
                sim_upper = estimate_wire_upper_bound_usd(
                    self._ledger,
                    sim_msgs,
                    max_tokens=self._sim_max_tokens,
                    pricing=self._sim_pricing,
                    offline=self._offline,
                )
                if cancel_event is not None:
                    sim_token = self._ledger.reserve_or_wait(sim_upper, cancel_event)
                else:
                    sim_token = self._ledger.reserve(sim_upper)
                if cancel_event is not None and cancel_event.is_set():
                    self._ledger.release(sim_token)
                    _raise_if_cancelled(cancel_event)
                notify_call_context(
                    self._sim_caller,
                    role="simulator",
                    instance_id=instance.instance_id,
                    turn_index=turn_index,
                )
                try:
                    sim_raw = _call_with_wire_max_tokens(
                        self._sim_caller, sim_msgs, max_tokens=self._sim_max_tokens
                    )
                except BaseException:
                    try:
                        self._ledger.settle(sim_token, 0.0 if self._offline else None)
                    except BaseException:
                        pass
                    raise
                _sc, sim_cost = _extract_content_and_cost(
                    sim_raw, offline=self._offline, pricing=self._sim_pricing
                )
                # Priority 1: settle budget BEFORE parsing simulator JSON
                settled_sim = self._ledger.settle(sim_token, sim_cost)
                if not self._offline and settled_sim is None:
                    from agent_eval_workbench.datasets.decision_point import BudgetExceededError

                    raise BudgetExceededError(
                        "budget_unknown_cost: simulator response cost missing"
                    )
                if isinstance(sim_cost, (int, float)):
                    total_cost += float(sim_cost)
                    has_cost = True
                parsed_sim = _parse_simulator_payload(sim_raw, self._redactor)
                if parsed_sim is None:
                    sim_error = True
                    break
                outputs.append(
                    SimulatedToolOutputRecord(
                        call_id=cid,
                        tool_name=tool_name,
                        status=parsed_sim[0],  # type: ignore[arg-type]
                        output=parsed_sim[1],
                        output_source="trace_grounded_simulator",
                        source_step_index=None,
                    )
                )
            if sim_error:
                turns.append(
                    DecisionPointRolloutTurn(
                        turn_index=turn_index,
                        response_content=red_content,
                        response_tool_calls=red_calls,
                        tool_outputs=(),
                        stop_reason="simulator_error",
                    )
                )
                break
            turns.append(
                DecisionPointRolloutTurn(
                    turn_index=turn_index,
                    response_content=red_content,
                    response_tool_calls=red_calls,
                    tool_outputs=tuple(outputs),
                    stop_reason="continued",
                )
            )
            wire_calls = [
                _format_tool_call(call, str(call.get("call_id") or call.get("id")))
                for call in red_calls
            ]
            history_messages.append(
                {"role": "assistant", "content": red_content, "tool_calls": wire_calls}
            )
            for out in outputs:
                history_messages.append(
                    {"role": "tool", "tool_call_id": out.call_id, "content": out.output}
                )
            if messages is not history_messages:
                messages = history_messages
        final = turns[-1]
        return ContinuationResult(
            instance_id=instance.instance_id,
            evaluated_model=self._evaluated_model,
            response_content=final.response_content,
            response_tool_calls=final.response_tool_calls,
            cost_usd=total_cost if has_cost else None,
            rollout_turns=tuple(turns),
            usage=next((usage for usage in reversed(turn_usages) if usage is not None), None),
            turn_usages=tuple(turn_usages),
        )

    def run(
        self,
        benchmark: Any,
        *,
        concurrency: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[ContinuationResult]:
        instances = list(benchmark.instances)
        workers = self._concurrency if concurrency is None else _validate_concurrency(concurrency)
        if self._offline:
            workers = 1
        if workers > 1 and len(instances) > 1:
            return run_parallel_tasks(
                instances,
                lambda item, event: self.run_instance(item, cancel_event=event),
                concurrency=workers,
                cancel_event=cancel_event,
            )
        return [self.run_instance(inst, cancel_event=cancel_event) for inst in instances]


__all__ = [
    "DEFAULT_CONTINUATION_MAX_TOKENS",
    "DEFAULT_SIMULATOR_MAX_TOKENS",
    "DEFAULT_SINGLE_TURN_MAX_TOKENS",
    "DecisionPointRolloutRunner",
    "PreMutationObservation",
    "classify_tool_call_readonly",
    "estimate_wire_upper_bound_usd",
    "extract_historical_rollout_turns",
    "extract_pre_mutation_observations",
    "match_tier1_observation",
    "normalize_tool_call",
]
