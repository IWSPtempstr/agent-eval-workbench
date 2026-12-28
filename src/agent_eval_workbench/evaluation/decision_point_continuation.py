"""Decision-point single-turn continuation runner over redacted prefix messages."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agent_eval_workbench.security import SecretRedactor

if TYPE_CHECKING:
    from agent_eval_workbench.schemas.decision_point import DecisionPointInstance


def _validate_concurrency(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 16):
        raise ValueError("concurrency must be an integer between 1 and 16")
    return value


def run_parallel_tasks(
    items: Sequence[Any],
    worker: Any,
    *,
    concurrency: int,
    cancel_event: threading.Event | None = None,
) -> list[Any]:
    """Run worker(item, cancel_event) preserving input order with fail-fast cancellation."""

    workers = _validate_concurrency(concurrency)
    if workers == 1 or len(items) <= 1:
        return [worker(item, cancel_event) for item in items]
    event = cancel_event if cancel_event is not None else threading.Event()
    results: list[Any] = [None] * len(items)
    if not items:
        return results
    executor = ThreadPoolExecutor(max_workers=min(workers, len(items)))
    futures: dict[Any, int] = {}
    try:
        for index, item in enumerate(items):
            futures[executor.submit(worker, item, event)] = index
        first_error: BaseException | None = None
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except BaseException as exc:  # noqa: BLE001 - propagate after draining
                if first_error is None:
                    first_error = exc
                event.set()
                for pending in futures:
                    if pending is not future:
                        pending.cancel()
        if first_error is not None:
            # Drain every in-flight worker so reservations settle/release exactly once.
            for future in futures:
                if future.cancelled() or future.done():
                    try:
                        future.result()
                    except BaseException:  # noqa: BLE001
                        pass
            raise first_error
        return results
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        from agent_eval_workbench.datasets.decision_point import BudgetExceededError

        raise BudgetExceededError("budget_cancelled: worker cancelled before dispatch")


_MAX_CONTINUATION_WIRE_CHARS = 240_000
_OMISSION_NOTICE = "[... earlier session turns omitted to fit model context window ...]"
_TRUNCATION_MARKER = "...[truncated]..."


def _canonical_text(payload: Any) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )


def _middle_truncate(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= len(_TRUNCATION_MARKER):
        return text[:max_len]
    remaining = max_len - len(_TRUNCATION_MARKER)
    head_len = remaining // 2
    tail_len = remaining - head_len
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{text[:head_len]}{_TRUNCATION_MARKER}{tail}"


def _group_wire_units(messages: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    units: list[list[dict[str, Any]]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            unit = [msg]
            idx += 1
            while idx < total and messages[idx].get("role") == "tool":
                unit.append(messages[idx])
                idx += 1
            units.append(unit)
        else:
            units.append([msg])
            idx += 1
    return units


def _truncate_unit_contents(
    unit: Sequence[dict[str, Any]], max_content_len: int
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for msg in unit:
        copied = dict(msg)
        content = copied.get("content")
        if isinstance(content, str) and len(content) > max_content_len:
            copied["content"] = _middle_truncate(content, max_content_len)
        result.append(copied)
    return result


def _fit_unit_to_budget(
    unit: Sequence[dict[str, Any]], prefix: Sequence[dict[str, Any]], max_chars: int
) -> list[dict[str, Any]]:
    copied_unit = [dict(msg) for msg in unit]
    if len(_canonical_text([*prefix, *copied_unit])) <= max_chars:
        return copied_unit
    str_lengths = [
        len(msg["content"]) for msg in copied_unit if isinstance(msg.get("content"), str)
    ]
    if not str_lengths:
        return copied_unit
    lo, hi = 0, max(str_lengths)
    best: list[dict[str, Any]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _truncate_unit_contents(copied_unit, mid)
        if len(_canonical_text([*prefix, *candidate])) <= max_chars:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best if best is not None else _truncate_unit_contents(copied_unit, 0)


def _window_wire_messages(
    messages: list[dict[str, Any]], max_chars: int = _MAX_CONTINUATION_WIRE_CHARS
) -> list[dict[str, Any]]:
    if len(_canonical_text(messages)) <= max_chars:
        return messages
    units = _group_wire_units(messages)
    if not units:
        return messages

    head_budget = max_chars // 6
    head_msg_limit = max_chars // 8
    raw_head_units: list[list[dict[str, Any]]] = []
    idx = 0
    while idx < len(units) and len(units[idx]) == 1 and units[idx][0].get("role") == "system":
        raw_head_units.append(units[idx])
        idx += 1
    if idx < len(units) and len(units[idx]) == 1 and units[idx][0].get("role") == "user":
        raw_head_units.append(units[idx])
        idx += 1

    head_msgs: list[dict[str, Any]] = []
    accepted_head = 0
    for unit in raw_head_units:
        capped = _truncate_unit_contents(unit, head_msg_limit)
        if len(_canonical_text([*head_msgs, *capped])) <= head_budget:
            head_msgs.extend(capped)
            accepted_head += 1
        else:
            fitted = _fit_unit_to_budget(capped, head_msgs, head_budget)
            if len(_canonical_text([*head_msgs, *fitted])) <= head_budget:
                head_msgs.extend(fitted)
                accepted_head += 1
            else:
                break

    remaining_units = units[accepted_head:]
    if not remaining_units:
        if len(_canonical_text(head_msgs)) <= max_chars:
            return head_msgs
        return _fit_unit_to_budget(head_msgs, (), max_chars)

    marker_unit = [{"role": "user", "content": _OMISSION_NOTICE}]
    tail_units: list[list[dict[str, Any]]] = []
    tail_msgs: list[dict[str, Any]] = []
    for unit in reversed(remaining_units):
        candidate_tail = [*unit, *tail_msgs]
        omitted = len(tail_units) + 1 < len(remaining_units)
        candidate = [*head_msgs, *(marker_unit if omitted else ()), *candidate_tail]
        if len(_canonical_text(candidate)) <= max_chars:
            tail_units.append(unit)
            tail_msgs = candidate_tail
        else:
            break

    if tail_msgs:
        omitted = len(tail_units) < len(remaining_units)
        return [*head_msgs, *(marker_unit if omitted else ()), *tail_msgs]

    omitted = len(remaining_units) > 1
    prefix = [*head_msgs, *(marker_unit if omitted else ())]
    final_unit = _fit_unit_to_budget(remaining_units[-1], prefix, max_chars)
    return [*prefix, *final_unit]


def _run_awaitable(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(awaitable)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _parse_json_object(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    for candidate in (text, text[text.find("{") : text.rfind("}") + 1]):
        try:
            loaded = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(loaded, Mapping):
            return dict(loaded)
    return None


def _valid_quality(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 5:
        return value
    return None


@dataclass(frozen=True)
class ContinuationResult:
    """Single-turn or bounded multi-turn response generated for one decision-point instance."""

    instance_id: str
    evaluated_model: str
    response_content: str | None
    response_tool_calls: tuple[dict[str, Any], ...] = ()
    cost_usd: float | None = None
    rollout_turns: tuple[Any, ...] | None = None
    usage: dict[str, Any] | None = None
    turn_usages: tuple[dict[str, Any] | None, ...] = ()


def _tool_call_id(item: Mapping[str, Any]) -> str | None:
    for field in ("call_id", "id", "tool_call_id"):
        value = item.get(field)
        if value is not None and value != "":
            return str(value)
    return None


def _format_tool_call(call: Mapping[str, Any], call_id: str) -> dict[str, Any]:
    if "function" in call and isinstance(call["function"], Mapping):
        fn = call["function"]
        args = fn.get("arguments", "{}")
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": str(fn.get("name") or "tool"), "arguments": args_str},
        }
    name = str(call.get("tool_name") or call.get("name") or "tool")
    raw_args = call.get("arguments", {})
    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def _prefix_messages_full(instance: Any, redactor: SecretRedactor) -> list[dict[str, Any]]:
    prefix = (
        instance.get("prefix_messages", ())
        if isinstance(instance, Mapping)
        else getattr(instance, "prefix_messages", ())
    )
    steps = [
        item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
        for item in prefix
    ]
    owners: dict[str, int] = {}
    calls_by_step: dict[int, dict[str, Mapping[str, Any]]] = {}
    outputs_by_step: dict[int, dict[str, Mapping[str, Any]]] = {}
    for step_pos, data in enumerate(steps):
        if data.get("role") == "assistant":
            for call in data.get("tool_calls") or ():
                if isinstance(call, Mapping) and (call_id := _tool_call_id(call)) is not None:
                    owners[call_id] = step_pos
                    calls_by_step.setdefault(step_pos, {}).setdefault(call_id, call)
        for output in data.get("tool_outputs") or ():
            if not isinstance(output, Mapping):
                continue
            call_id = _tool_call_id(output)
            if call_id in owners:
                outputs_by_step.setdefault(owners[call_id], {}).setdefault(call_id, output)

    messages: list[dict[str, Any]] = []
    for step_pos, data in enumerate(steps):
        role = str(data.get("role") or "user")
        if role == "tool":
            continue
        content = data.get("content")
        text = redactor.redact_text(content) if isinstance(content, str) else ""
        if data.get("error"):
            err_text = json.dumps(redactor.redact_obj(dict(data["error"])), ensure_ascii=False)
            text = f"{text}\n[error] {err_text}".strip()

        calls = calls_by_step.get(step_pos, {})
        outputs = outputs_by_step.get(step_pos, {})
        if not outputs:
            if text or not data.get("tool_calls") or role != "assistant":
                messages.append({"role": role, "content": text})
            continue

        # The API requires all results immediately after the assistant's tool calls.
        wire_ids = {call_id: redactor.redact_text(call_id) for call_id in outputs}
        messages.append(
            {
                "role": "assistant",
                "content": text or None,
                "tool_calls": [
                    _format_tool_call(redactor.redact_obj(dict(call)), wire_ids[call_id])
                    for call_id, call in calls.items()
                    if call_id in outputs
                ],
            }
        )
        for call_id, output in outputs.items():
            out_payload = redactor.redact_obj(dict(output))
            out_content = out_payload.get("output", out_payload)
            out_str = (
                out_content
                if isinstance(out_content, str)
                else json.dumps(out_content, ensure_ascii=False)
            )
            messages.append({"role": "tool", "tool_call_id": wire_ids[call_id], "content": out_str})
    return messages


def _prefix_messages(instance: Any, redactor: SecretRedactor) -> list[dict[str, Any]]:
    return _window_wire_messages(_prefix_messages_full(instance, redactor))


def _response_fields(raw: Any) -> tuple[str | None, tuple[dict[str, Any], ...]]:
    if isinstance(raw, Mapping):
        if isinstance(raw.get("choices"), list):
            try:
                message = raw["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                return None, ()
            if isinstance(message, Mapping):
                content = message.get("content")
                calls = message.get("tool_calls") or ()
                return (
                    content if isinstance(content, str) else None,
                    tuple(dict(call) for call in calls if isinstance(call, Mapping)),
                )
        content = raw.get("response_content", raw.get("content"))
        calls = raw.get("response_tool_calls", raw.get("tool_calls")) or ()
        return (
            content if isinstance(content, str) else None,
            tuple(dict(call) for call in calls if isinstance(call, Mapping)),
        )
    if isinstance(raw, str):
        return raw, ()
    content = getattr(raw, "response_content", getattr(raw, "content", None))
    calls = getattr(raw, "response_tool_calls", getattr(raw, "tool_calls", ())) or ()
    return (
        content if isinstance(content, str) else None,
        tuple(dict(call) for call in calls if isinstance(call, Mapping)),
    )


def _call_caller_sync(
    caller: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int | None = None,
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
        accepts_max = False
        if max_tokens is not None:
            try:
                params = inspect.signature(caller).parameters
                accepts_max = "max_tokens" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_max = False
        try:
            raw = caller(messages, max_tokens=max_tokens) if accepts_max else caller(messages)
        except TypeError:
            if accepts_max:
                raise
            raw = caller(_canonical_text(list(messages)))
    else:
        raise TypeError("continuation caller must be callable or expose complete()")
    if inspect.isawaitable(raw):
        raw = _run_awaitable(raw)
    return raw


class DecisionPointContinuationRunner:
    """Generate exactly one continuation turn from redacted prefix messages per instance."""

    def __init__(
        self,
        caller: Any = None,
        *,
        llm: Any = None,
        evaluated_model: str | None = None,
        model: str | None = None,
        ledger: Any = None,
        max_budget_usd: float = 10.0,
        pricing: Mapping[str, Any] | None = None,
        max_tokens: int = 2048,
        offline: bool | None = None,
        cassette_store: Any = None,
        gateway_client: Any = None,
        gateway_config: Any = None,
        redactor: SecretRedactor | None = None,
        concurrency: int = 1,
        system_appendix: str | None = None,
        old_system_segment: str | None = None,
    ) -> None:
        self._caller = caller if caller is not None else llm
        self._evaluated_model = evaluated_model or model
        self._ledger = ledger
        self._max_budget_usd = max_budget_usd
        self._pricing = dict(pricing) if pricing is not None else None
        self._max_tokens = int(max_tokens)
        self._offline = offline
        self._cassette_store = cassette_store
        self._gateway_client = gateway_client
        self._gateway_config = gateway_config
        self._redactor = redactor or SecretRedactor()
        self._concurrency = _validate_concurrency(concurrency)
        self._system_appendix = system_appendix
        self._old_system_segment = old_system_segment

    def _resolve(self) -> tuple[Any, bool, str]:
        caller = self._caller
        offline = self._offline
        if caller is None and self._gateway_client is not None:
            caller = self._gateway_client
        if caller is None and (
            self._cassette_store is not None or self._gateway_config is not None
        ):
            from agent_eval_workbench.datasets.decision_point_mining import (
                make_cassette_store_responder,
            )
            from agent_eval_workbench.gateway.client import GatewayConfig, GatewayLLMClient

            responder = (
                make_cassette_store_responder(self._cassette_store)
                if self._cassette_store is not None
                else None
            )
            config = self._gateway_config
            if config is None:
                config = GatewayConfig(
                    offline=True if offline is None else bool(offline),
                    cassette_responder=responder,
                )
            else:
                if not isinstance(config, GatewayConfig):
                    config = GatewayConfig(**dict(config))
                if responder is not None and config.cassette_responder is None:
                    config = config.model_copy(update={"cassette_responder": responder})
                if responder is not None and offline is None:
                    config = config.model_copy(update={"offline": True})
            caller = GatewayLLMClient(config)
        if caller is None:
            raise ValueError("DecisionPointContinuationRunner requires a model caller")
        if offline is None:
            offline = bool(getattr(getattr(caller, "config", None), "offline", False))
        model_name = (
            self._evaluated_model
            or getattr(getattr(caller, "config", None), "model", None)
            or getattr(caller, "model", None)
            or getattr(caller, "model_name", None)
            or "evaluated-model"
        )
        return caller, bool(offline), str(model_name)

    def run_instance(
        self,
        instance: DecisionPointInstance,
        *,
        model: str | None = None,
        ledger: Any = None,
        cancel_event: threading.Event | None = None,
    ) -> ContinuationResult:
        from agent_eval_workbench.datasets.decision_point import MiningBudgetLedger
        from agent_eval_workbench.datasets.decision_point_mining import _extract_content_and_cost

        caller, offline, default_model = self._resolve()
        active_ledger = ledger if ledger is not None else self._ledger
        if active_ledger is None:
            active_ledger = MiningBudgetLedger(self._max_budget_usd)
        base_messages = _prefix_messages_full(instance, self._redactor)
        if self._system_appendix is not None:
            from agent_eval_workbench.evaluation.decision_point_appendix import (
                apply_system_appendix,
                window_messages_preserving_appendix,
            )

            injected, appendix_indices = apply_system_appendix(
                base_messages,
                self._redactor.redact_text(self._system_appendix),
                old_target_text=(
                    self._redactor.redact_text(self._old_system_segment)
                    if self._old_system_segment is not None
                    else None
                ),
            )
            messages = window_messages_preserving_appendix(
                injected,
                appendix_indices,
                max_chars=_MAX_CONTINUATION_WIRE_CHARS,
            )
        else:
            messages = _window_wire_messages(base_messages)
        wire_max_tokens: int | None = None
        if offline or self._pricing is None:
            upper_bound = 0.0
        else:
            from agent_eval_workbench.evaluation.decision_point_rollout import (
                estimate_wire_upper_bound_usd,
            )

            resolved_max = int(self._pricing.get("max_output_tokens", self._max_tokens))
            upper_bound = estimate_wire_upper_bound_usd(
                active_ledger,
                messages,
                max_tokens=resolved_max,
                pricing=self._pricing,
                offline=False,
            )
            wire_max_tokens = resolved_max
        if cancel_event is not None:
            token = active_ledger.reserve_or_wait(upper_bound, cancel_event)
        else:
            token = active_ledger.reserve(upper_bound)
        if cancel_event is not None and cancel_event.is_set():
            active_ledger.release(token)
            _raise_if_cancelled(cancel_event)
        from agent_eval_workbench.evaluation.decision_point_appendix import (
            extract_usage,
            notify_call_context,
        )

        notify_call_context(
            caller, role="continuation", instance_id=instance.instance_id, turn_index=1
        )
        try:
            raw = _call_caller_sync(caller, messages, max_tokens=wire_max_tokens)
        except BaseException:
            try:
                active_ledger.settle(token, 0.0 if offline else None)
            except BaseException:
                pass
            raise
        _content, actual_cost = _extract_content_and_cost(
            raw, offline=offline, pricing=self._pricing
        )
        settled_cost = active_ledger.settle(token, actual_cost)
        if not offline and self._pricing is not None and settled_cost is None:
            from agent_eval_workbench.datasets.decision_point import BudgetExceededError

            raise BudgetExceededError("budget_unknown_cost: continuation response cost missing")
        content, tool_calls = _response_fields(raw)
        redacted_content = self._redactor.redact_text(content) if content is not None else None
        redacted_calls = tuple(dict(self._redactor.redact_obj(dict(call))) for call in tool_calls)
        cost = actual_cost if isinstance(actual_cost, (int, float)) else None
        captured_usage = extract_usage(raw)
        return ContinuationResult(
            instance_id=instance.instance_id,
            evaluated_model=model or default_model,
            response_content=redacted_content,
            response_tool_calls=redacted_calls,
            cost_usd=float(cost) if cost is not None and cost == cost else None,
            usage=captured_usage,
            turn_usages=(captured_usage,),
        )

    def run(
        self,
        target: Any,
        *,
        model: str | None = None,
        ledger: Any = None,
        concurrency: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        instances = None
        if isinstance(target, Mapping):
            instances = target.get("instances")
            if instances is None and "instance_id" in target:
                from agent_eval_workbench.schemas.decision_point import DecisionPointInstance

                instance = DecisionPointInstance.model_validate(dict(target))
                return self.run_instance(instance, model=model, ledger=ledger)
        elif getattr(target, "instances", None) is not None:
            instances = target.instances
        elif getattr(target, "instance_id", None) is not None:
            return self.run_instance(target, model=model, ledger=ledger)
        if instances is None:
            raise TypeError("run requires a DecisionPointInstance or benchmark with instances")
        workers = self._concurrency if concurrency is None else _validate_concurrency(concurrency)
        if workers > 1 and len(instances) > 1:
            return run_parallel_tasks(
                list(instances),
                lambda item, event: self.run_instance(
                    item, model=model, ledger=ledger, cancel_event=event
                ),
                concurrency=workers,
                cancel_event=cancel_event,
            )
        return [
            self.run_instance(item, model=model, ledger=ledger, cancel_event=cancel_event)
            for item in instances
        ]

    generate = run_instance
    complete = run_instance
    run_benchmark = run


def active_runner_evaluated_model(runner: Any) -> str | None:
    if runner is None:
        return None
    value = getattr(runner, "_evaluated_model", None)
    if isinstance(value, str) and value:
        return value
    try:
        _caller, _offline, model_name = runner._resolve()  # type: ignore[attr-defined]
        return model_name
    except (AttributeError, ValueError):
        return None


def _coerce_continuation(value: Any) -> dict[str, Any]:
    if value is None:
        return {"response_content": None, "response_tool_calls": (), "evaluated_model": None}
    if hasattr(value, "model_dump") and not isinstance(value, Mapping):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        content = value.get("response_content", value.get("content"))
        calls = value.get("response_tool_calls", value.get("tool_calls")) or ()
        return {
            "instance_id": value.get("instance_id"),
            "response_content": content if isinstance(content, str) else None,
            "response_tool_calls": tuple(dict(call) for call in calls if isinstance(call, Mapping)),
            "evaluated_model": value.get("evaluated_model", value.get("model")),
            "cost_usd": value.get("cost_usd"),
            "rollout_turns": value.get("rollout_turns"),
        }
    if isinstance(value, str):
        return {
            "response_content": value,
            "response_tool_calls": (),
            "evaluated_model": None,
            "cost_usd": None,
            "rollout_turns": None,
        }
    content = getattr(value, "response_content", getattr(value, "content", None))
    calls = getattr(value, "response_tool_calls", getattr(value, "tool_calls", ())) or ()
    return {
        "instance_id": getattr(value, "instance_id", None),
        "response_content": content if isinstance(content, str) else None,
        "response_tool_calls": tuple(dict(call) for call in calls if isinstance(call, Mapping)),
        "evaluated_model": getattr(value, "evaluated_model", getattr(value, "model", None)),
        "cost_usd": getattr(value, "cost_usd", None),
        "rollout_turns": getattr(value, "rollout_turns", None),
    }


def _continuations_by_id(continuations: Any, benchmark: Any) -> dict[str, Any]:
    if continuations is not None and (
        hasattr(continuations, "run_instance") or hasattr(continuations, "run")
    ):
        continuations = continuations.run(benchmark)
    if continuations is None:
        return {}
    if isinstance(continuations, Mapping):
        if "continuations" in continuations and not any(
            key in continuations for key in ("response_content", "content", "instance_id")
        ):
            return _continuations_by_id(continuations["continuations"], benchmark)
        return dict(continuations)
    if isinstance(continuations, (list, tuple)):
        mapped: dict[str, Any] = {}
        for index, item in enumerate(continuations):
            coerced = _coerce_continuation(item)
            instance_id = coerced.get("instance_id")
            if not isinstance(instance_id, str) and index < len(benchmark.instances):
                instance_id = benchmark.instances[index].instance_id
            if isinstance(instance_id, str):
                mapped[instance_id] = item
        return mapped
    coerced = _coerce_continuation(continuations)
    if isinstance(coerced.get("instance_id"), str):
        return {coerced["instance_id"]: continuations}
    if len(benchmark.instances) == 1:
        return {benchmark.instances[0].instance_id: continuations}
    return {}
