"""Deterministic HMAC-driven chaos injection for sandbox tool calls."""

from __future__ import annotations

import copy
import hashlib
import hmac
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_eval_workbench.schemas.primitives import canonical_json


class FaultType(StrEnum):
    """Supported infrastructure fault classes."""

    TIMEOUT = "timeout"
    HTTP_503 = "http_503"
    CORRUPTED_PAYLOAD = "corrupted_payload"
    RATE_LIMIT_429 = "rate_limit_429"


FaultPhase = Literal["before", "after"]
CommitStatus = Literal["not_committed", "committed"]


class ChaosCase(BaseModel):
    """A deterministic fault rule scoped by tool/task/phase/attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fault_type: FaultType
    tool_name: str | None = None
    phase: FaultPhase = "before"
    task_id: str | None = None
    attempt: int | None = Field(default=None, ge=1)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)


class FaultInjectionEvent(BaseModel):
    """Record of one injected fault, including commit state for after-call faults."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    task_id: str
    step_index: int
    tool_name: str
    attempt: int
    phase: FaultPhase
    fault_type: FaultType
    commit_status: CommitStatus
    http_status: int | None = None
    retryable: bool = False
    message: str
    corrupted_payload: Any = None


class _InjectorHook:
    """Shared injector reference for concrete before/after hook adapters."""

    def __init__(self, injector: DeterministicFaultInjector) -> None:
        self._injector = injector


class BeforeToolCallHook(_InjectorHook):
    """Callable adapter invoking the injector before a sandbox tool executes."""

    def __call__(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        *,
        attempt: int | None = None,
    ) -> FaultInjectionEvent | None:
        return self._injector.before_tool_call(task_id, step_index, tool_name, attempt=attempt)


class AfterToolCallHook(_InjectorHook):
    """Callable adapter invoking the injector after a sandbox tool executes or commits."""

    def __call__(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        result: Any = None,
        *,
        attempt: int | None = None,
    ) -> FaultInjectionEvent | None:
        return self._injector.after_tool_call(
            task_id, step_index, tool_name, result=result, attempt=attempt
        )


def _http_status(fault: FaultType) -> int | None:
    if fault is FaultType.HTTP_503:
        return 503
    if fault is FaultType.RATE_LIMIT_429:
        return 429
    return None


def _retryable(fault: FaultType) -> bool:
    return fault is not FaultType.CORRUPTED_PAYLOAD


def _message(fault: FaultType, tool_name: str, attempt: int, phase: FaultPhase) -> str:
    if fault is FaultType.TIMEOUT:
        return f"injected timeout for {tool_name} attempt {attempt} ({phase})"
    if fault is FaultType.HTTP_503:
        return f"injected HTTP 503 for {tool_name} attempt {attempt} ({phase})"
    if fault is FaultType.RATE_LIMIT_429:
        return f"injected HTTP 429 for {tool_name} attempt {attempt} ({phase})"
    if phase == "after":
        return f"injected corrupted payload after commit for {tool_name} attempt {attempt}"
    return f"injected corrupted payload for {tool_name} attempt {attempt}"


def _corrupt_value(value: Any, selector: int) -> Any:
    if isinstance(value, Mapping):
        corrupted = {key: copy.deepcopy(item) for key, item in value.items()}
        if corrupted:
            keys = sorted(corrupted, key=str)
            target = keys[selector % len(keys)]
            original = corrupted[target]
            if isinstance(original, str):
                corrupted[target] = original[: len(original) // 2] + "~corrupted"
            elif isinstance(original, Mapping):
                corrupted[target] = {"truncated": True, "keys": len(original)}
            elif isinstance(original, list):
                corrupted[target] = original[: max(len(original) // 2, 0)]
            else:
                corrupted[target] = "corrupted"
            return corrupted
        return {"__corrupted__": True, "selector": selector}
    if isinstance(value, list):
        if not value:
            return ["__corrupted__", selector]
        corrupted_list = copy.deepcopy(value)
        corrupted_list.pop(selector % len(corrupted_list))
        return corrupted_list
    if isinstance(value, str):
        if len(value) <= 1:
            return value + "~corrupted"
        return value[: len(value) // 2] + "~corrupted"
    if isinstance(value, tuple):
        return _corrupt_value(list(value), selector)
    if value is None:
        return "~corrupted"
    return None


class DeterministicFaultInjector:
    """Reproducible fault decisions driven by HMAC-SHA256 over call coordinates."""

    def __init__(
        self,
        seed: str | bytes,
        *,
        chaos_cases: Sequence[ChaosCase] = (),
        fault_probability: float = 0.0,
        default_fault_type: FaultType = FaultType.HTTP_503,
        default_phase: FaultPhase = "before",
    ) -> None:
        if not 0.0 <= fault_probability <= 1.0:
            raise ValueError("fault_probability must be within [0.0, 1.0]")
        self._seed = seed.encode() if isinstance(seed, str) else bytes(seed)
        self._chaos_cases = tuple(chaos_cases)
        self._fault_probability = fault_probability
        self._default_fault_type = FaultType(default_fault_type)
        self._default_phase = default_phase
        self._attempt_counts: dict[str, int] = {}
        self._pending_after: dict[str, int] = {}
        self._events: list[FaultInjectionEvent] = []

    @property
    def events(self) -> tuple[FaultInjectionEvent, ...]:
        return tuple(self._events)

    @property
    def before_hook(self) -> BeforeToolCallHook:
        return BeforeToolCallHook(self)

    @property
    def after_hook(self) -> AfterToolCallHook:
        return AfterToolCallHook(self)

    def _unit_interval(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        attempt: int,
    ) -> float:
        message = f"{task_id}:{step_index}:{tool_name}:{attempt}".encode()
        digest = hmac.new(self._seed, message, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    @staticmethod
    def _call_key(task_id: str, step_index: int, tool_name: str) -> str:
        return f"{task_id}:{step_index}:{tool_name}"

    def _allocate_attempt(self, call_key: str) -> int:
        attempt = self._attempt_counts.get(call_key, 0) + 1
        self._attempt_counts[call_key] = attempt
        return attempt

    def _select_fault(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        attempt: int,
        phase: FaultPhase,
    ) -> FaultType | None:
        unit = self._unit_interval(task_id, step_index, tool_name, attempt)
        for case in self._chaos_cases:
            if case.phase != phase:
                continue
            if case.tool_name is not None and case.tool_name != tool_name:
                continue
            if case.task_id is not None and case.task_id != task_id:
                continue
            if case.attempt is not None and case.attempt != attempt:
                continue
            if unit < case.probability:
                return case.fault_type
        if phase == self._default_phase and unit < self._fault_probability:
            return self._default_fault_type
        return None

    def _record(
        self,
        *,
        task_id: str,
        step_index: int,
        tool_name: str,
        attempt: int,
        phase: FaultPhase,
        fault: FaultType,
        corrupted_payload: Any = None,
    ) -> FaultInjectionEvent:
        event = FaultInjectionEvent(
            task_id=task_id,
            step_index=step_index,
            tool_name=tool_name,
            attempt=attempt,
            phase=phase,
            fault_type=fault,
            commit_status="committed" if phase == "after" else "not_committed",
            http_status=_http_status(fault),
            retryable=_retryable(fault),
            message=_message(fault, tool_name, attempt, phase),
            corrupted_payload=corrupted_payload,
        )
        self._events.append(event)
        return event

    def before_tool_call(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        *,
        attempt: int | None = None,
    ) -> FaultInjectionEvent | None:
        call_key = self._call_key(task_id, step_index, tool_name)
        if attempt is None:
            resolved_attempt = self._allocate_attempt(call_key)
            self._pending_after[call_key] = resolved_attempt
        else:
            resolved_attempt = attempt
        fault = self._select_fault(task_id, step_index, tool_name, resolved_attempt, "before")
        if fault is None:
            return None
        return self._record(
            task_id=task_id,
            step_index=step_index,
            tool_name=tool_name,
            attempt=resolved_attempt,
            phase="before",
            fault=fault,
        )

    def after_tool_call(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        result: Any = None,
        *,
        attempt: int | None = None,
    ) -> FaultInjectionEvent | None:
        call_key = self._call_key(task_id, step_index, tool_name)
        if attempt is None:
            pending = self._pending_after.pop(call_key, None)
            resolved_attempt = pending if pending is not None else self._allocate_attempt(call_key)
        else:
            resolved_attempt = attempt
        fault = self._select_fault(task_id, step_index, tool_name, resolved_attempt, "after")
        if fault is None:
            return None
        corrupted: Any = None
        if fault is FaultType.CORRUPTED_PAYLOAD:
            selector_digest = hmac.new(
                self._seed,
                f"{task_id}:{step_index}:{tool_name}:{resolved_attempt}:after".encode(),
                hashlib.sha256,
            ).digest()
            selector = int.from_bytes(selector_digest[:8], "big")
            corrupted = _corrupt_value(result, selector)
        return self._record(
            task_id=task_id,
            step_index=step_index,
            tool_name=tool_name,
            attempt=resolved_attempt,
            phase="after",
            fault=fault,
            corrupted_payload=corrupted,
        )

    def snapshot_cursor(self) -> dict[str, Any]:
        """Serialize injector counters and event position for checkpoint replay."""
        return {
            "attempt_counts": dict(sorted(self._attempt_counts.items())),
            "pending_after": dict(sorted(self._pending_after.items())),
            "event_count": len(self._events),
        }

    def restore_cursor(self, cursor: Mapping[str, Any]) -> None:
        """Restore injector reproducibility state from a prior snapshot cursor."""
        attempt_counts = cursor.get("attempt_counts", {})
        pending_after = cursor.get("pending_after", {})
        event_count = cursor.get("event_count")
        if not isinstance(attempt_counts, Mapping) or not isinstance(pending_after, Mapping):
            raise ValueError("invalid fault injector cursor mappings")
        if not isinstance(event_count, int) or event_count < 0 or event_count > len(self._events):
            raise ValueError("invalid fault injector cursor event_count")
        restored_counts: dict[str, int] = {}
        for key, value in attempt_counts.items():
            if not isinstance(key, str) or not isinstance(value, int) or value < 0:
                raise ValueError("invalid attempt count in cursor")
            restored_counts[key] = value
        restored_pending: dict[str, int] = {}
        for key, value in pending_after.items():
            if not isinstance(key, str) or not isinstance(value, int) or value < 0:
                raise ValueError("invalid pending after entry in cursor")
            restored_pending[key] = value
        self._attempt_counts = restored_counts
        self._pending_after = restored_pending
        del self._events[event_count:]

    def cursor_json(self) -> str:
        """Return canonical JSON text for the current cursor."""
        return canonical_json(self.snapshot_cursor())
