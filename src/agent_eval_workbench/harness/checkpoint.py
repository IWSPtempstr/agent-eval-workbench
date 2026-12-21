"""Tamper-evident checkpoints, stores, and concurrency/halt primitives."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from agent_eval_workbench.harness.spec import RuntimePolicySpec
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json, content_id
from agent_eval_workbench.security import SecretLeakError, SecretRedactor

_PREFIX = "checkpoint_"
_STATUSES = (
    "max_steps_exceeded",
    "wall_time_exceeded",
    "cost_budget_exceeded",
    "loop_stall_halted",
    "guardrail_halted",
)
_BUDGET_KEYS = ("spent_usd", "reserved_usd", "max_budget_usd")
_CIRCUIT_KEYS = (
    "step_count",
    "elapsed_wall_time_s",
    "last_tool_signature",
    "consecutive_repeat_count",
)


class CheckpointError(RuntimeError): ...


class CheckpointIntegrityError(CheckpointError, ValueError): ...


class CheckpointNotFoundError(CheckpointError, KeyError): ...


class BudgetExceededError(RuntimeError): ...


class CircuitBreakerTrippedError(RuntimeError):
    def __init__(self, status: str, reason: str | None = None) -> None:
        super().__init__(reason or status)
        self.status, self.reason = status, reason


def _num(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be non-negative")
    return float(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(_jsonable(value)).encode()).hexdigest()


class StepCheckpoint(StrictImmutableModel):
    checkpoint_ref: str = Field(min_length=1)
    step_index: int = Field(ge=0)
    trace_id: str = Field(min_length=1)
    harness_spec_sha256: str = ""
    db_state: Any = None
    db_state_hash: str = ""
    context_state: Any
    memory_state: Any
    artifact_state: Any
    idempotency_state: Any
    fault_cursor: Any
    simulator_state: Any = None
    budget_state: Any
    circuit_breaker_state: Any
    rng_seed: int = 0
    sampling_params: Any = Field(default_factory=dict)
    pending_tool_calls: Any = Field(default_factory=list)
    checkpoint_sha256: str = ""

    @model_validator(mode="after")
    def _validate_integrity(self) -> StepCheckpoint:
        if not self.db_state_hash:
            object.__setattr__(self, "db_state_hash", _sha256(self.db_state))
        if self.db_state_hash != _sha256(self.db_state):
            raise ValueError("db_state_hash does not match db_state")
        if not self.checkpoint_sha256:
            object.__setattr__(self, "checkpoint_sha256", self.compute_checkpoint_sha256())
        if self.checkpoint_sha256 != self.compute_checkpoint_sha256():
            raise ValueError("checkpoint_sha256 does not match checkpoint payload")
        return self

    def compute_checkpoint_sha256(self) -> str:
        return content_id(self.model_dump(mode="json", exclude={"checkpoint_sha256"}))


class CheckpointStore:
    def __init__(self, directory=None, *, redactor=None):
        self._directory = Path(directory) if directory is not None else None
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)
        self._redactor = redactor or SecretRedactor()
        self._checkpoints: dict[str, dict[str, Any]] = {}

    def _path(self, ref: str) -> Path:
        assert self._directory is not None
        digest = hashlib.sha256(ref.encode()).hexdigest()
        return self._directory / f"{_PREFIX}{digest}.json"

    def put(self, checkpoint: StepCheckpoint, *, overwrite: bool = True) -> str:
        if not isinstance(checkpoint, StepCheckpoint):
            raise TypeError("checkpoint must be a StepCheckpoint")
        if type(overwrite) is not bool:
            raise TypeError("overwrite must be a bool")
        raw = checkpoint.model_dump(mode="json")
        data = self._redactor.redact_obj(raw)
        try:
            self._redactor.assert_no_secrets(canonical_json(data), context="checkpoint")
        except SecretLeakError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        if data != raw:
            fields = dict(data)
            fields.pop("checkpoint_sha256", None)
            fields["db_state_hash"] = _sha256(fields.get("db_state"))
            fields["checkpoint_sha256"] = content_id(_jsonable(fields))
            try:
                checkpoint = StepCheckpoint.model_validate(fields)
            except Exception as exc:
                raise CheckpointIntegrityError(f"invalid redacted checkpoint: {exc}") from exc
        payload = checkpoint.model_dump(mode="json")
        if not overwrite:
            existing = self._read_existing(checkpoint.checkpoint_ref)
            if existing is not None and canonical_json(existing) != canonical_json(payload):
                raise CheckpointIntegrityError(
                    "refusing to overwrite checkpoint with different content: "
                    f"{checkpoint.checkpoint_ref!r}"
                )
        self._checkpoints[checkpoint.checkpoint_ref] = copy.deepcopy(payload)
        if self._directory is not None:
            self._path(checkpoint.checkpoint_ref).write_text(canonical_json(payload))
        return checkpoint.checkpoint_ref

    def _read_existing(self, ref: str) -> Any:
        if self._directory is not None:
            path = self._path(ref)
            if not path.is_file():
                return None
            try:
                return json.loads(path.read_text())
            except Exception:
                return {"__unreadable__": ref}
        stored = self._checkpoints.get(ref)
        return copy.deepcopy(stored) if stored is not None else None

    def get(self, ref: str) -> StepCheckpoint:
        if not isinstance(ref, str) or not ref:
            raise ValueError("checkpoint_ref must be a non-empty string")
        if self._directory is not None:
            path = self._path(ref)
            if not path.is_file():
                raise CheckpointNotFoundError(ref)
            try:
                raw = json.loads(path.read_text())
                if not isinstance(raw, Mapping):
                    raise ValueError("checkpoint root must be an object")
                self._redactor.assert_no_secrets(canonical_json(raw), context="checkpoint file")
                model = StepCheckpoint.model_validate(dict(raw))
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointIntegrityError(f"tampered checkpoint {ref!r}: {exc}") from exc
        else:
            if ref not in self._checkpoints:
                raise CheckpointNotFoundError(ref)
            try:
                model = StepCheckpoint.model_validate(copy.deepcopy(self._checkpoints[ref]))
            except Exception as exc:
                raise CheckpointIntegrityError(f"tampered checkpoint {ref!r}: {exc}") from exc
        if model.checkpoint_ref != ref:
            raise CheckpointIntegrityError("checkpoint_ref does not match storage key")
        return model

    def __contains__(self, ref: object) -> bool:
        if not isinstance(ref, str) or not ref:
            return False
        if self._directory is not None:
            return self._path(ref).is_file()
        return ref in self._checkpoints

    has = exists = contains = __contains__


class ConcurrentBudgetGuard:
    """Concurrency-safe reservation guard that never exceeds max_agent_cost_usd."""

    def __init__(self, max_agent_cost_usd=1.0):
        if isinstance(max_agent_cost_usd, RuntimePolicySpec):
            max_agent_cost_usd = max_agent_cost_usd.max_agent_cost_usd
        self._max = _num(max_agent_cost_usd, "max_agent_cost_usd")
        if self._max <= 0:
            raise ValueError("max_agent_cost_usd must be positive")
        self._spent = self._reserved = 0.0
        self._counter = 0
        self._reservations: dict[str, float] = {}
        self._lock = threading.RLock()

    max_budget_usd = property(lambda self: self._max)
    max_agent_cost_usd = max_budget_usd
    spent_usd = property(lambda self: self._spent)
    reserved_usd = property(lambda self: self._reserved)
    available_usd = property(lambda self: self._max - self._spent - self._reserved)

    async def reserve(self, estimated_usd: float) -> str:
        estimate = _num(estimated_usd, "estimated_usd")
        with self._lock:
            if self._spent + self._reserved + estimate > self._max:
                raise BudgetExceededError("reservation exceeds remaining budget")
            self._counter += 1
            while (rid := f"res-{self._counter:06d}") in self._reservations:
                self._counter += 1
            self._reservations[rid] = estimate
            self._reserved += estimate
        return rid

    async def settle(self, reservation_id: str, actual_usd: float) -> None:
        actual = _num(actual_usd, "actual_usd")
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"unknown reservation_id: {reservation_id}")
            outstanding = self._reserved - self._reservations[reservation_id]
            if self._spent + outstanding + actual > self._max:
                raise BudgetExceededError("settled spend would exceed max_agent_cost_usd")
            self._reservations.pop(reservation_id)
            self._reserved = sum(self._reservations.values())
            self._spent += actual
        return None

    async def release(self, reservation_id: str) -> None:
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"unknown reservation_id: {reservation_id}")
            self._reservations.pop(reservation_id)
            self._reserved = sum(self._reservations.values())
        return None

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "spent_usd": self._spent,
                "reserved_usd": self._reserved,
                "max_budget_usd": self._max,
                "reservations": dict(self._reservations),
                "counter": self._counter,
            }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or not set(_BUDGET_KEYS) <= set(state):
            raise ValueError("invalid budget state")
        spent = _num(state["spent_usd"], "spent_usd")
        reserved = _num(state["reserved_usd"], "reserved_usd")
        maximum = _num(state["max_budget_usd"], "max_budget_usd")
        if not math.isclose(maximum, self._max, abs_tol=1e-9):
            raise ValueError("budget state max_budget_usd does not match guard")
        if spent + reserved > maximum + 1e-9:
            raise ValueError("budget state is internally inconsistent")
        raw = state.get("reservations")
        if not isinstance(raw, Mapping):
            raise ValueError("invalid budget state reservations")
        reservations = {str(k): _num(v, "reservation") for k, v in raw.items()}
        if not math.isclose(sum(reservations.values()), reserved, rel_tol=0, abs_tol=1e-9):
            raise ValueError("budget state reservations do not match reserved_usd")
        raw_cnt = state.get("counter", 0)
        if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt < 0:
            raise ValueError("invalid budget state counter")
        with self._lock:
            self._spent, self._reserved, self._reservations = spent, reserved, reservations
            self._counter = raw_cnt


class CircuitBreaker:
    def __init__(
        self,
        policy=None,
        *,
        max_steps=None,
        max_wall_time_s=None,
        max_agent_cost_usd=None,
        loop_stall_threshold=None,
    ):
        base = policy if isinstance(policy, RuntimePolicySpec) else RuntimePolicySpec()
        self.max_steps = base.max_steps if max_steps is None else max_steps
        self.max_wall_time_s = base.max_wall_time_s if max_wall_time_s is None else max_wall_time_s
        self.max_agent_cost_usd = (
            base.max_agent_cost_usd if max_agent_cost_usd is None else max_agent_cost_usd
        )
        self.loop_stall_threshold = (
            base.loop_stall_threshold if loop_stall_threshold is None else loop_stall_threshold
        )
        self._step_count = self._repeat_count = 0
        self._elapsed = 0.0
        self._last_signature = self._tripped = self._reason = None

    step_count = property(lambda self: self._step_count)
    elapsed_wall_time_s = property(lambda self: self._elapsed)
    last_tool_signature = property(lambda self: self._last_signature)
    consecutive_repeat_count = property(lambda self: self._repeat_count)
    tripped_status = property(lambda self: self._tripped)
    tripped = property(lambda self: self._tripped is not None)

    def trip(self, status: str, reason: str | None = None) -> str:
        if status not in _STATUSES:
            raise ValueError(f"invalid circuit breaker status: {status}")
        if self._tripped is None:
            self._tripped, self._reason = status, reason
        return self._tripped

    def trip_guardrail(self, reason: str | None = None) -> str:
        return self.trip("guardrail_halted", reason)

    def record_step(self) -> int:
        self._step_count += 1
        return self._step_count

    def check_step_limit(self) -> str | None:
        if self._tripped is None and self._step_count >= self.max_steps:
            self.trip("max_steps_exceeded", f"step limit {self.max_steps}")
        return self._tripped

    def update_elapsed(self, elapsed_s: float) -> str | None:
        self._elapsed = max(self._elapsed, _num(elapsed_s, "elapsed_s"))
        if self._tripped is None and self._elapsed >= self.max_wall_time_s:
            self.trip("wall_time_exceeded", f"wall limit {self.max_wall_time_s}")
        return self._tripped

    def record_elapsed(self, delta_s: float) -> str | None:
        return self.update_elapsed(self._elapsed + _num(delta_s, "delta_s"))

    def check_wall_time(self) -> str | None:
        return self.update_elapsed(self._elapsed)

    def check_cost(self, spent_usd: float, estimated_usd: float = 0.0) -> str | None:
        spent = _num(spent_usd, "spent_usd")
        estimated = _num(estimated_usd, "estimated_usd")
        limit = self.max_agent_cost_usd
        if self._tripped is None and (spent + estimated > limit + 1e-12 or spent > limit):
            self.trip("cost_budget_exceeded", f"cost limit {limit}")
        return self._tripped

    def record_tool_call(
        self, tool_name: str, arguments: Mapping[str, Any] | None = None
    ) -> str | None:
        signature = f"{tool_name}:{canonical_json(dict(arguments or {}))}"
        if signature == self._last_signature:
            self._repeat_count += 1
        else:
            self._last_signature, self._repeat_count = signature, 1
        if self._tripped is None and self._repeat_count >= self.loop_stall_threshold:
            self.trip("loop_stall_halted", f"repeat {self._repeat_count}")
        return self._tripped

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "step_count": self._step_count,
            "elapsed_wall_time_s": self._elapsed,
            "last_tool_signature": self._last_signature,
            "consecutive_repeat_count": self._repeat_count,
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or any(key not in state for key in _CIRCUIT_KEYS):
            raise ValueError("invalid circuit breaker state")
        self._step_count = state["step_count"]
        self._repeat_count = state["consecutive_repeat_count"]
        self._last_signature = state["last_tool_signature"]
        self._elapsed = _num(state["elapsed_wall_time_s"], "elapsed_wall_time_s")
        self._tripped = self._reason = None


class RuntimeHooks:
    _EVENTS = ("on_step_start", "on_step_end", "on_circuit_break", "on_checkpoint_saved")

    def __init__(self, **callbacks: Any) -> None:
        self._listeners: dict[str, list[Callable[[dict[str, Any]], Any]]] = {
            key: [] for key in self._EVENTS
        }
        for event, callback in callbacks.items():
            if callback is not None:
                self.register(event, callback)

    def __getattr__(self, name):
        if name in self._EVENTS:
            return lambda callback: self.register(name, callback)
        raise AttributeError(name)

    def register(self, event: str, callback: Callable[[dict[str, Any]], Any]) -> None:
        name = event if event.startswith("on_") else f"on_{event}"
        if name not in self._listeners or not callable(callback):
            raise ValueError("invalid runtime hook event or callback")
        self._listeners[name].append(callback)

    def emit(self, event: str, payload: Mapping[str, Any]) -> None:
        name = event if event.startswith("on_") else f"on_{event}"
        if name not in self._listeners:
            raise ValueError(f"unknown runtime hook event: {event}")
        data = copy.deepcopy(dict(payload))
        assigned = self.__dict__.get(name)
        if callable(assigned):
            assigned(data)
        for callback in list(self._listeners[name]):
            callback(data)
