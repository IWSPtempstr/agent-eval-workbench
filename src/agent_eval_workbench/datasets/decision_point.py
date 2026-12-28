"""Decision-point mining core: budget ledger, source guards, corpus and prefix helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import stat
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent_eval_workbench.datasets.decision_point_behavior_miner import BehaviorMiner
    from agent_eval_workbench.datasets.decision_point_mining import (
        PROMPT_TEMPLATE_HASHES,
        AnchorTrialFeedback,
        AnchorTrialFeedbackResult,
        make_cassette_store_responder,
        probe_corpus_schema,
    )

from agent_eval_workbench.schemas.decision_point import (
    BehaviorFrame,
    DecisionPointPrefixMessage,
    InputSource,
    compute_content_sha256,
)
from agent_eval_workbench.security import SecretRedactor

FileFingerprint = tuple[int, int, int, int, str]


class BudgetExceededError(RuntimeError):
    """Raised when a dispatch estimate or reservation is rejected before dispatch."""


class BudgetOvershootError(RuntimeError):
    """Raised after settlement when actual spend exceeds the hard budget."""


class SourceMutationError(RuntimeError):
    """Raised when an input file changes during a mining run."""


def _valid_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0.0


_RESERVATION_QUANTUM = Decimal("0.00000001")


class _UsdDecimal(Decimal):
    """Exact Decimal USD value that also compares cleanly with float/pytest.approx."""

    def __new__(cls, value: Any) -> _UsdDecimal:
        if isinstance(value, Decimal):
            return super().__new__(cls, value)
        return super().__new__(cls, str(value))

    def __float__(self) -> float:
        return float(Decimal.__float__(self))

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, float):
            return float(self) - other
        return super().__sub__(other)

    def __rsub__(self, other: Any) -> Any:
        if isinstance(other, float):
            return other - float(self)
        return super().__rsub__(other)

    def __add__(self, other: Any) -> Any:
        if isinstance(other, float):
            return float(self) + other
        return super().__add__(other)

    def __radd__(self, other: Any) -> Any:
        if isinstance(other, float):
            return other + float(self)
        return super().__radd__(other)


@dataclass(frozen=True)
class ReservationToken:
    """Opaque unique handle identifying one active budget reservation."""

    token_id: int


def _to_decimal(value: Any, *, label: str = "amount") -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be a finite non-negative number")
    if isinstance(value, Decimal):
        number = value
    else:
        try:
            number = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError(f"{label} must be a finite non-negative number") from exc
    if not number.is_finite() or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def _decimal_or_none(value: Any) -> Decimal | None:
    try:
        return _to_decimal(value)
    except (ValueError, InvalidOperation, TypeError):
        return None


def _reservation_amount(value: Any) -> Decimal:
    amount = _to_decimal(value, label="reservation amount")
    return amount.quantize(_RESERVATION_QUANTUM, rounding=ROUND_CEILING)


class MiningBudgetLedger:
    """Thread-safe hard budget ledger with atomic reservation and fail-closed settlement."""

    def __init__(self, max_budget_usd: float) -> None:
        try:
            self._max_budget = _to_decimal(max_budget_usd, label="max_budget_usd")
        except ValueError as exc:
            raise ValueError("max_budget_usd must be a finite non-negative number") from exc
        self._spent = Decimal("0")
        self._reserved = Decimal("0")
        self._overshoot = Decimal("0")
        self.exhausted = False
        self._active: dict[ReservationToken, Decimal] = {}
        self._next_token_id = 1
        self._cond = threading.Condition(threading.RLock())

    @property
    def max_budget_usd(self) -> Decimal:
        return _UsdDecimal(self._max_budget)

    @property
    def spent_usd(self) -> Decimal:
        return _UsdDecimal(self._spent)

    @property
    def reserved_usd(self) -> Decimal:
        return _UsdDecimal(self._reserved)

    @property
    def overshoot_usd(self) -> Decimal:
        return _UsdDecimal(self._overshoot)

    @property
    def active_reservations(self) -> dict[ReservationToken, Decimal]:
        with self._cond:
            return dict(self._active)

    @staticmethod
    def estimate_upper_bound_usd(
        input_tokens: Any,
        max_tokens: Any,
        input_price_per_token: Any,
        output_price_per_token: Any,
    ) -> float:
        """Explicitly estimate the worst-case dispatch cost; reject missing/invalid pricing."""

        values = (input_tokens, max_tokens, input_price_per_token, output_price_per_token)
        parsed: list[Decimal] = []
        for value in values:
            try:
                parsed.append(_to_decimal(value, label="pricing/estimate input"))
            except ValueError:
                raise BudgetExceededError(
                    "budget_rejected: missing or non-finite pricing/estimate inputs"
                ) from None
        estimate = parsed[0] * parsed[2] + parsed[1] * parsed[3]
        if not estimate.is_finite():
            raise BudgetExceededError("budget_rejected: non-finite upper-bound estimate")
        return float(estimate)

    @property
    def remaining_usd(self) -> Decimal:
        with self._cond:
            remaining = self._max_budget - self._spent - self._reserved
        return _UsdDecimal(remaining if remaining > 0 else Decimal("0"))

    def _new_token_locked(self, amount: Decimal) -> ReservationToken:
        token = ReservationToken(self._next_token_id)
        self._next_token_id += 1
        self._active[token] = amount
        self._reserved += amount
        return token

    def _resolve_token_locked(self, ref: Any) -> tuple[ReservationToken, Decimal]:
        if isinstance(ref, ReservationToken):
            if ref not in self._active:
                raise BudgetExceededError("budget_rejected: unknown reservation token")
            amount = self._active.pop(ref)
            self._reserved = max(Decimal("0"), self._reserved - amount)
            return ref, amount
        try:
            raw_amount = _to_decimal(ref, label="reserved amount")
        except ValueError:
            raise BudgetExceededError("budget_rejected: non-finite reserved amount") from None
        wanted = raw_amount.quantize(_RESERVATION_QUANTUM, rounding=ROUND_CEILING)
        for token, amount in self._active.items():
            if amount == wanted:
                popped = self._active.pop(token)
                self._reserved = max(Decimal("0"), self._reserved - popped)
                return token, popped
        raise BudgetExceededError("budget_rejected: unknown reservation")

    def reserve(self, upper_bound_usd: Any) -> ReservationToken:
        try:
            amount = _reservation_amount(upper_bound_usd)
        except ValueError:
            raise BudgetExceededError("budget_rejected: non-finite reservation amount") from None
        with self._cond:
            if self.exhausted:
                raise BudgetExceededError("budget_exhausted: ledger is fail-closed")
            if self._spent + self._reserved + amount > self._max_budget:
                raise BudgetExceededError("budget_exceeded: reservation exceeds max_budget_usd")
            token = self._new_token_locked(amount)
            return token

    def reserve_or_wait(
        self, upper_bound_usd: Any, cancel_event: threading.Event | None = None
    ) -> ReservationToken:
        try:
            amount = _reservation_amount(upper_bound_usd)
        except ValueError:
            raise BudgetExceededError("budget_rejected: non-finite reservation amount") from None
        with self._cond:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise BudgetExceededError("budget_cancelled: reservation cancelled")
                if self.exhausted:
                    raise BudgetExceededError("budget_exhausted: ledger is fail-closed")
                if self._spent + self._reserved + amount <= self._max_budget:
                    return self._new_token_locked(amount)
                if self._spent + amount > self._max_budget:
                    raise BudgetExceededError("budget_exceeded: reservation exceeds max_budget_usd")
                if not self._active:
                    raise BudgetExceededError("budget_exceeded: reservation exceeds max_budget_usd")
                self._cond.wait(timeout=0.02)

    def reserve_group(self, member_bounds: Sequence[Any]) -> tuple[ReservationToken, ...]:
        amounts: list[Decimal] = []
        for bound in member_bounds:
            try:
                amounts.append(_reservation_amount(bound))
            except ValueError:
                raise BudgetExceededError(
                    "budget_rejected: non-finite reservation amount"
                ) from None
        total = sum(amounts, Decimal("0"))
        with self._cond:
            if self.exhausted:
                raise BudgetExceededError("budget_exhausted: ledger is fail-closed")
            if self._spent + self._reserved + total > self._max_budget:
                raise BudgetExceededError("budget_exceeded: reservation exceeds max_budget_usd")
            return tuple(self._new_token_locked(amount) for amount in amounts)

    def settle(self, reserved_ref: Any, actual_usd: Any) -> Decimal | None:
        with self._cond:
            _token, reserved = self._resolve_token_locked(reserved_ref)
            actual = _decimal_or_none(actual_usd)
            if actual is None:
                self._spent += reserved
                self.exhausted = True
                self._cond.notify_all()
                return None
            self._spent += actual
            if self._spent > self._max_budget:
                self.exhausted = True
                self._overshoot = self._spent - self._max_budget
                self._cond.notify_all()
                raise BudgetOvershootError(
                    f"budget_overshoot: spent {self._spent:.6f} > max {self._max_budget:.6f}"
                )
            self._cond.notify_all()
            return _UsdDecimal(actual)

    def release(self, reserved_ref: Any) -> Decimal:
        with self._cond:
            _token, amount = self._resolve_token_locked(reserved_ref)
            self._cond.notify_all()
            return _UsdDecimal(amount)

    def cancel(self) -> None:
        """Fail-closed ledger cancellation: unblock waiters and reject new reservations."""

        with self._cond:
            self.exhausted = True
            self._cond.notify_all()


def estimate_upper_bound_usd(
    input_tokens: Any,
    max_tokens: Any,
    input_price_per_token: Any,
    output_price_per_token: Any,
) -> float:
    """Module-level alias for explicit upper-bound cost estimation."""

    return MiningBudgetLedger.estimate_upper_bound_usd(
        input_tokens, max_tokens, input_price_per_token, output_price_per_token
    )


def _fingerprint_regular_file(path: str | os.PathLike[str]) -> FileFingerprint:
    candidate = Path(path)
    try:
        info = os.lstat(candidate)
    except OSError as exc:
        raise ValueError("input path does not exist or cannot be stat-ed") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("input path must not be a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("input path must be a regular file")
    try:
        fd = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError("input path cannot be opened as a regular no-follow file") from exc
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("input path must be a regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read()
    finally:
        if fd != -1:
            os.close(fd)
    digest = hashlib.sha256(data).hexdigest()
    return (opened.st_dev, opened.st_ino, opened.st_mtime_ns, opened.st_size, digest)


def snapshot_input_paths(
    paths: Iterable[str | os.PathLike[str]],
) -> dict[Path, FileFingerprint]:
    """Validate regular non-symlink inputs and snapshot their content fingerprints."""

    snapshots: dict[Path, FileFingerprint] = {}
    for raw_path in paths:
        path = Path(raw_path)
        snapshots[path] = _fingerprint_regular_file(path)
    return snapshots


def verify_input_snapshots(snapshots: Mapping[Path, FileFingerprint]) -> None:
    """Revalidate all snapshotted inputs; raise SourceMutationError on any change."""

    for path, expected in snapshots.items():
        try:
            current = _fingerprint_regular_file(path)
        except ValueError:
            raise SourceMutationError(f"source_mutated: input {path} is no longer valid") from None
        if current != expected:
            raise SourceMutationError(f"source_mutated: input {path} changed during mining")
    return None


def assert_output_path_safe(
    out_path: str | os.PathLike[str],
    snapshots: Mapping[Path, FileFingerprint],
) -> None:
    """Reject symlink outputs and outputs sharing an inode with any input file."""

    target = Path(out_path)
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError("out_path cannot be inspected safely") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("out_path must not be a symlink")
    for input_path, fingerprint in snapshots.items():
        if (info.st_dev, info.st_ino) == (fingerprint[0], fingerprint[1]):
            raise ValueError(f"out_path shares an inode with input {input_path}")
    return None


def atomic_write_text(out_path: str | os.PathLike[str], text: str) -> Path:
    """Atomically replace out_path with UTF-8 text via same-directory temp file + fsync."""

    from agent_eval_workbench.utils.atomic import atomic_write_text as _atomic

    return _atomic(out_path, text, mode=0o600, fsync=True)


def _to_plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_plain(item) for item in value)
    return value


def _redact_deep(value: Any, redactor: SecretRedactor | None) -> Any:
    from agent_eval_workbench.analysis.io_safety import redact_deep

    return redact_deep(value, redactor)


def _strip_reasoning_summary(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_reasoning_summary(item)
            for key, item in value.items()
            if key != "reasoning_summary"
        }
    if isinstance(value, list):
        return [_strip_reasoning_summary(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_reasoning_summary(item) for item in value)
    return value


def _clean_value(value: Any, redactor: SecretRedactor | None) -> Any:
    cleaned = _strip_reasoning_summary(_to_plain(value))
    if redactor is not None:
        cleaned = _redact_deep(cleaned, redactor)
    return cleaned


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _safe_content_sha(payload: Any) -> str:
    try:
        return compute_content_sha256(payload)
    except (TypeError, ValueError):
        encoded = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CorpusTrace:
    """Normalized redacted trace bound to its source bundle/content SHA-256."""

    bundle_sha256: str
    trace_id: str
    trace: dict[str, Any]


def _collect_documents(
    value: Any,
    out: list[tuple[str, Any]],
    redactor: SecretRedactor | None = None,
) -> None:
    if isinstance(value, CorpusTrace):
        active = redactor or SecretRedactor()
        trace = _normalize_trace(copy.deepcopy(value.trace), active)
        out.append(("corpus", CorpusTrace(value.bundle_sha256, trace["trace_id"], trace)))
        return
    plain = _to_plain(value)
    if isinstance(plain, Mapping):
        if any(key in plain for key in ("trajectories", "traces", "trajectory_irs")):
            out.append(("bundle", plain))
        elif "steps" in plain:
            out.append(("trace", plain))
        return
    if isinstance(plain, (list, tuple)):
        for item in plain:
            _collect_documents(item, out, redactor)


def _normalize_trace(raw_trace: Any, redactor: SecretRedactor) -> dict[str, Any]:
    trace = _clean_value(raw_trace, redactor)
    if not isinstance(trace, dict):
        trace = {}
    trace_id = trace.get("trace_id")
    if not isinstance(trace_id, str) or not trace_id:
        trace_id = f"trace-{_safe_content_sha(trace)[:16]}"
    trace = dict(trace)
    trace["trace_id"] = trace_id
    return trace


def extract_corpus_traces(
    bundles: Any,
    redactor: SecretRedactor | None = None,
) -> list[CorpusTrace]:
    """Normalize in-memory bundles/traces into redacted CorpusTrace records."""

    active = redactor or SecretRedactor()
    docs: list[tuple[str, Any]] = []
    _collect_documents(bundles, docs, active)
    results: list[CorpusTrace] = []
    for kind, doc in docs:
        if kind == "corpus":
            results.append(doc)
            continue
        if kind == "bundle":
            raw_bundle = doc
            trajectories = raw_bundle.get("trajectories")
            if trajectories is None:
                trajectories = raw_bundle.get("traces")
            if trajectories is None:
                trajectories = raw_bundle.get("trajectory_irs")
            if not isinstance(trajectories, (list, tuple)):
                continue
            bundle_id = raw_bundle.get("bundle_id")
            bundle_sha = bundle_id if _is_sha256_hex(bundle_id) else _safe_content_sha(raw_bundle)
            for raw_trace in trajectories:
                trace = _normalize_trace(raw_trace, active)
                results.append(CorpusTrace(bundle_sha, trace["trace_id"], trace))
        else:
            bundle_sha = _safe_content_sha(doc)
            trace = _normalize_trace(doc, active)
            results.append(CorpusTrace(bundle_sha, trace["trace_id"], trace))
    return results


def derive_input_source(actor_type: Any, role: Any) -> InputSource:
    """Map frozen StepRecord.actor_type (and role) to conservative input_source."""

    if actor_type == "human_user" and role == "user":
        return "human"
    if actor_type == "user_simulator":
        return "simulated_user"
    if actor_type in ("system", "tool_env"):
        return "harness_injected"
    if actor_type == "agent":
        return "agent_output"
    return "unknown"


map_input_source = derive_input_source


def _step_index_of(step: Mapping[str, Any], fallback: int) -> int:
    raw = step.get("step_index", fallback)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return fallback
    return raw


def build_prefix_messages(
    trace: Mapping[str, Any],
    cut_step_index: int,
    *,
    redactor: SecretRedactor | None = None,
) -> tuple[tuple[DecisionPointPrefixMessage, ...], str]:
    """Build strictly ascending prefix messages for steps[0:cut]; reasoning_summary is stripped."""

    steps = trace.get("steps")
    if not isinstance(steps, (list, tuple)):
        steps = ()
    messages: list[DecisionPointPrefixMessage] = []
    previous = -1
    has_unknown = False
    for position, raw_step in enumerate(steps):
        if not isinstance(raw_step, Mapping):
            continue
        step_index = _step_index_of(raw_step, position)
        if step_index >= cut_step_index or step_index <= previous:
            continue
        actor_raw = raw_step.get("actor_type")
        actor_type = str(actor_raw) if actor_raw is not None else None
        role_raw = raw_step.get("role")
        role = str(role_raw) if isinstance(role_raw, str) and role_raw else "unknown"
        input_source = derive_input_source(
            actor_raw, role_raw if isinstance(role_raw, str) else None
        )
        if input_source == "unknown":
            has_unknown = True
        content = raw_step.get("content")
        calls = _clean_value(raw_step.get("tool_calls") or [], redactor)
        outputs = _clean_value(raw_step.get("tool_outputs") or [], redactor)
        error_raw = raw_step.get("error")
        error = _clean_value(error_raw, redactor) if isinstance(error_raw, Mapping) else None
        messages.append(
            DecisionPointPrefixMessage(
                step_index=step_index,
                role=role,
                actor_type=actor_type,
                input_source=input_source,
                content=str(content) if content is not None else None,
                tool_calls=tuple(
                    item
                    for item in (calls if isinstance(calls, list) else [])
                    if isinstance(item, dict)
                ),
                tool_outputs=tuple(
                    item
                    for item in (outputs if isinstance(outputs, list) else [])
                    if isinstance(item, dict)
                ),
                error=error if isinstance(error, dict) else None,
            )
        )
        previous = step_index
    status = "partial_unknown_source" if has_unknown else "complete"
    return tuple(messages), status


def _step_at(trace: Mapping[str, Any], step_index: int) -> Mapping[str, Any] | None:
    steps = trace.get("steps")
    if not isinstance(steps, (list, tuple)):
        return None
    for position, step in enumerate(steps):
        if not isinstance(step, Mapping):
            continue
        if _step_index_of(step, position) == step_index:
            return step
    return None


_TOOL_FAILURE_RE = re.compile(
    r"\[Command finished with exit code [1-9-][0-9]*\]"
    r"|you should retry this tool|traceback \(most recent call last\)",
    re.IGNORECASE,
)


def is_failure_event(step: Mapping[str, Any]) -> bool:
    if isinstance(step.get("error"), Mapping) or step.get("error") is not None:
        return True
    outputs = step.get("tool_outputs")
    if isinstance(outputs, (list, tuple)):
        for output in outputs:
            if isinstance(output, Mapping) and str(output.get("status") or "") != "ok":
                return True
    if str(step.get("role") or "") == "tool":
        content = step.get("content")
        if isinstance(content, str) and _TOOL_FAILURE_RE.search(content):
            return True
    return False


def is_execution_result_event(step: Mapping[str, Any]) -> bool:
    outputs = step.get("tool_outputs")
    if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
        return True
    return str(step.get("role") or "") == "tool"


def select_frame_evidence(
    frame: BehaviorFrame,
    evidence_steps: Sequence[int],
    trace: Mapping[str, Any],
    cut_step_index: int,
) -> tuple[int, ...] | None:
    """Filter evidence to < cut and enforce frame-specific witness requirements."""

    cleaned = tuple(sorted({int(ev) for ev in evidence_steps if 0 <= int(ev) < cut_step_index}))
    if frame == "action":
        return cleaned
    for ev in cleaned:
        step = _step_at(trace, ev)
        if step is None:
            continue
        if frame == "failure" and is_failure_event(step):
            return cleaned
        if frame == "claim" and is_execution_result_event(step):
            return cleaned
    return None


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BehaviorMiner": (
        "agent_eval_workbench.datasets.decision_point_behavior_miner",
        "BehaviorMiner",
    ),
    "PROMPT_TEMPLATE_HASHES": (
        "agent_eval_workbench.datasets.decision_point_mining",
        "PROMPT_TEMPLATE_HASHES",
    ),
    "AnchorTrialFeedback": (
        "agent_eval_workbench.datasets.decision_point_mining",
        "AnchorTrialFeedback",
    ),
    "AnchorTrialFeedbackResult": (
        "agent_eval_workbench.datasets.decision_point_mining",
        "AnchorTrialFeedbackResult",
    ),
    "make_cassette_store_responder": (
        "agent_eval_workbench.datasets.decision_point_mining",
        "make_cassette_store_responder",
    ),
    "probe_corpus_schema": (
        "agent_eval_workbench.datasets.decision_point_mining",
        "probe_corpus_schema",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "PROMPT_TEMPLATE_HASHES",
    "AnchorTrialFeedback",
    "AnchorTrialFeedbackResult",
    "BehaviorMiner",
    "BudgetExceededError",
    "BudgetOvershootError",
    "CorpusTrace",
    "FileFingerprint",
    "MiningBudgetLedger",
    "ReservationToken",
    "SourceMutationError",
    "assert_output_path_safe",
    "atomic_write_text",
    "build_prefix_messages",
    "derive_input_source",
    "estimate_upper_bound_usd",
    "extract_corpus_traces",
    "is_execution_result_event",
    "is_failure_event",
    "make_cassette_store_responder",
    "map_input_source",
    "probe_corpus_schema",
    "select_frame_evidence",
    "snapshot_input_paths",
    "verify_input_snapshots",
]
