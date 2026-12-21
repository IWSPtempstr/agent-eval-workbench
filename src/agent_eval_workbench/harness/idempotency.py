"""Idempotency ledger guarding mutating tool calls against duplicate execution."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from agent_eval_workbench.sandbox.fault_injector import CommitStatus
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.security import SecretRedactor

IdempotencyStatus = Literal[
    "pending", "committed", "failed_retryable", "failed_terminal", "commit_unknown"
]
ObservedStatus = Literal["ok", "corrupted", "error"]
_COMMIT_STATUSES = frozenset(("not_mutating", "not_committed", "committed"))
_OBSERVED_STATUSES = frozenset(("ok", "corrupted", "error"))
_SHA256_PATTERN = r"^[0-9a-f]{64}$"


class IdempotencyError(RuntimeError):
    """Base error raised when an idempotency claim or transition is rejected."""

    def __init__(self, message: str, *, record: IdempotencyRecord | None = None) -> None:
        super().__init__(message)
        self.record = record


class IdempotencyPendingError(IdempotencyError):
    """Raised when a concurrent claim targets an in-flight pending key."""


class IdempotencyUncertainError(IdempotencyError):
    """Raised when prior commit state is unknown and blind retry is unsafe."""


class IdempotencyTerminalError(IdempotencyError):
    """Raised when a prior attempt failed terminally and must not be retried."""


class IdempotencyConflictError(IdempotencyError):
    """Raised when a key is reused with a different tool name or arguments hash."""


class IdempotencyStateError(IdempotencyError):
    """Raised when recording outcome for a key that is not pending."""


class IdempotencyRecord(StrictImmutableModel):
    """Immutable state for one idempotency key's claim and observed outcome."""

    idempotency_key: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    args_sha256: str = Field(pattern=_SHA256_PATTERN)
    status: IdempotencyStatus
    commit_status: CommitStatus | None = None
    observed_status: ObservedStatus | None = None
    result_payload: Any = None
    error_message: str | None = None


class IdempotencyLedger:
    """State machine tracking claim, commit, and observation status per key."""

    def __init__(self, *, redactor: SecretRedactor | None = None) -> None:
        self._redactor = redactor or SecretRedactor()
        self._lock = threading.Lock()
        self._records: dict[str, IdempotencyRecord] = {}

    @property
    def records(self) -> tuple[IdempotencyRecord, ...]:
        with self._lock:
            return tuple(self._records.values())

    def get(self, idempotency_key: str) -> IdempotencyRecord | None:
        with self._lock:
            return self._records.get(idempotency_key)

    def _pending(self, key: str, tool_name: str, args_sha256: str) -> IdempotencyRecord:
        return IdempotencyRecord(
            idempotency_key=key,
            tool_name=tool_name,
            args_sha256=args_sha256,
            status="pending",
        )

    def claim(self, idempotency_key: str, tool_name: str, args_sha256: str) -> IdempotencyRecord:
        """Atomically claim a key, returning committed records or a pending claim."""
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("idempotency_key must be a non-empty string")
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(args_sha256, str) or len(args_sha256) != 64:
            raise ValueError("args_sha256 must be a SHA-256 hex digest")
        with self._lock:
            existing = self._records.get(idempotency_key)
            if existing is None:
                record = self._pending(idempotency_key, tool_name, args_sha256)
                self._records[idempotency_key] = record
                return record
            if existing.tool_name != tool_name or existing.args_sha256 != args_sha256:
                raise IdempotencyConflictError(
                    f"idempotency key {idempotency_key!r} was claimed with different call identity",
                    record=existing,
                )
            if existing.status == "committed":
                return existing
            if existing.status == "pending":
                raise IdempotencyPendingError(
                    f"idempotency key {idempotency_key!r} is already pending", record=existing
                )
            if existing.status == "commit_unknown":
                raise IdempotencyUncertainError(
                    f"idempotency key {idempotency_key!r} has unknown commit state; retry refused",
                    record=existing,
                )
            if existing.status == "failed_terminal":
                raise IdempotencyTerminalError(
                    f"idempotency key {idempotency_key!r} failed terminally", record=existing
                )
            # Only failed_retryable may be claimed again.
            record = self._pending(idempotency_key, tool_name, args_sha256)
            self._records[idempotency_key] = record
            return record

    def _redact_payload(self, payload: Any) -> Any:
        redacted = self._redactor.redact_obj(payload)
        try:
            serialized = canonical_json(redacted)
        except (TypeError, ValueError) as exc:
            raise TypeError("idempotency result payload must be JSON-serializable") from exc
        self._redactor.assert_no_secrets(serialized, context="idempotency result payload")
        return json.loads(serialized)

    def record_outcome(
        self,
        idempotency_key: str,
        commit_status: CommitStatus,
        observed_status: ObservedStatus,
        result_payload: Any = None,
        error_message: str | None = None,
        retryable: bool = True,
    ) -> IdempotencyRecord:
        """Finalize a pending claim from business commit and observation status."""
        with self._lock:
            record = self._records.get(idempotency_key)
            if record is None or record.status != "pending":
                raise IdempotencyStateError(
                    f"idempotency key {idempotency_key!r} is not pending", record=record
                )
            if commit_status not in _COMMIT_STATUSES:
                raise ValueError(f"invalid commit_status: {commit_status!r}")
            if observed_status not in _OBSERVED_STATUSES:
                raise ValueError(f"invalid observed_status: {observed_status!r}")
            redacted_error = (
                self._redactor.redact_text(error_message) if error_message is not None else None
            )
            if observed_status == "ok":
                if commit_status not in ("committed", "not_mutating"):
                    raise ValueError(
                        "ok observation requires committed or not_mutating commit_status"
                    )
                status: IdempotencyStatus = "committed"
                payload = self._redact_payload(result_payload)
                redacted_error = None
            elif commit_status == "committed":
                status = "commit_unknown"
                payload = None
            else:
                status = "failed_retryable" if retryable else "failed_terminal"
                payload = None
            updated = IdempotencyRecord(
                idempotency_key=record.idempotency_key,
                tool_name=record.tool_name,
                args_sha256=record.args_sha256,
                status=status,
                commit_status=commit_status,
                observed_status=observed_status,
                result_payload=payload,
                error_message=redacted_error,
            )
            self._records[idempotency_key] = updated
            return updated

    def record_failure(
        self,
        idempotency_key: str,
        error_message: str,
        *,
        commit_status: CommitStatus = "not_committed",
        observed_status: ObservedStatus = "error",
        retryable: bool = True,
    ) -> IdempotencyRecord:
        """Record an unsuccessful attempt without a result payload."""
        return self.record_outcome(
            idempotency_key,
            commit_status=commit_status,
            observed_status=observed_status,
            result_payload=None,
            error_message=error_message,
            retryable=retryable,
        )

    def snapshot_state(self) -> dict[str, Any]:
        """Return a deep-isolated, checksum-protected snapshot of the ledger."""
        with self._lock:
            records = {
                key: record.model_dump(mode="json") for key, record in sorted(self._records.items())
            }
            payload = {"version": 1, "records": records}
            checksum = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
            return copy.deepcopy({**payload, "checksum": checksum})

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Validate checksum and restore ledger state from a prior snapshot."""
        if not isinstance(state, Mapping):
            raise TypeError("idempotency ledger state must be a mapping")
        if state.get("version") != 1:
            raise ValueError("unsupported idempotency ledger state version")
        records_raw = state.get("records")
        if not isinstance(records_raw, Mapping):
            raise ValueError("invalid records in idempotency ledger state")
        checksum = state.get("checksum")
        if not isinstance(checksum, str) or len(checksum) != 64:
            raise ValueError("invalid checksum in idempotency ledger state")
        payload = {"version": 1, "records": dict(records_raw)}
        try:
            expected = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid idempotency ledger state payload") from exc
        if checksum != expected:
            raise ValueError("idempotency ledger state checksum mismatch")
        serialized = canonical_json(payload)
        self._redactor.assert_no_secrets(serialized, context="idempotency ledger state")
        restored: dict[str, IdempotencyRecord] = {}
        for key, raw in records_raw.items():
            if not isinstance(key, str) or not key or not isinstance(raw, Mapping):
                raise ValueError("invalid record in idempotency ledger state")
            record = IdempotencyRecord.model_validate(dict(raw))
            if record.idempotency_key != key:
                raise ValueError("record key does not match idempotency_key in state")
            restored[key] = record
        with self._lock:
            self._records = restored


__all__ = [
    "IdempotencyConflictError",
    "IdempotencyError",
    "IdempotencyLedger",
    "IdempotencyPendingError",
    "IdempotencyRecord",
    "IdempotencyStateError",
    "IdempotencyStatus",
    "IdempotencyTerminalError",
    "IdempotencyUncertainError",
    "ObservedStatus",
]
