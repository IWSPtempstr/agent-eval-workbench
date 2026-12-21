"""Deterministic sandbox state snapshots, hashes, and row-level diffs."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json


class StateDiffEntry(StrictImmutableModel):
    """One row-level difference between expected and actual sandbox state."""

    kind: Literal["added", "removed", "changed"]
    table: str
    row_id: str
    changed_fields: tuple[str, ...] = ()
    expected: Any = None
    actual: Any = None


class StateDiff(StrictImmutableModel):
    """Structured, deterministic row-level diff of two sandbox states."""

    entries: tuple[StateDiffEntry, ...] = ()

    @property
    def added(self) -> tuple[StateDiffEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == "added")

    @property
    def removed(self) -> tuple[StateDiffEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == "removed")

    @property
    def changed(self) -> tuple[StateDiffEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == "changed")

    @property
    def is_empty(self) -> bool:
        return not self.entries

    def __len__(self) -> int:
        return len(self.entries)


class SnapshotRecord(BaseModel):
    """Immutable metadata describing one stored sandbox snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    step_index: int | None = None
    state_hash: str
    table_count: int = Field(default=0, ge=0)
    row_count: int = Field(default=0, ge=0)


def _state_hash(state: Any) -> str:
    return hashlib.sha256(canonical_json(state).encode("utf-8")).hexdigest()


def _count_tables_and_rows(state: Any) -> tuple[int, int]:
    if not isinstance(state, Mapping):
        return (0, 1)
    table_count = 0
    row_count = 0
    for value in state.values():
        table_count += 1
        if isinstance(value, Mapping):
            row_count += len(value)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            row_count += len(value)
        else:
            row_count += 1
    return (table_count, row_count)


class SnapshotStore:
    """In-memory store holding deep-copied sandbox states keyed by snapshot id."""

    def __init__(self) -> None:
        self._states: dict[str, Any] = {}
        self._records: list[SnapshotRecord] = []
        self._by_id: dict[str, SnapshotRecord] = {}
        self._sequence = 0

    def create_snapshot(
        self,
        state: Any,
        *,
        step_index: int | None = None,
        snapshot_id: str | None = None,
    ) -> SnapshotRecord:
        """Deep-copy and store state, returning immutable snapshot metadata."""
        stored = copy.deepcopy(state)
        digest = _state_hash(stored)
        if snapshot_id is None:
            prefix = f"step-{step_index}" if step_index is not None else "step-auto"
            while True:
                self._sequence += 1
                candidate = f"{prefix}-{self._sequence:04d}-{digest[:12]}"
                if candidate not in self._states:
                    snapshot_id = candidate
                    break
        elif snapshot_id in self._states:
            raise ValueError(f"snapshot already exists: {snapshot_id}")
        table_count, row_count = _count_tables_and_rows(stored)
        record = SnapshotRecord(
            snapshot_id=snapshot_id,
            step_index=step_index,
            state_hash=digest,
            table_count=table_count,
            row_count=row_count,
        )
        self._states[snapshot_id] = stored
        self._records.append(record)
        self._by_id[snapshot_id] = record
        return record

    def restore(self, snapshot_id: str) -> Any:
        """Return an isolated deep copy of the requested stored snapshot."""
        if snapshot_id not in self._states:
            raise KeyError(f"unknown snapshot: {snapshot_id}")
        return copy.deepcopy(self._states[snapshot_id])

    def get_record(self, snapshot_id: str) -> SnapshotRecord:
        if snapshot_id not in self._by_id:
            raise KeyError(f"unknown snapshot: {snapshot_id}")
        return self._by_id[snapshot_id]

    def list_records(self) -> tuple[SnapshotRecord, ...]:
        return tuple(self._records)

    def latest(self) -> SnapshotRecord | None:
        return self._records[-1] if self._records else None

    def __contains__(self, snapshot_id: object) -> bool:
        return snapshot_id in self._states

    def __len__(self) -> int:
        return len(self._records)


class StatefulSandbox:
    """Mutable sandbox state with deterministic hashing and restorable snapshots."""

    def __init__(self, initial_state: Any = None, *, store: SnapshotStore | None = None) -> None:
        self._state: Any = copy.deepcopy(initial_state) if initial_state is not None else {}
        self._store = store if store is not None else SnapshotStore()

    @property
    def state(self) -> Any:
        return self._state

    @property
    def store(self) -> SnapshotStore:
        return self._store

    def get_state(self) -> Any:
        """Return a defensive deep copy of current state."""
        return copy.deepcopy(self._state)

    def set_state(self, state: Any) -> None:
        self._state = copy.deepcopy(state)

    def get_data_hash(self) -> str:
        """Return SHA-256 of canonical JSON encoding of current state."""
        return _state_hash(self._state)

    def snapshot(
        self,
        *,
        step_index: int | None = None,
        snapshot_id: str | None = None,
    ) -> SnapshotRecord:
        return self._store.create_snapshot(
            self._state, step_index=step_index, snapshot_id=snapshot_id
        )

    def restore(self, snapshot_id: str) -> Any:
        """Restore state from snapshot and return a defensive copy."""
        restored = self._store.restore(snapshot_id)
        self._state = copy.deepcopy(restored)
        return restored


def _row_id(row: Mapping[str, Any], table: str, index: int) -> str:
    for candidate in ("id", f"{table}_id"):
        if candidate in row and not isinstance(row[candidate], (Mapping, list, tuple)):
            return str(row[candidate])
    for key in sorted(row):
        if key.endswith("_id") and not isinstance(row[key], (Mapping, list, tuple)):
            return str(row[key])
    return str(index)


def _rows_by_id(value: Any, table: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        if all(isinstance(item, Mapping) for item in value.values()):
            return {str(key): copy.deepcopy(dict(item)) for key, item in value.items()}
        return {"__row__": copy.deepcopy(dict(value))}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        rows: dict[str, Any] = {}
        for index, item in enumerate(value):
            if isinstance(item, Mapping):
                base = _row_id(item, table, index)
                row = copy.deepcopy(dict(item))
            else:
                base = str(index)
                row = copy.deepcopy(item)
            row_id = base
            suffix = 1
            while row_id in rows:
                row_id = f"{base}#{suffix}"
                suffix += 1
            rows[row_id] = row
        return rows
    if value is None:
        return {}
    return {"__row__": copy.deepcopy(value)}


def _changed_fields(expected: Any, actual: Any) -> tuple[str, ...]:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        changed: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            if (key in expected) != (key in actual):
                changed.append(key)
            elif _canonical_or_repr(expected[key]) != _canonical_or_repr(actual[key]):
                changed.append(key)
        return tuple(changed)
    return ("value",)


def _canonical_or_repr(value: Any) -> str:
    try:
        return canonical_json(value)
    except (TypeError, ValueError):
        return repr(value)


def compute_state_diff(expected: Any, actual: Any) -> StateDiff:
    """Compute deterministic row-level added/removed/changed entries across tables."""
    expected_state = expected if isinstance(expected, Mapping) else {"__state__": expected}
    actual_state = actual if isinstance(actual, Mapping) else {"__state__": actual}
    entries: list[StateDiffEntry] = []
    for table in sorted(set(expected_state) | set(actual_state)):
        expected_rows = _rows_by_id(expected_state.get(table), str(table))
        actual_rows = _rows_by_id(actual_state.get(table), str(table))
        for row_id in sorted(set(expected_rows) | set(actual_rows)):
            if row_id not in expected_rows:
                entries.append(
                    StateDiffEntry(
                        kind="added",
                        table=str(table),
                        row_id=row_id,
                        actual=actual_rows[row_id],
                    )
                )
            elif row_id not in actual_rows:
                entries.append(
                    StateDiffEntry(
                        kind="removed",
                        table=str(table),
                        row_id=row_id,
                        expected=expected_rows[row_id],
                    )
                )
            elif _canonical_or_repr(expected_rows[row_id]) != _canonical_or_repr(
                actual_rows[row_id]
            ):
                entries.append(
                    StateDiffEntry(
                        kind="changed",
                        table=str(table),
                        row_id=row_id,
                        changed_fields=_changed_fields(expected_rows[row_id], actual_rows[row_id]),
                        expected=expected_rows[row_id],
                        actual=actual_rows[row_id],
                    )
                )
    return StateDiff(entries=tuple(entries))
