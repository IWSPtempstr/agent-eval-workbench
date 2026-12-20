"""Content-addressed immutable cassette storage facade for JSON and SQLite snapshots."""

from __future__ import annotations

import copy
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from agent_eval_workbench.sandbox.cassette_common import (
    SQLITE_SUFFIXES,
    CassetteError,
    CassetteImmutableError,
    CassetteIntegrityError,
    CassetteNotFoundError,
    CassetteReadOnlyError,
    canonical_text,
    compute_cassette_id,
    looks_like_bundle,
    normalize_key,
    sha256_text,
    to_jsonable,
)
from agent_eval_workbench.sandbox.cassette_json import (
    eval_json_path,
    list_json_ids,
    read_json,
    write_json,
)
from agent_eval_workbench.sandbox.cassette_sqlite import (
    list_sqlite_ids,
    read_sqlite,
    sqlite_exists,
    write_sqlite,
)
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import REDACTED_TOKEN, SecretLeakError, SecretRedactor

_BACKENDS = {"json", "sqlite", "both"}
_Key = str | os.PathLike[str] | BaseModel | Mapping[str, Any]
_INVALID_BUNDLE_ID = "Invalid EvalBundle payload rejected before persistence"
_INVALID_BUNDLE = "Stored payload is not a valid EvalBundle"


class CassetteStore:
    """Immutable content-addressed store for cassette / eval bundle snapshots."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        backend: str | None = None,
        db_path: str | os.PathLike[str] | None = None,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        extra_literals: Iterable[str] = (),
        checkpoint_index: Any = None,
    ) -> None:
        candidate = path if path is not None else db_path
        if candidate is None:
            raise ValueError("CassetteStore requires a directory or SQLite database path")

        state = self._resolve_layout(candidate, backend, db_path)
        self.backend, self.root, self.db_path = state
        self.path = self.db_path if self.backend == "sqlite" else self.root
        self.read_only = bool(read_only)
        self.redactor = redactor or SecretRedactor(extra_literals)
        self.checkpoint_index = checkpoint_index

    @staticmethod
    def _resolve_layout(
        candidate: str | os.PathLike[str],
        backend: str | None,
        db_path: str | os.PathLike[str] | None,
    ) -> tuple[str, Path, Path | None]:
        path_obj = Path(candidate).expanduser()
        if backend is None:
            normalized = "sqlite" if path_obj.suffix.lower() in SQLITE_SUFFIXES else "json"
        else:
            normalized = backend.strip().lower()
            if normalized not in _BACKENDS:
                raise ValueError(f"Unsupported cassette backend: {backend!r}")
        explicit_db = Path(db_path).expanduser() if db_path is not None else None

        if normalized == "sqlite":
            if path_obj.suffix.lower() in SQLITE_SUFFIXES:
                resolved_db = explicit_db if explicit_db is not None else path_obj
                return normalized, resolved_db.parent, resolved_db
            resolved_db = explicit_db if explicit_db is not None else path_obj / "cassette.sqlite3"
            return normalized, path_obj, resolved_db
        if normalized == "both":
            resolved_db = explicit_db if explicit_db is not None else path_obj / "cassette.sqlite3"
            return normalized, path_obj, resolved_db
        return normalized, path_obj, None

    @classmethod
    def json_store(
        cls,
        root: str | os.PathLike[str],
        *,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        extra_literals: Iterable[str] = (),
        checkpoint_index: Any = None,
    ) -> CassetteStore:
        return cls(
            root,
            backend="json",
            redactor=redactor,
            read_only=read_only,
            extra_literals=extra_literals,
            checkpoint_index=checkpoint_index,
        )

    @classmethod
    def sqlite_store(
        cls,
        db_path: str | os.PathLike[str],
        *,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        extra_literals: Iterable[str] = (),
        checkpoint_index: Any = None,
    ) -> CassetteStore:
        return cls(
            db_path,
            backend="sqlite",
            redactor=redactor,
            read_only=read_only,
            extra_literals=extra_literals,
            checkpoint_index=checkpoint_index,
        )

    @classmethod
    def dual_store(
        cls,
        root: str | os.PathLike[str],
        *,
        db_path: str | os.PathLike[str] | None = None,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        extra_literals: Iterable[str] = (),
        checkpoint_index: Any = None,
    ) -> CassetteStore:
        return cls(
            root,
            backend="both",
            db_path=db_path,
            redactor=redactor,
            read_only=read_only,
            extra_literals=extra_literals,
            checkpoint_index=checkpoint_index,
        )

    @staticmethod
    def compute_content_hash(payload: Any) -> str:
        return compute_cassette_id(payload)

    def _normalize_key(self, key: _Key) -> str:
        return normalize_key(key, self.compute_content_hash)

    def path_for(self, key: _Key) -> Path:
        normalized = self._normalize_key(key)
        if self.backend == "sqlite":
            assert self.db_path is not None
            return self.db_path
        return eval_json_path(self.root, normalized)

    def _check_writable(self) -> None:
        if self.read_only:
            raise CassetteReadOnlyError("CassetteStore is read-only; mutation is forbidden")

    def _write_json(self, key: str, text: str) -> None:
        write_json(self.root, key, text)

    def _read_json(self, key: str, *, required: bool) -> dict[str, Any] | None:
        return read_json(self.root, key, required=required)

    def _write_sqlite(self, key: str, text: str) -> None:
        if self.db_path is None:
            raise CassetteError("SQLite backend is not configured")
        write_sqlite(self.db_path, key, text)

    def _read_sqlite(self, key: str, *, required: bool) -> dict[str, Any] | None:
        if self.db_path is None:
            raise CassetteError("SQLite backend is not configured")
        return read_sqlite(self.db_path, key, required=required)

    def _check_checkpoint_refs(self, model: EvalBundle) -> None:
        index = self.checkpoint_index if self.checkpoint_index is not None else model.snapshots
        missing = [
            ref
            for trajectory in model.trajectories
            for ref in trajectory.missing_checkpoint_refs(index)
        ]
        if missing:
            raise CassetteIntegrityError(
                "Missing checkpoint_ref entries in checkpoint store: " + ", ".join(missing)
            )

    def _validate_bundle_mapping(self, data: Mapping[str, Any]) -> EvalBundle:
        try:
            model = EvalBundle.model_validate(data)
        except (ValidationError, ValueError, TypeError):
            raise CassetteIntegrityError("Stored payload is not a valid EvalBundle") from None
        self._check_checkpoint_refs(model)
        return model

    def _sanitize(self, payload: Any) -> tuple[Any, str]:
        bundle_input = isinstance(payload, EvalBundle) or looks_like_bundle(payload)
        data = to_jsonable(payload)
        if not isinstance(data, Mapping):
            raise CassetteIntegrityError("Cassette payload root must be a JSON object")
        if bundle_input:
            has_id = "bundle_id" in data
            try:
                data = EvalBundle.model_validate(data).model_dump(mode="json")
            except (ValidationError, ValueError, TypeError):
                if has_id:
                    raise CassetteIntegrityError(_INVALID_BUNDLE_ID) from None
                raise CassetteIntegrityError(_INVALID_BUNDLE) from None
        data = copy.deepcopy(self.redactor.redact_obj(data))
        if bundle_input:
            without_id = {key: value for key, value in data.items() if key != "bundle_id"}
            data["bundle_id"] = sha256_text(canonical_text(without_id))
        text = canonical_text(data)
        try:
            self.redactor.assert_no_secrets(text, context="cassette payload")
        except SecretLeakError as exc:
            raise CassetteError("Unredacted secret refused before cassette persistence") from exc
        if REDACTED_TOKEN in text and self.redactor.contains_secret(text):
            raise CassetteIntegrityError("Redacted cassette payload still contains a secret")
        if bundle_input:
            self._validate_bundle_mapping(data)
        address = compute_cassette_id(data)
        return data, address

    def _read_stored_raw(self, key: str) -> dict[str, Any]:
        json_data: dict[str, Any] | None = None
        sqlite_data: dict[str, Any] | None = None
        if self.backend in ("json", "both"):
            json_data = self._read_json(key, required=self.backend == "json")
        if self.backend in ("sqlite", "both"):
            sqlite_data = self._read_sqlite(key, required=self.backend == "sqlite")
        if self.backend == "both":
            if json_data is None and sqlite_data is None:
                raise CassetteNotFoundError(key)
            if json_data is None or sqlite_data is None:
                missing = "JSON" if json_data is None else "SQLite"
                raise CassetteIntegrityError(
                    f"Cassette partial copy for {key!r}: missing {missing} replica"
                )
            if canonical_text(json_data) != canonical_text(sqlite_data):
                raise CassetteIntegrityError(
                    f"Cassette JSON and SQLite copies disagree for {key!r}"
                )
            return json_data
        result = json_data if json_data is not None else sqlite_data
        if result is None:
            raise CassetteNotFoundError(key)
        return result

    def _validate_loaded(self, key: str, data: dict[str, Any]) -> None:
        if looks_like_bundle(data):
            self._validate_bundle_mapping(data)

    def put(
        self,
        payload: EvalBundle | Mapping[str, Any],
        *,
        key: str | None = None,
        bundle_id: str | None = None,
    ) -> str:
        """Redact, content-address and persist a payload; return its SHA-256 id."""
        self._check_writable()
        data, address = self._sanitize(payload)
        explicit_key = key or bundle_id
        if explicit_key is not None:
            normalized = self._normalize_key(explicit_key)
            if normalized != address:
                raise CassetteIntegrityError(
                    f"Provided key {normalized!r} does not match computed content hash {address!r}"
                )
        key_norm = self._normalize_key(address)
        text = canonical_text(data)
        if self.backend in ("json", "both"):
            self._write_json(key_norm, text)
        if self.backend in ("sqlite", "both"):
            self._write_sqlite(key_norm, text)
        return key_norm

    def get(self, key: _Key) -> dict[str, Any]:
        """Load a stored payload, verifying storage integrity and bundle validity."""
        normalized = self._normalize_key(key)
        data = self._read_stored_raw(normalized)
        self._validate_loaded(normalized, data)
        return copy.deepcopy(data)

    def get_model(self, key: _Key) -> EvalBundle:
        """Load a payload and validate it as an :class:`EvalBundle`."""
        normalized = self._normalize_key(key)
        data = self._read_stored_raw(normalized)
        if not looks_like_bundle(data):
            raise CassetteIntegrityError(_INVALID_BUNDLE)
        model = self._validate_bundle_mapping(data)
        if model.bundle_id != normalized:
            raise CassetteIntegrityError("EvalBundle bundle_id does not match its storage key")
        return model

    def exists(self, key: _Key) -> bool:
        normalized = self._normalize_key(key)
        if self.backend in ("json", "both") and eval_json_path(self.root, normalized).exists():
            return True
        if self.backend in ("sqlite", "both") and self.db_path is not None:
            return sqlite_exists(self.db_path, normalized)
        return False

    __contains__ = exists

    def verify_integrity(self, key: _Key) -> bool:
        """Verify address, storage metadata and replica consistency only."""
        try:
            normalized = self._normalize_key(key)
            self._read_stored_raw(normalized)
        except (CassetteError, ValueError, TypeError):
            return False
        return True

    def verify_bundle(self, key: _Key) -> bool:
        """Verify storage integrity plus EvalBundle schema, capabilities and refs."""
        try:
            normalized = self._normalize_key(key)
            data = self._read_stored_raw(normalized)
            if not looks_like_bundle(data):
                return False
            self._validate_bundle_mapping(data)
        except (CassetteError, ValueError, TypeError):
            return False
        return True

    def verify(self, key: _Key) -> bool:
        """Return True if a stored entry exists and passes strict load verification."""
        try:
            self.get(key)
        except (CassetteError, ValueError, TypeError):
            return False
        return True

    def verify_all(self) -> list[str]:
        """Verify every stored entry, raising on tampering; return sorted valid ids."""
        violations: list[str] = []
        ids = self.list_ids()
        for key in ids:
            try:
                self.get(key)
            except (CassetteError, ValueError, TypeError):
                violations.append(key)
        if violations:
            raise CassetteIntegrityError(
                "Cassette integrity verification failed for: " + ", ".join(violations)
            )
        return ids

    def list_ids(self) -> list[str]:
        """Return sorted content addresses visible in the configured backend(s)."""
        found: set[str] = set()
        if self.backend in ("json", "both"):
            found.update(list_json_ids(self.root))
        if self.backend in ("sqlite", "both") and self.db_path is not None:
            found.update(list_sqlite_ids(self.db_path))
        return sorted(found)

    def __len__(self) -> int:
        return len(self.list_ids())

    def __iter__(self):
        return iter(self.list_ids())

    def delete(self, key: _Key) -> None:
        raise CassetteReadOnlyError("CassetteStore is immutable; deletion is forbidden")

    def __repr__(self) -> str:
        return (
            f"CassetteStore(backend={self.backend!r}, root={str(self.root)!r}, "
            f"db_path={str(self.db_path) if self.db_path is not None else None!r})"
        )


__all__ = [
    "CassetteError",
    "CassetteImmutableError",
    "CassetteIntegrityError",
    "CassetteNotFoundError",
    "CassetteReadOnlyError",
    "CassetteStore",
    "compute_cassette_id",
]
