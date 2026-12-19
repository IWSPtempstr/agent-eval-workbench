"""Content-addressed immutable cassette storage for eval bundles.

Stores ``EvalBundle``-compatible JSON payloads as immutable ``<sha256>.eval.json``
files and/or rows in a SQLite database. Every persisted payload is passed through
:class:`~agent_eval_workbench.security.SecretRedactor` before hashing/writing and
is re-verified against its SHA-256 content address on every read.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent_eval_workbench.schemas.trajectory import EvalBundle, canonical_json
from agent_eval_workbench.security import (
    REDACTED_TOKEN,
    SecretLeakError,
    SecretRedactor,
)

_EVAL_JSON_SUFFIX = ".eval.json"
_SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
_BACKEND_ALIASES: dict[str, str] = {
    "json": "json",
    "file": "json",
    "files": "json",
    "filesystem": "json",
    "eval_json": "json",
    "eval-json": "json",
    "jsonl": "json",
    "sqlite": "sqlite",
    "sqlite3": "sqlite",
    "db": "sqlite",
    "database": "sqlite",
    "both": "both",
    "dual": "both",
    "hybrid": "both",
    "json+sqlite": "both",
}


class CassetteError(RuntimeError):
    """Base error for cassette storage failures."""


class CassetteIntegrityError(CassetteError, ValueError):
    """Raised when a stored payload fails content-address or schema verification."""


class CassetteNotFoundError(CassetteError, KeyError):
    """Raised when a requested content address is not present in the store."""


class CassetteImmutableError(CassetteIntegrityError):
    """Raised when a write would overwrite or mutate an existing snapshot."""


class CassetteReadOnlyError(CassetteError, PermissionError):
    """Raised when a write is attempted against a read-only store."""


def compute_cassette_id(payload: Any) -> str:
    """Return the SHA-256 content address for a JSON-serializable payload."""
    data = _to_jsonable(payload)
    if _is_bundle_payload(data):
        without_id = {key: value for key, value in data.items() if key != "bundle_id"}
        return hashlib.sha256(canonical_json(without_id).encode("utf-8")).hexdigest()
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    # Fail closed on unsupported objects rather than emitting non-canonical JSON.
    raise TypeError(f"Unsupported cassette payload value type: {type(value).__name__}")


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_bundle_payload(data: Any) -> bool:
    return (
        isinstance(data, Mapping)
        and "trajectories" in data
        and isinstance(data.get("bundle_id"), str)
    )


class CassetteStore:
    """Immutable content-addressed store for cassette / eval bundle snapshots.

    Parameters
    ----------
    path:
        Store directory for ``json``/``both`` backends, or the SQLite database
        file for ``sqlite`` when it ends with ``.db``/``.sqlite``/``.sqlite3``.
    backend:
        ``"json"`` (default), ``"sqlite"`` or ``"both"``.
    db_path / sqlite_path:
        Override the SQLite database location for ``sqlite``/``both`` backends.
    read_only:
        Refuse all writes when true.
    redactor:
        Optional custom :class:`SecretRedactor`; defaults to environment-aware
        redaction with any ``extra_literals`` registered as well.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        backend: str | None = None,
        root: str | os.PathLike[str] | None = None,
        root_dir: str | os.PathLike[str] | None = None,
        directory: str | os.PathLike[str] | None = None,
        store_dir: str | os.PathLike[str] | None = None,
        db_path: str | os.PathLike[str] | None = None,
        sqlite_path: str | os.PathLike[str] | None = None,
        database: str | os.PathLike[str] | None = None,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        readonly: bool | None = None,
        extra_literals: Iterable[str] = (),
    ) -> None:
        candidate = (
            path
            if path is not None
            else next(
                (
                    item
                    for item in (
                        root,
                        root_dir,
                        directory,
                        store_dir,
                        db_path,
                        sqlite_path,
                        database,
                    )
                    if item is not None
                ),
                None,
            )
        )
        if candidate is None:
            raise ValueError("CassetteStore requires a directory or SQLite database path")

        chosen_backend = backend
        if chosen_backend is None:
            suffix = Path(candidate).suffix.lower()
            chosen_backend = "sqlite" if suffix in _SQLITE_SUFFIXES else "json"
        normalized = _BACKEND_ALIASES.get(chosen_backend.strip().lower())
        if normalized is None:
            raise ValueError(f"Unsupported cassette backend: {chosen_backend!r}")

        explicit_db = db_path or sqlite_path or database
        path_obj = Path(candidate).expanduser()
        if normalized == "sqlite":
            if path_obj.suffix.lower() in _SQLITE_SUFFIXES:
                resolved_db = Path(explicit_db) if explicit_db is not None else path_obj
                resolved_root = resolved_db.parent
            else:
                resolved_root = path_obj
                resolved_db = (
                    Path(explicit_db) if explicit_db is not None else path_obj / "cassette.sqlite3"
                )
        elif normalized == "both":
            resolved_root = path_obj
            resolved_db = (
                Path(explicit_db) if explicit_db is not None else resolved_root / "cassette.sqlite3"
            )
        else:
            resolved_root = path_obj
            resolved_db = None

        self.backend = normalized
        self.root = resolved_root
        self.root_dir = resolved_root
        self.store_dir = resolved_root
        self.db_path = resolved_db
        self.sqlite_path = resolved_db
        self.path = resolved_db if normalized == "sqlite" else resolved_root
        self.read_only = bool(read_only if readonly is None else readonly)
        self.readonly = self.read_only
        self.redactor = redactor or SecretRedactor(extra_literals)

    # ------------------------------------------------------------------
    # Constructors / helpers
    # ------------------------------------------------------------------
    @classmethod
    def json_store(
        cls,
        root: str | os.PathLike[str],
        *,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        extra_literals: Iterable[str] = (),
    ) -> CassetteStore:
        return cls(
            root,
            backend="json",
            redactor=redactor,
            read_only=read_only,
            extra_literals=extra_literals,
        )

    @classmethod
    def sqlite_store(
        cls,
        db_path: str | os.PathLike[str],
        *,
        redactor: SecretRedactor | None = None,
        read_only: bool = False,
        extra_literals: Iterable[str] = (),
    ) -> CassetteStore:
        return cls(
            db_path,
            backend="sqlite",
            redactor=redactor,
            read_only=read_only,
            extra_literals=extra_literals,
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
    ) -> CassetteStore:
        return cls(
            root,
            backend="both",
            db_path=db_path,
            redactor=redactor,
            read_only=read_only,
            extra_literals=extra_literals,
        )

    @staticmethod
    def compute_content_hash(payload: Any) -> str:
        return compute_cassette_id(payload)

    # ------------------------------------------------------------------
    # Serialization / addressing
    # ------------------------------------------------------------------
    def _sanitize(self, payload: Any) -> tuple[Any, str]:
        data = _to_jsonable(payload)
        data = self.redactor.redact_obj(data)
        data = copy.deepcopy(data)
        if isinstance(payload, EvalBundle) or (
            isinstance(payload, Mapping) and {"trajectories", "bundle_id"} <= set(payload)
        ):
            computed = _sha256_text(
                canonical_json({k: v for k, v in data.items() if k != "bundle_id"})
            )
            data["bundle_id"] = computed
        text = canonical_json(data)
        try:
            self.redactor.assert_no_secrets(text, context="cassette payload")
        except SecretLeakError as exc:  # pragma: no cover - defensive fail-closed path
            raise CassetteError("Unredacted secret refused before cassette persistence") from exc
        if REDACTED_TOKEN in text and self.redactor.contains_secret(text):
            raise CassetteIntegrityError("Redacted cassette payload still contains a secret")
        address = compute_cassette_id(data)
        return data, address

    def _address_for(self, data: Any) -> str:
        return compute_cassette_id(data)

    def _expected_hashes(self, data: Any) -> tuple[str, str | None]:
        full_hash = _sha256_text(canonical_json(data))
        recon_hash: str | None = None
        if _is_bundle_payload(data):
            without_id = {key: value for key, value in data.items() if key != "bundle_id"}
            recon_hash = _sha256_text(canonical_json(without_id))
        return full_hash, recon_hash

    def _verify_payload(self, key: str, data: Any) -> None:
        full_hash, recon_hash = self._expected_hashes(data)
        if key == full_hash:
            return
        if _is_bundle_payload(data):
            if key == recon_hash and data.get("bundle_id") == key:
                return
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: content hash mismatch"
        )

    def _normalize_key(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> str:
        if isinstance(key, Mapping):
            candidate = key.get("bundle_id") or key.get("id")
            if isinstance(candidate, str):
                key = candidate
        elif isinstance(key, BaseModel):
            candidate = getattr(key, "bundle_id", None)
            if isinstance(candidate, str):
                key = candidate
            else:
                key = self.compute_content_hash(key)
        text = str(key).strip()
        if text.startswith("sha256:"):
            text = text[len("sha256:") :]
        if text.endswith(_EVAL_JSON_SUFFIX):
            text = text[: -len(_EVAL_JSON_SUFFIX)]
        if os.sep in text or (os.altsep and os.altsep in text):
            text = Path(text).name
        if not text:
            raise ValueError("Cassette key must be a non-empty content address")
        return text

    def _eval_json_path(self, key: str) -> Path:
        return self.root / f"{key}{_EVAL_JSON_SUFFIX}"

    def path_for(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> Path:
        normalized = self._normalize_key(key)
        if self.backend == "sqlite":
            assert self.db_path is not None
            return self.db_path
        return self._eval_json_path(normalized)

    def _check_writable(self) -> None:
        if self.read_only:
            raise CassetteReadOnlyError("CassetteStore is read-only; mutation is forbidden")

    # ------------------------------------------------------------------
    # SQLite backend
    # ------------------------------------------------------------------
    def _sqlite_connect(self) -> sqlite3.Connection:
        if self.db_path is None:
            raise CassetteError("SQLite backend is not configured")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bundles (
                bundle_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        return conn

    def _write_sqlite(self, key: str, text: str) -> None:
        with self._sqlite_connect() as conn:
            existing = conn.execute(
                "SELECT payload FROM bundles WHERE bundle_id = ?", (key,)
            ).fetchone()
            if existing is not None:
                try:
                    existing_data = json.loads(existing[0])
                    self._verify_payload(key, existing_data)
                except (json.JSONDecodeError, CassetteIntegrityError) as exc:
                    raise CassetteImmutableError(
                        f"Existing cassette entry {key!r} is corrupt or immutable"
                    ) from exc
                if existing[0] == text:
                    return
                raise CassetteImmutableError(
                    f"Cassette entry {key!r} already exists with different immutable content"
                )
            conn.execute(
                "INSERT INTO bundles (bundle_id, content_hash, payload, created_at) "
                "VALUES (?, ?, ?, ?)",
                (key, key, text, _iso_now()),
            )

    def _read_sqlite(self, key: str, *, required: bool) -> dict[str, Any] | None:
        if self.db_path is None or not self.db_path.exists():
            if required:
                raise CassetteNotFoundError(key)
            return None
        with self._sqlite_connect() as conn:
            row = conn.execute(
                "SELECT bundle_id, content_hash, payload FROM bundles WHERE bundle_id = ?",
                (key,),
            ).fetchone()
        if row is None:
            if required:
                raise CassetteNotFoundError(key)
            return None
        stored_id, stored_hash, text = row
        if stored_id != key or stored_hash != key:
            raise CassetteIntegrityError(
                f"Cassette integrity check failed for {key!r}: address metadata tampered"
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CassetteIntegrityError(
                f"Cassette integrity check failed for {key!r}: malformed JSON"
            ) from exc
        self._verify_payload(key, data)
        if canonical_json(data) != canonical_json(json.loads(text)):
            raise CassetteIntegrityError(
                f"Cassette integrity check failed for {key!r}: non-canonical payload"
            )
        return data

    # ------------------------------------------------------------------
    # JSON backend
    # ------------------------------------------------------------------
    def _write_json(self, key: str, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self._eval_json_path(key)
        if target.exists():
            # Verify existing snapshot before deciding whether rewrite is a no-op.
            self._read_json(key, required=True)
            existing_canonical = self._verify_json_file(target, key)
            if existing_canonical == text:
                return
            raise CassetteImmutableError(
                f"Cassette entry {key!r} already exists with different immutable content"
            )
        fd, tmp_name = tempfile.mkstemp(dir=str(self.root), prefix=f".{key[:12]}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        try:
            os.chmod(target, 0o444)
        except OSError:  # pragma: no cover - platform best effort
            pass

    def _verify_json_file(self, path: Path, key: str) -> str:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CassetteIntegrityError(
                f"Cassette integrity check failed for {key!r}: unreadable file"
            ) from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CassetteIntegrityError(
                f"Cassette integrity check failed for {key!r}: malformed JSON"
            ) from exc
        self._verify_payload(key, data)
        return canonical_json(data)

    def _read_json(self, key: str, *, required: bool) -> dict[str, Any] | None:
        path = self._eval_json_path(key)
        if not path.exists():
            if required:
                raise CassetteNotFoundError(key)
            return None
        self._verify_json_file(path, key)
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def put(
        self,
        payload: EvalBundle | Mapping[str, Any] | Any,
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
        text = canonical_json(data)
        if self.backend in ("json", "both"):
            self._write_json(key_norm, text)
        if self.backend in ("sqlite", "both"):
            self._write_sqlite(key_norm, text)
        return key_norm

    # Common naming aliases for callers/adapters.
    save = put
    store = put
    write = put
    add = put
    put_bundle = put
    save_bundle = put

    def get(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> dict[str, Any]:
        """Load and integrity-check a stored bundle payload."""
        normalized = self._normalize_key(key)
        json_data: dict[str, Any] | None = None
        sqlite_data: dict[str, Any] | None = None
        if self.backend in ("json", "both"):
            json_data = self._read_json(normalized, required=self.backend == "json")
        if self.backend in ("sqlite", "both"):
            sqlite_data = self._read_sqlite(normalized, required=self.backend == "sqlite")
        if self.backend == "both" and json_data is not None and sqlite_data is not None:
            if canonical_json(json_data) != canonical_json(sqlite_data):
                raise CassetteIntegrityError(
                    f"Cassette JSON and SQLite copies disagree for {normalized!r}"
                )
        result = json_data if json_data is not None else sqlite_data
        if result is None:
            raise CassetteNotFoundError(normalized)
        return copy.deepcopy(result)

    load = get
    read = get
    fetch = get
    get_bundle = get
    load_bundle = get
    read_bundle = get

    def get_model(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> EvalBundle:
        """Load a payload and validate it as an :class:`EvalBundle`."""
        return EvalBundle.model_validate(self.get(key))

    def exists(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> bool:
        normalized = self._normalize_key(key)
        if self.backend in ("json", "both") and self._eval_json_path(normalized).exists():
            return True
        if (
            self.backend in ("sqlite", "both")
            and self.db_path is not None
            and self.db_path.exists()
        ):
            with self._sqlite_connect() as conn:
                row = conn.execute(
                    "SELECT 1 FROM bundles WHERE bundle_id = ?", (normalized,)
                ).fetchone()
                if row is not None:
                    return True
        return False

    __contains__ = exists

    def verify(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> bool:
        """Return True if a stored entry exists and passes integrity verification."""
        try:
            self.get(key)
        except (CassetteNotFoundError, CassetteIntegrityError):
            return False
        return True

    def verify_all(self) -> list[str]:
        """Verify every stored entry, raising on tampering; return sorted valid ids."""
        violations: list[str] = []
        ids = self.list_ids()
        for key in ids:
            try:
                self.get(key)
            except (CassetteNotFoundError, CassetteIntegrityError):
                violations.append(key)
        if violations:
            raise CassetteIntegrityError(
                "Cassette integrity verification failed for: " + ", ".join(violations)
            )
        return ids

    def list_ids(self) -> list[str]:
        """Return sorted content addresses visible in the configured backend(s)."""
        found: set[str] = set()
        if self.backend in ("json", "both") and self.root.exists():
            for path in self.root.glob(f"*{_EVAL_JSON_SUFFIX}"):
                name = path.name
                found.add(name[: -len(_EVAL_JSON_SUFFIX)])
        if (
            self.backend in ("sqlite", "both")
            and self.db_path is not None
            and self.db_path.exists()
        ):
            with self._sqlite_connect() as conn:
                rows = conn.execute("SELECT bundle_id FROM bundles").fetchall()
            found.update(row[0] for row in rows)
        return sorted(found)

    list_bundles = list_ids
    keys = list_ids
    list = list_ids

    def __len__(self) -> int:
        return len(self.list_ids())

    def __iter__(self):
        return iter(self.list_ids())

    def delete(self, key: str | os.PathLike[str] | BaseModel | Mapping[str, Any]) -> None:
        raise CassetteReadOnlyError("CassetteStore is immutable; deletion is forbidden")

    remove = delete
    pop = delete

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
