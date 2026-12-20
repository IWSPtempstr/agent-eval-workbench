"""SQLite backend for immutable content-addressed cassette snapshots."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

from agent_eval_workbench.sandbox.cassette_common import (
    CassetteError,
    CassetteImmutableError,
    CassetteIntegrityError,
    CassetteNotFoundError,
    canonical_text,
    decode_json_payload,
    iso_now,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bundles (
    bundle_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = "file:" + quote(str(db_path.resolve()), safe="/") + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _connect_write(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(_SCHEMA)
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def _read_row_readonly(db_path: Path, key: str, *, required: bool) -> tuple[str, str, str] | None:
    if not db_path.exists():
        if required:
            raise CassetteNotFoundError(key)
        return None
    try:
        with closing(_connect_readonly(db_path)) as conn:
            row = conn.execute(
                "SELECT bundle_id, content_hash, payload FROM bundles WHERE bundle_id = ?",
                (key,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise CassetteIntegrityError(
            f"Cassette storage error for {key!r}: invalid SQLite cassette database or schema"
        ) from exc
    if row is None:
        if required:
            raise CassetteNotFoundError(key)
        return None
    return str(row[0]), str(row[1]), str(row[2])


def read_sqlite(db_path: Path, key: str, *, required: bool) -> dict[str, Any] | None:
    """Read and fully verify one SQLite snapshot without modifying the database."""
    row = _read_row_readonly(db_path, key, required=required)
    if row is None:
        return None
    stored_id, stored_hash, text = row
    if stored_id != key or stored_hash != key:
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: address metadata tampered"
        )
    return decode_json_payload(text, key, context="SQLite payload")


def write_sqlite(db_path: Path, key: str, text: str) -> None:
    """Insert an immutable snapshot; existing rows are fully verified before reuse."""
    try:
        with closing(_connect_write(db_path)) as conn:
            with conn:
                existing = conn.execute(
                    "SELECT bundle_id, content_hash, payload FROM bundles WHERE bundle_id = ?",
                    (key,),
                ).fetchone()
                if existing is not None:
                    stored_id, stored_hash, existing_text = (
                        str(existing[0]),
                        str(existing[1]),
                        str(existing[2]),
                    )
                    try:
                        if stored_id != key or stored_hash != key:
                            raise CassetteIntegrityError("address metadata mismatch")
                        existing_data = decode_json_payload(
                            existing_text, key, context="SQLite payload"
                        )
                        if canonical_text(existing_data) == text:
                            return
                    except CassetteIntegrityError as exc:
                        raise CassetteImmutableError(
                            f"Existing cassette entry {key!r} is corrupt or immutable: {exc}"
                        ) from exc
                    raise CassetteImmutableError(
                        f"Cassette entry {key!r} already exists with different immutable content"
                    )
                conn.execute(
                    "INSERT INTO bundles (bundle_id, content_hash, payload, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (key, key, text, iso_now()),
                )
    except CassetteError:
        raise
    except sqlite3.Error as exc:
        raise CassetteIntegrityError(
            f"Cassette storage error for {key!r}: cannot persist SQLite snapshot"
        ) from exc


def sqlite_exists(db_path: Path, key: str) -> bool:
    """Return whether ``key`` exists, reading the database in ``mode=ro`` only."""
    if not db_path.exists():
        return False
    try:
        with closing(_connect_readonly(db_path)) as conn:
            row = conn.execute("SELECT 1 FROM bundles WHERE bundle_id = ?", (key,)).fetchone()
    except sqlite3.Error as exc:
        raise CassetteIntegrityError(
            f"Cassette storage error for {key!r}: invalid SQLite cassette database or schema"
        ) from exc
    return row is not None


def list_sqlite_ids(db_path: Path) -> list[str]:
    """Return content ids stored in SQLite, opening the file read-only."""
    if not db_path.exists():
        return []
    try:
        with closing(_connect_readonly(db_path)) as conn:
            rows = conn.execute("SELECT bundle_id FROM bundles").fetchall()
    except sqlite3.Error as exc:
        raise CassetteIntegrityError(
            "Cassette storage error: invalid SQLite cassette database or schema"
        ) from exc
    return sorted(str(row[0]) for row in rows)


__all__ = [
    "list_sqlite_ids",
    "read_sqlite",
    "sqlite_exists",
    "write_sqlite",
]
