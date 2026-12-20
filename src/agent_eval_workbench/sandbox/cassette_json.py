"""JSON file backend for immutable content-addressed cassette snapshots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from agent_eval_workbench.sandbox.cassette_common import (
    EVAL_JSON_SUFFIX,
    CassetteImmutableError,
    CassetteIntegrityError,
    CassetteNotFoundError,
    canonical_text,
    decode_json_payload,
)


def eval_json_path(root: Path, key: str) -> Path:
    return root / f"{key}{EVAL_JSON_SUFFIX}"


def read_json(root: Path, key: str, *, required: bool) -> dict[str, Any] | None:
    """Read, parse and verify a JSON snapshot once, returning the parsed object."""
    path = eval_json_path(root, key)
    if not path.exists():
        if required:
            raise CassetteNotFoundError(key)
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        if required:
            raise CassetteNotFoundError(key) from exc
        return None
    except (OSError, UnicodeError) as exc:
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: unreadable or invalid UTF-8 JSON file"
        ) from exc
    return decode_json_payload(text, key, context="JSON file")


def write_json(root: Path, key: str, text: str) -> None:
    """Persist an immutable JSON snapshot atomically, rejecting content changes."""
    root.mkdir(parents=True, exist_ok=True)
    target = eval_json_path(root, key)
    if target.exists():
        existing = read_json(root, key, required=True)
        assert existing is not None
        if canonical_text(existing) == text:
            return
        raise CassetteImmutableError(
            f"Cassette entry {key!r} already exists with different immutable content"
        )

    fd, tmp_name = tempfile.mkstemp(dir=str(root), prefix=f".{key[:12]}.", suffix=".tmp")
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


def list_json_ids(root: Path) -> list[str]:
    """Return content ids represented by JSON snapshot files."""
    if not root.exists():
        return []
    found: set[str] = set()
    for path in root.glob(f"*{EVAL_JSON_SUFFIX}"):
        name = path.name
        found.add(name[: -len(EVAL_JSON_SUFFIX)])
    return sorted(found)


__all__ = ["eval_json_path", "list_json_ids", "read_json", "write_json"]
