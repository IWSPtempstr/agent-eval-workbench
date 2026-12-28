"""Hash helpers distinguishing raw file bytes from canonical object hashes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from agent_eval_workbench.schemas.primitives import canonical_json


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes."""

    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 encoded text bytes."""

    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of the exact bytes stored in a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_object_sha256(payload: Any) -> str:
    """Return the SHA-256 hex digest of the canonical JSON encoding of an object."""

    return sha256_text(canonical_json(payload))


__all__ = [
    "canonical_object_sha256",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
]
