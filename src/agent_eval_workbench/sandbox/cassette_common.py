"""Shared cassette storage errors, canonicalization and addressing helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent_eval_workbench.schemas.trajectory import canonical_json

EVAL_JSON_SUFFIX = ".eval.json"
SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")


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


def to_jsonable(value: Any) -> Any:
    """Convert supported Python values into canonical-JSON-compatible data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unsupported cassette payload value type: {type(value).__name__}")


def iso_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_TRAJECTORY_ALIASES = ("trajectories", "traces", "trajectory_irs")


def _has_trajectory_field(data: Mapping[str, Any]) -> bool:
    return any(alias in data for alias in _TRAJECTORY_ALIASES)


def is_bundle_payload(data: Any) -> bool:
    """Return whether ``data`` is a stored EvalBundle-shaped JSON object."""
    return (
        isinstance(data, Mapping)
        and _has_trajectory_field(data)
        and isinstance(data.get("bundle_id"), str)
    )


def looks_like_bundle(data: Any) -> bool:
    """Return whether a payload explicitly identifies itself as an EvalBundle."""
    return isinstance(data, Mapping) and _has_trajectory_field(data)


def canonical_text(data: Any) -> str:
    """Serialize ``data`` canonically, wrapping serialization failures as integrity errors."""
    try:
        return canonical_json(data)
    except (TypeError, ValueError) as exc:
        raise CassetteIntegrityError(f"Cassette payload is not canonical JSON: {exc}") from exc


def compute_cassette_id(payload: Any) -> str:
    """Return the SHA-256 content address for a JSON-serializable payload."""
    data = to_jsonable(payload)
    if is_bundle_payload(data):
        without_id = {key: value for key, value in data.items() if key != "bundle_id"}
        return sha256_text(canonical_text(without_id))
    return sha256_text(canonical_text(data))


def verify_payload_address(key: str, data: Any, *, context: str = "payload") -> None:
    """Require ``data`` to be a JSON object whose content address equals ``key``."""
    if not isinstance(data, Mapping):
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: {context} root must be a JSON object"
        )
    if is_bundle_payload(data):
        without_id = {k: v for k, v in data.items() if k != "bundle_id"}
        if data.get("bundle_id") != key or sha256_text(canonical_text(without_id)) != key:
            raise CassetteIntegrityError(
                f"Cassette integrity check failed for {key!r}: bundle content hash mismatch"
            )
        return
    if sha256_text(canonical_text(data)) != key:
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: content hash mismatch"
        )


def decode_json_payload(text: str, key: str, *, context: str) -> dict[str, Any]:
    """Parse one stored JSON document and verify object root and content address."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: malformed JSON in {context}"
        ) from exc
    if not isinstance(data, dict):
        raise CassetteIntegrityError(
            f"Cassette integrity check failed for {key!r}: {context} root must be a JSON object"
        )
    verify_payload_address(key, data, context=context)
    return data


def normalize_key(
    key: str | Path | BaseModel | Mapping[str, Any],
    compute_hash: Any,
) -> str:
    """Normalize a caller key (model/mapping/path/address) to a content id."""
    if isinstance(key, Mapping):
        candidate = key.get("bundle_id") or key.get("id")
        if isinstance(candidate, str):
            key = candidate
        else:
            raise ValueError("Cassette mapping key must expose a string bundle_id or id")
    elif isinstance(key, BaseModel):
        candidate = getattr(key, "bundle_id", None)
        if isinstance(candidate, str) and candidate:
            key = candidate
        else:
            key = compute_hash(key)
    text = str(key).strip()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    if text.endswith(EVAL_JSON_SUFFIX):
        text = text[: -len(EVAL_JSON_SUFFIX)]
    if "/" in text or "\\" in text:
        text = Path(text).name
    if not text or text in {".", ".."}:
        raise ValueError("Cassette key must be a non-empty content address")
    return text


__all__ = [
    "EVAL_JSON_SUFFIX",
    "SQLITE_SUFFIXES",
    "CassetteError",
    "CassetteImmutableError",
    "CassetteIntegrityError",
    "CassetteNotFoundError",
    "CassetteReadOnlyError",
    "canonical_text",
    "compute_cassette_id",
    "decode_json_payload",
    "is_bundle_payload",
    "iso_now",
    "looks_like_bundle",
    "normalize_key",
    "sha256_text",
    "to_jsonable",
    "verify_payload_address",
]
