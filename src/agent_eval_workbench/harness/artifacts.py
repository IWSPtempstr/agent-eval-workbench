"""Content-addressed artifact storage and static-prefix stability guardrails."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.security import SecretLeakError, SecretRedactor

_ARTIFACT_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_FILE_PREFIX = "artifact_"
_DEFAULT_PREVIEW_CHARS = 120


def compute_tool_schema_sha256(tool_schema: Any = ()) -> str:
    """Return the deterministic digest of a JSON-serializable tool schema."""
    return hashlib.sha256(canonical_json(tool_schema).encode("utf-8")).hexdigest()


def compute_static_prefix_sha256(system_prompt: str, tool_schema: Any = ()) -> str:
    """Return the deterministic SHA-256 of the static system prefix and tool schema digest."""
    if not isinstance(system_prompt, str):
        raise TypeError("system_prompt must be a string")
    payload = {
        "system_prompt": system_prompt,
        "tool_schema_sha256": compute_tool_schema_sha256(tool_schema),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class PrefixStabilityViolationError(RuntimeError):
    """Raised when the locked static prefix drifts or mixes in dynamic content."""


class StaticPrefix(StrictImmutableModel):
    system_prompt: str
    tool_schema_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    static_prefix_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ArtifactHandle(StrictImmutableModel):
    artifact_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    char_length: int = Field(ge=0)
    preview: str

    @model_validator(mode="after")
    def _validate_content_address(self) -> ArtifactHandle:
        if self.artifact_id != self.sha256:
            raise ValueError("artifact_id must equal sha256 content address")
        return self


class PrefixStabilityGuard:
    """Locks the static prefix digest and flags any drift or dynamic contamination."""

    def __init__(
        self,
        system_prompt: str,
        tool_schema: Any = (),
        *,
        enforce_static_prefix: bool = True,
    ) -> None:
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string")
        if type(enforce_static_prefix) is not bool:
            raise TypeError("enforce_static_prefix must be a bool")
        self._enforce_static_prefix = enforce_static_prefix
        self._tool_schema_sha256 = compute_tool_schema_sha256(tool_schema)
        self._static_prefix_sha256 = compute_static_prefix_sha256(system_prompt, tool_schema)
        self._stable = True
        self._violations: list[dict[str, Any]] = []
        self._rounds_checked = 0

    @property
    def tool_schema_sha256(self) -> str:
        return self._tool_schema_sha256

    @property
    def static_prefix_sha256(self) -> str:
        return self._static_prefix_sha256

    @property
    def static_prefix_hash_stable(self) -> bool:
        return self._stable

    @property
    def rounds_checked(self) -> int:
        return self._rounds_checked

    @property
    def violations(self) -> tuple[dict[str, Any], ...]:
        return tuple(copy.deepcopy(self._violations))

    def verify(
        self,
        system_prompt: str,
        tool_schema: Any = (),
        *,
        round_index: int | None = None,
    ) -> bool:
        """Verify a round's static prefix; record and optionally raise on drift."""
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string")
        if round_index is not None and (type(round_index) is not int or round_index < 0):
            raise ValueError("round_index must be a non-negative integer or None")
        observed = compute_static_prefix_sha256(system_prompt, tool_schema)
        self._rounds_checked += 1
        if observed == self._static_prefix_sha256:
            return True
        self._stable = False
        violation = {
            "round_index": self._rounds_checked if round_index is None else round_index,
            "expected_sha256": self._static_prefix_sha256,
            "observed_sha256": observed,
            "reason": "static_prefix_drift",
        }
        self._violations.append(violation)
        if self._enforce_static_prefix:
            raise PrefixStabilityViolationError(
                "static prefix drifted at round "
                f"{violation['round_index']}: expected {self._static_prefix_sha256}, "
                f"observed {observed}"
            )
        return False

    def snapshot_state(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "version": 1,
                "tool_schema_sha256": self._tool_schema_sha256,
                "static_prefix_sha256": self._static_prefix_sha256,
                "enforce_static_prefix": self._enforce_static_prefix,
                "static_prefix_hash_stable": self._stable,
                "rounds_checked": self._rounds_checked,
                "violations": self._violations,
            }
        )

    def restore_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("prefix guard state must be a mapping")
        if state.get("version") != 1:
            raise ValueError("unsupported prefix guard state version")
        tool_sha = state.get("tool_schema_sha256")
        prefix_sha = state.get("static_prefix_sha256")
        enforce = state.get("enforce_static_prefix")
        stable = state.get("static_prefix_hash_stable")
        if not isinstance(tool_sha, str) or not _ARTIFACT_ID_PATTERN.match(tool_sha):
            raise ValueError("invalid tool_schema_sha256 in prefix guard state")
        if not isinstance(prefix_sha, str) or not _ARTIFACT_ID_PATTERN.match(prefix_sha):
            raise ValueError("invalid static_prefix_sha256 in prefix guard state")
        if type(enforce) is not bool or type(stable) is not bool:
            raise ValueError("invalid boolean flags in prefix guard state")
        rounds = state.get("rounds_checked")
        if type(rounds) is not int or rounds < 0:
            raise ValueError("invalid rounds_checked in prefix guard state")
        violations_raw = state.get("violations")
        if not isinstance(violations_raw, (list, tuple)):
            raise ValueError("invalid violations in prefix guard state")
        violations: list[dict[str, Any]] = []
        for item in violations_raw:
            if not isinstance(item, Mapping):
                raise ValueError("invalid violation entry in prefix guard state")
            round_index = item.get("round_index")
            expected = item.get("expected_sha256")
            observed = item.get("observed_sha256")
            reason = item.get("reason")
            valid = (
                type(round_index) is int
                and round_index >= 0
                and expected == prefix_sha
                and isinstance(observed, str)
                and bool(_ARTIFACT_ID_PATTERN.match(observed))
                and observed != expected
                and isinstance(reason, str)
                and bool(reason)
            )
            if not valid:
                raise ValueError("invalid violation entry in prefix guard state")
            violations.append(
                {
                    "round_index": round_index,
                    "expected_sha256": expected,
                    "observed_sha256": observed,
                    "reason": reason,
                }
            )
        if stable != (len(violations) == 0):
            raise ValueError("static_prefix_hash_stable contradicts recorded violations")
        self._enforce_static_prefix = enforce
        self._tool_schema_sha256 = tool_sha
        self._static_prefix_sha256 = prefix_sha
        self._stable = stable
        self._rounds_checked = rounds
        self._violations = violations


class ArtifactStore:
    """Stores redacted large tool outputs in memory or under a persistent directory."""

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        redactor: SecretRedactor | None = None,
        preview_chars: int = _DEFAULT_PREVIEW_CHARS,
    ) -> None:
        if type(preview_chars) is not int or preview_chars < 1:
            raise ValueError("preview_chars must be a positive integer")
        self._directory = None if directory is None else Path(directory)
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)
        self._redactor = redactor or SecretRedactor()
        self._preview_chars = preview_chars
        self._contents: dict[str, str] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        if self._directory is not None:
            self._load_directory()

    def put(self, content: str, metadata: Mapping[str, Any] | None = None) -> ArtifactHandle:
        """Redact and store content, returning its content-addressed handle."""
        if not isinstance(content, str):
            raise TypeError("artifact content must be a string")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("artifact metadata must be a mapping")
        redacted = self._redactor.redact_text(content)
        self._redactor.assert_no_secrets(redacted, context="artifact content")
        raw_metadata = self._redactor.redact_obj(dict(metadata)) if metadata is not None else {}
        serialized_metadata = canonical_json(raw_metadata)
        self._redactor.assert_no_secrets(serialized_metadata, context="artifact metadata")
        metadata_clean = json.loads(serialized_metadata)
        digest = hashlib.sha256(redacted.encode("utf-8")).hexdigest()
        self._contents[digest] = redacted
        self._metadata[digest] = metadata_clean
        if self._directory is not None:
            self._write_disk_artifact(digest, redacted, metadata_clean)
        return ArtifactHandle(
            artifact_id=digest,
            sha256=digest,
            char_length=len(redacted),
            preview=redacted[: self._preview_chars],
        )

    def read_artifact(
        self,
        artifact_id: str,
        offset: int = 0,
        limit: int | None = None,
    ) -> str:
        """Read a stored artifact, optionally slicing by character offset and limit."""
        if not isinstance(artifact_id, str):
            raise TypeError("artifact_id must be a string")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")
        if artifact_id not in self._contents:
            raise KeyError(f"unknown artifact_id: {artifact_id}")
        content = self._contents[artifact_id]
        if limit is None:
            return content[offset:]
        return content[offset : offset + limit]

    def snapshot_state(self) -> dict[str, Any]:
        """Return a deep-isolated snapshot suitable for checkpoint rollback."""
        return copy.deepcopy(
            {
                "version": 1,
                "artifacts": {
                    artifact_id: {
                        "content": content,
                        "metadata": self._metadata[artifact_id],
                    }
                    for artifact_id, content in self._contents.items()
                },
            }
        )

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore from a snapshot after validating every entry; rejects secrets."""
        if not isinstance(state, Mapping):
            raise TypeError("artifact store state must be a mapping")
        if state.get("version") != 1:
            raise ValueError("unsupported artifact store state version")
        artifacts_raw = state.get("artifacts")
        if not isinstance(artifacts_raw, Mapping):
            raise ValueError("invalid artifacts in artifact store state")
        new_contents: dict[str, str] = {}
        new_metadata: dict[str, dict[str, Any]] = {}
        for artifact_id, entry in artifacts_raw.items():
            if not isinstance(artifact_id, str) or not _ARTIFACT_ID_PATTERN.match(artifact_id):
                raise ValueError("invalid artifact id in artifact store state")
            if not isinstance(entry, Mapping):
                raise ValueError("invalid artifact entry in artifact store state")
            content = entry.get("content")
            if not isinstance(content, str):
                raise ValueError("invalid artifact content in artifact store state")
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if digest != artifact_id:
                raise ValueError("artifact content does not match content address in state")
            self._assert_state_redacted(content, context="artifact store state content")
            metadata_raw = entry.get("metadata")
            if not isinstance(metadata_raw, Mapping):
                raise ValueError("invalid artifact metadata in artifact store state")
            metadata_copy = copy.deepcopy(dict(metadata_raw))
            try:
                serialized = canonical_json(metadata_copy)
            except (TypeError, ValueError) as exc:
                raise ValueError("artifact metadata is not JSON serializable in state") from exc
            self._assert_state_redacted(serialized, context="artifact store state metadata")
            new_contents[artifact_id] = content
            new_metadata[artifact_id] = metadata_copy

        previous_ids = set(self._contents)
        self._contents = new_contents
        self._metadata = new_metadata
        if self._directory is not None:
            for old_id in previous_ids - set(new_contents):
                self._delete_disk_artifact(old_id)
            for artifact_id, content in new_contents.items():
                self._write_disk_artifact(artifact_id, content, new_metadata[artifact_id])

    def _assert_state_redacted(self, text: str, *, context: str) -> None:
        try:
            self._redactor.assert_no_secrets(text, context=context)
        except SecretLeakError as exc:
            raise ValueError(str(exc)) from exc

    def _content_path(self, artifact_id: str) -> Path:
        assert self._directory is not None
        return self._directory / f"{_FILE_PREFIX}{artifact_id}.txt"

    def _metadata_path(self, artifact_id: str) -> Path:
        assert self._directory is not None
        return self._directory / f"{_FILE_PREFIX}{artifact_id}.json"

    def _write_disk_artifact(
        self,
        artifact_id: str,
        content: str,
        metadata: dict[str, Any],
    ) -> None:
        self._content_path(artifact_id).write_text(content, encoding="utf-8")
        self._metadata_path(artifact_id).write_text(canonical_json(metadata), encoding="utf-8")

    def _delete_disk_artifact(self, artifact_id: str) -> None:
        self._content_path(artifact_id).unlink(missing_ok=True)
        self._metadata_path(artifact_id).unlink(missing_ok=True)

    def _load_directory(self) -> None:
        assert self._directory is not None
        for content_path in sorted(self._directory.glob(f"{_FILE_PREFIX}*.txt")):
            artifact_id = content_path.stem[len(_FILE_PREFIX) :]
            if not _ARTIFACT_ID_PATTERN.match(artifact_id):
                continue
            content = content_path.read_text(encoding="utf-8")
            if hashlib.sha256(content.encode("utf-8")).hexdigest() != artifact_id:
                raise ValueError(f"artifact content digest mismatch: {content_path.name}")
            self._redactor.assert_no_secrets(content, context=f"artifact file {content_path.name}")
            metadata: dict[str, Any] = {}
            metadata_path = self._metadata_path(artifact_id)
            if metadata_path.is_file():
                raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if not isinstance(raw_metadata, Mapping):
                    raise ValueError(f"artifact metadata must be a mapping: {metadata_path.name}")
                serialized = canonical_json(dict(raw_metadata))
                self._redactor.assert_no_secrets(
                    serialized, context=f"artifact metadata file {metadata_path.name}"
                )
                metadata = json.loads(serialized)
            self._contents[artifact_id] = content
            self._metadata[artifact_id] = metadata


__all__ = [
    "ArtifactHandle",
    "ArtifactStore",
    "PrefixStabilityGuard",
    "PrefixStabilityViolationError",
    "StaticPrefix",
    "compute_static_prefix_sha256",
    "compute_tool_schema_sha256",
]
