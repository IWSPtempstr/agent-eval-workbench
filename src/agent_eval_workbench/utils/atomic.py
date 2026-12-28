"""Atomic same-directory writes preserving permissions and crash-safe cleanup."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor


def _secret_error(message: str) -> Exception:
    try:
        from agent_eval_workbench.cli.common import CLIConfigError

        return CLIConfigError(message)
    except Exception:  # noqa: BLE001 - fall back when called outside CLI context
        return ValueError(message)


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    mode: int | None = None,
    fsync: bool = False,
) -> Path:
    """Write UTF-8 text atomically via same-directory temp file + os.replace.

    When ``fsync=True``, both the temp file and parent directory are synced.
    Dual-file ``.prev`` crash rollback is provided by ``storage.blind_queue``.
    """

    target = Path(path)
    if target.is_symlink():
        raise ValueError("out_path must not be a symlink")
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        if mode is not None:
            os.chmod(tmp_path, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        if mode is not None:
            os.chmod(target, mode)
        if fsync:
            _fsync_dir(parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def assert_redacted_payload(payload: Any, redactor: SecretRedactor | None = None) -> None:
    """Refuse to persist canonical JSON payloads that still look like they contain secrets."""

    active = redactor or SecretRedactor()
    if active.contains_secret(canonical_json(payload)):
        raise _secret_error("secret_leak_blocked: refused to write unredacted secret material")


def atomic_write_json_0600(
    path: str | Path,
    payload: Any,
    *,
    redactor: SecretRedactor | None = None,
    fsync: bool = True,
) -> Path:
    """Write JSON atomically with 0600 permissions after checking for secret leakage."""

    assert_redacted_payload(payload, redactor)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return atomic_write_text(path, text, mode=0o600, fsync=fsync)


__all__ = [
    "assert_redacted_payload",
    "atomic_write_json_0600",
    "atomic_write_text",
]
