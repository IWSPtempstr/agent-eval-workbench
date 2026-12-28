"""Path safety guards and deep JSON-aware secret redaction for analysis tools."""

from __future__ import annotations

import errno
import json
import os
import stat
from pathlib import Path
from typing import Any

from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.utils.redaction import redact_deep

_SENSITIVE_EXACT_NAMES = frozenset({".env", "id_rsa", "id_ed25519"})
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".netrc")


class AnalysisError(RuntimeError):
    """Structured analysis error whose message is always redacted."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.code = str(code)
        safe_message = (redactor or SecretRedactor()).redact_text(str(message))
        self.message = safe_message
        super().__init__(safe_message)


def is_sensitive_filename(name: str | Path) -> bool:
    """Return True when a basename matches a sensitive credential pattern."""

    lowered = Path(str(name)).name.casefold()
    if lowered in _SENSITIVE_EXACT_NAMES:
        return True
    if lowered.startswith(".env."):
        return True
    return lowered.endswith(_SENSITIVE_SUFFIXES)


def is_sensitive_path(path: str | Path) -> bool:
    """Alias for checking the basename of a path."""

    return is_sensitive_filename(path)


def validate_root_dir(root_dir: str | Path | None) -> Path | None:
    """Validate an optional containment root directory."""

    if root_dir is None:
        return None
    raw = Path(root_dir)
    try:
        info = os.lstat(raw)
    except OSError as exc:
        raise AnalysisError("invalid_root_dir", "root directory does not exist") from exc
    if stat.S_ISLNK(info.st_mode) or os.path.islink(raw):
        raise AnalysisError("invalid_root_dir", "root directory must not be a symlink")
    if not stat.S_ISDIR(info.st_mode):
        raise AnalysisError("invalid_root_dir", "root path must be a real directory")
    try:
        return raw.resolve(strict=True)
    except OSError as exc:
        raise AnalysisError("invalid_root_dir", "root directory cannot be resolved") from exc


def _reject_sensitive(raw_path: Path) -> None:
    if is_sensitive_filename(raw_path):
        raise AnalysisError("sensitive_path", "sensitive credential path names are rejected")


def _resolve_under_root(candidate: Path, root_real: Path) -> Path:
    parent = candidate.parent if str(candidate.parent) else Path(".")
    try:
        parent_real = parent.resolve(strict=True)
    except OSError as exc:
        raise AnalysisError("path_outside_root", "candidate parent cannot be resolved") from exc
    resolved = parent_real / candidate.name
    if not resolved.is_relative_to(root_real):
        raise AnalysisError("path_outside_root", "candidate path escapes root_dir")
    if is_sensitive_filename(resolved):
        raise AnalysisError("sensitive_path", "sensitive credential path names are rejected")
    return resolved


def _open_error(exc: OSError) -> AnalysisError:
    if exc.errno == errno.ELOOP:
        return AnalysisError("symlink_not_allowed", "symlink target files are rejected")
    if exc.errno == errno.ENOENT:
        return AnalysisError("file_not_found", "requested file was not found")
    if exc.errno == errno.EISDIR:
        return AnalysisError("not_regular_file", "requested path is not a regular file")
    if exc.errno == errno.EACCES:
        return AnalysisError("permission_denied", "permission denied reading file")
    return AnalysisError("open_failed", "unable to open requested file")


def resolve_and_read_json(path: str | Path, *, root_dir: Path | None = None) -> tuple[Path, Any]:
    """Read one regular UTF-8 JSON file through a single fd with safety checks."""

    try:
        text_path = os.fspath(path)
    except TypeError as exc:
        raise AnalysisError("invalid_path", "path must be a string or PathLike") from exc
    if not isinstance(text_path, str) or not text_path or "\x00" in text_path:
        raise AnalysisError("invalid_path", "path must be a non-empty string without NUL bytes")
    raw_candidate = Path(text_path)
    _reject_sensitive(raw_candidate)

    root_real = validate_root_dir(root_dir) if root_dir is not None else None
    open_target = raw_candidate
    if root_real is not None:
        open_target = _resolve_under_root(raw_candidate, root_real)

    try:
        fd = os.open(open_target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise _open_error(exc) from exc

    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise AnalysisError("not_regular_file", "requested path is not a regular file")
        if root_real is not None:
            real_candidate = Path(os.path.realpath(open_target))
            if not real_candidate.is_relative_to(root_real):
                raise AnalysisError("path_outside_root", "candidate path escapes root_dir")
            if is_sensitive_filename(real_candidate):
                raise AnalysisError(
                    "sensitive_path", "sensitive credential path names are rejected"
                )
        try:
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                fd = -1
                content = handle.read()
        except UnicodeDecodeError as exc:
            raise AnalysisError("invalid_utf8", "file is not valid UTF-8") from exc
        except OSError as exc:
            raise AnalysisError("read_failed", "unable to read requested file") from exc
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass

    resolved = Path(os.path.realpath(open_target))
    _reject_sensitive(resolved)
    try:
        document = json.loads(content)
    except (json.JSONDecodeError, ValueError) as exc:
        raise AnalysisError("invalid_json", "file does not contain valid JSON") from exc
    return resolved, document


__all__ = [
    "AnalysisError",
    "is_sensitive_filename",
    "is_sensitive_path",
    "redact_deep",
    "resolve_and_read_json",
    "validate_root_dir",
]
