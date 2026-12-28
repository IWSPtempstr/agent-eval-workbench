"""Path containment primitives shared across verification and analysis tools."""

from __future__ import annotations

from pathlib import Path


def safe_resolve_under_root(
    root: str | Path,
    relative_path: str | Path,
    *,
    reject_symlink_traversal: bool = True,
) -> Path:
    """Resolve a relative path strictly inside root, rejecting escapes and symlink traversal."""

    text = str(relative_path)
    if not text or "\x00" in text or "\\" in text:
        raise ValueError(f"invalid path under root: {relative_path!r}")
    candidate = Path(text)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise ValueError(f"path escapes root: {relative_path!r}")
    root_path = Path(root)
    current = root_path
    for part in candidate.parts:
        current = current / part
        if reject_symlink_traversal and current.is_symlink():
            raise ValueError(f"path traverses symlink: {relative_path!r}")
    resolved_root = root_path.resolve()
    resolved = current.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"resolved path escapes root: {relative_path!r}") from exc
    return resolved


__all__ = ["safe_resolve_under_root"]
