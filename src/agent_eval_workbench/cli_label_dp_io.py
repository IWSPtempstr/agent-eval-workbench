"""Atomic pair I/O, crash recovery, blind projection, and secret guards for label-dp."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.analysis.io_safety import redact_deep
from agent_eval_workbench.cli_common import CLIConfigError, parse_json_document
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_IMMUTABLE_QUEUE_KEYS = (
    "blind_index",
    "sample_id",
    "behavior_name",
    "confirmation_criterion",
    "context_tail",
    "candidate_response",
)


def assert_path_not_link_or_input(path: Path, input_snapshots: Mapping[Path, Any]) -> None:
    """Reject symlinks, hardlinks to inputs, or paths matching any input snapshot."""

    if path.is_symlink():
        raise CLIConfigError(f"output path must not be a symlink: {path}")
    resolved = path.resolve(strict=False)
    for snap_path in input_snapshots:
        if resolved == Path(snap_path).resolve(strict=False):
            raise CLIConfigError(f"refusing to overwrite input path: {path}")
    if path.exists():
        if path.is_dir():
            raise CLIConfigError(f"output path is a directory: {path}")
        st = path.stat()
        for fp in input_snapshots.values():
            if isinstance(fp, tuple) and len(fp) >= 2 and fp[0] == st.st_dev and fp[1] == st.st_ino:
                raise CLIConfigError(f"refusing to overwrite input inode: {path}")


def immutable_queue_projection(row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the immutable fields of a blind queue row for integrity hashing."""

    return {key: row.get(key) for key in _IMMUTABLE_QUEUE_KEYS}


def compute_queue_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute SHA-256 over immutable queue projections."""

    projected = [immutable_queue_projection(row) for row in rows]
    return hashlib.sha256(canonical_json(projected).encode("utf-8")).hexdigest()


def compute_manifest_sha256(meta: Mapping[str, Any]) -> str:
    """Compute SHA-256 over private blind-meta excluding manifest_sha256."""

    payload = {key: value for key, value in meta.items() if key != "manifest_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _assert_no_secrets(payload: Any, redactor: SecretRedactor) -> None:
    if redactor.contains_secret(canonical_json(payload)):
        raise CLIConfigError("secret_leak_blocked: refused to write unredacted secret material")


def atomic_write_json_0600(
    path: Path, payload: Any, *, redactor: SecretRedactor, fsync: bool = True
) -> None:
    """Write JSON atomically with 0600 permissions after verifying zero secret leakage."""

    _assert_no_secrets(payload, redactor)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _validate_blind_pair_docs(queue_doc: Any, meta_doc: Any) -> bool:
    if not isinstance(queue_doc, Mapping) or not isinstance(meta_doc, Mapping):
        return False
    if queue_doc.get("schema_version") != "1.3.0" or meta_doc.get("schema_version") != "1.3.0":
        return False
    rows = queue_doc.get("rows")
    if not isinstance(rows, list):
        return False
    q_gen = queue_doc.get("commit_generation")
    m_gen = meta_doc.get("commit_generation")
    if not isinstance(q_gen, str) or not q_gen or q_gen != m_gen:
        return False
    expected_manifest = meta_doc.get("manifest_sha256")
    if not isinstance(expected_manifest, str) or expected_manifest != compute_manifest_sha256(
        meta_doc
    ):
        return False
    expected_qsha = meta_doc.get("queue_sha256")
    if not isinstance(expected_qsha, str) or expected_qsha != compute_queue_sha256(rows):
        return False
    entries = meta_doc.get("entries")
    if not isinstance(entries, Mapping):
        return False
    row_ids = [row.get("sample_id") for row in rows if isinstance(row, Mapping)]
    return (
        len(row_ids) == len(rows)
        and len(set(row_ids)) == len(rows)
        and set(row_ids) == set(entries.keys())
    )


def _try_load_json(path: Path) -> Any | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return parse_json_document(path)
    except CLIConfigError:
        return None


def _prev_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.prev")


def _cleanup_temp_siblings(path: Path) -> None:
    if not path.parent.is_dir():
        return
    prefix = f".{path.name}."
    for child in path.parent.iterdir():
        if child.name.startswith(prefix) and child.name.endswith(".tmp") and child.is_file():
            child.unlink(missing_ok=True)


def recover_blind_pair(queue_path: Path, meta_path: Path) -> None:
    """Recover or validate a paired blind queue + private meta on startup/pre-export."""

    q_prev, m_prev = _prev_path(queue_path), _prev_path(meta_path)
    q_doc = _try_load_json(queue_path)
    m_doc = _try_load_json(meta_path)
    if q_doc is not None and m_doc is not None and _validate_blind_pair_docs(q_doc, m_doc):
        q_prev.unlink(missing_ok=True)
        m_prev.unlink(missing_ok=True)
        _cleanup_temp_siblings(queue_path)
        _cleanup_temp_siblings(meta_path)
        return
    has_any_current = queue_path.exists() or meta_path.exists()
    has_any_prev = q_prev.exists() or m_prev.exists()
    if not has_any_current and not has_any_prev:
        _cleanup_temp_siblings(queue_path)
        _cleanup_temp_siblings(meta_path)
        return
    qp_doc = _try_load_json(q_prev)
    mp_doc = _try_load_json(m_prev)
    if qp_doc is not None and mp_doc is not None and _validate_blind_pair_docs(qp_doc, mp_doc):
        os.replace(m_prev, meta_path)
        os.replace(q_prev, queue_path)
        _cleanup_temp_siblings(queue_path)
        _cleanup_temp_siblings(meta_path)
        return
    if not has_any_prev:
        if queue_path.exists() ^ meta_path.exists():
            queue_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            _cleanup_temp_siblings(queue_path)
            _cleanup_temp_siblings(meta_path)
            return
        if has_any_current:
            raise CLIConfigError("corrupt blind pair without .prev recovery snapshot")
    raise CLIConfigError("both current blind pair and .prev recovery snapshot are invalid")


def atomic_write_blind_pair(
    queue_path: Path,
    meta_path: Path,
    queue_doc: Mapping[str, Any],
    meta_doc: Mapping[str, Any],
    *,
    redactor: SecretRedactor,
    replace_pair_fn: Any | None = None,
) -> None:
    """Atomically commit blind queue and private metadata with .prev rollback protection."""

    recover_blind_pair(queue_path, meta_path)
    _assert_no_secrets(queue_doc, redactor)
    _assert_no_secrets(meta_doc, redactor)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    q_prev, m_prev = _prev_path(queue_path), _prev_path(meta_path)

    q_fd, q_tmp_name = tempfile.mkstemp(
        prefix=f".{queue_path.name}.", suffix=".tmp", dir=str(queue_path.parent)
    )
    m_fd, m_tmp_name = tempfile.mkstemp(
        prefix=f".{meta_path.name}.", suffix=".tmp", dir=str(meta_path.parent)
    )
    q_tmp, m_tmp = Path(q_tmp_name), Path(m_tmp_name)
    try:
        for tmp_path, fd, doc in ((q_tmp, q_fd, queue_doc), (m_tmp, m_fd, meta_doc)):
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        had_prev = queue_path.is_file() and meta_path.is_file()
        if had_prev:
            os.replace(meta_path, m_prev)
            os.replace(queue_path, q_prev)
        mover = replace_pair_fn or os.replace
        try:
            mover(m_tmp, meta_path)
            mover(q_tmp, queue_path)
        except BaseException:
            if had_prev:
                if m_prev.is_file():
                    os.replace(m_prev, meta_path)
                if q_prev.is_file():
                    os.replace(q_prev, queue_path)
            else:
                meta_path.unlink(missing_ok=True)
                queue_path.unlink(missing_ok=True)
            raise
        os.chmod(meta_path, 0o600)
        os.chmod(queue_path, 0o600)
        q_prev.unlink(missing_ok=True)
        m_prev.unlink(missing_ok=True)
    finally:
        q_tmp.unlink(missing_ok=True)
        m_tmp.unlink(missing_ok=True)


def _truncate_field_text(value: str, max_chars: int = 2000) -> str:
    if len(value) <= max_chars:
        return value
    half = max(1, (max_chars - 32) // 2)
    omitted = len(value) - 2 * half
    return f"{value[:half]}\n...[TRUNCATED {omitted} CHARS]...\n{value[-half:]}"


def project_blind_context(
    instance: Any,
    redactor: SecretRedactor,
    *,
    max_turns: int = 3,
    max_field_chars: int = 2000,
) -> list[dict[str, Any]]:
    """Project at most the trailing 3 prefix steps, redacted and field-capped."""

    raw_steps = [
        step.model_dump(mode="json") if hasattr(step, "model_dump") else dict(step)
        for step in list(getattr(instance, "prefix_messages", ()))[-max_turns:]
    ]
    projected: list[dict[str, Any]] = []
    for raw in raw_steps:
        red = redact_deep(raw, redactor)
        entry: dict[str, Any] = {
            "step_index": red.get("step_index"),
            "role": red.get("role"),
        }
        for key in ("content", "tool_calls", "tool_outputs", "error"):
            val = red.get(key)
            if val is None or val == [] or val == {}:
                continue
            text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            entry[key] = _truncate_field_text(text, max_field_chars)
        projected.append(entry)
    _assert_no_secrets(projected, redactor)
    return projected
