"""Shared deterministic text renderer, operator policy guard, and Law 3/4 path safety."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli.common import CLIConfigError
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
PROTECTED_PATH_PREFIXES: tuple[str, ...] = (
    "src/",
    "tests/",
    "scripts/",
    "examples/",
    "docs/specs/",
    ".github/",
    ".git/",
)
ALLOWED_INSTRUCTION_SUFFIXES = frozenset({".md", ".txt"})
DEFAULT_MAX_TOTAL_CHARS = 16_000
DEFAULT_MAX_NET_DELTA_CHARS = 2_000
DEFAULT_NEAR_LIMIT_RATIO = Decimal("0.90")
_DEFAULT_MAX_LINES_SKILL = 200
_DEFAULT_MAX_LINES_OTHER = 500


class RetroPatchError(CLIConfigError):
    """Fail-closed RetroPatch validation error with a stable machine code."""

    def __init__(self, code: str, message: str) -> None:
        self.error_code = str(code)
        self.message = SecretRedactor().redact_text(str(message))
        super().__init__(self.message)


def normalize_instruction_text(text: str) -> str:
    """Normalize UTF-8 text to LF and a single trailing LF (empty stays empty)."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized:
        return ""
    return normalized.rstrip("\n") + "\n"


def _normalize_block(text: str) -> str:
    block = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not block.strip():
        raise RetroPatchError("invalid_operation", "operation content is empty after normalization")
    return block


def _unique_positions(text: str, anchor: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        found = text.find(anchor, start)
        if found < 0:
            break
        positions.append(found)
        start = found + 1
    return positions


def _overlapping(span: tuple[int, int], edited: Sequence[tuple[int, int]]) -> bool:
    start, end = span
    for e_start, e_end in edited:
        if start == end:
            if e_start < start < e_end or (e_start == e_end == start):
                return True
        elif start < e_end and end > e_start:
            return True
    return False


def _shift_edited(
    edited: list[tuple[int, int]], start: int, end: int, new_len: int
) -> list[tuple[int, int]]:
    delta = new_len - (end - start)
    shifted: list[tuple[int, int]] = []
    for e_start, e_end in edited:
        if e_start >= end:
            shifted.append((e_start + delta, e_end + delta))
        elif e_end <= start:
            shifted.append((e_start, e_end))
        else:
            shifted.append((start, start + new_len))
    new_span = (start, start + new_len) if new_len > 0 else (start, start)
    shifted.append(new_span)
    return shifted


def render_operations(prev_text: str, operations: Sequence[Any]) -> str:
    """Deterministically apply operations to one normalized target and return normalized text."""

    current = normalize_instruction_text(prev_text)
    edited: list[tuple[int, int]] = []
    seen_anchors: set[str] = set()
    for operation in operations:
        anchor = operation.anchor_text
        if anchor is not None:
            if anchor in seen_anchors:
                raise RetroPatchError("duplicate_anchor", "anchor_text reused across operations")
            seen_anchors.add(anchor)
        if operation.op == "add":
            block = _normalize_block(operation.content or "")
            if anchor is None:
                if not current:
                    current = block + "\n"
                    edited.append((0, len(current)))
                else:
                    start = len(current)
                    current = current + block + "\n"
                    edited.append((start, len(current)))
                continue
            positions = _unique_positions(current, anchor)
            if not positions:
                raise RetroPatchError("missing_anchor", "add anchor not found in target")
            if len(positions) > 1:
                raise RetroPatchError("duplicate_anchor", "add anchor must be unique")
            pos = positions[0] + len(anchor)
            if _overlapping((pos, pos), edited):
                raise RetroPatchError("overlapping_edit", "add anchor overlaps prior edit")
            if anchor.endswith("\n"):
                insertion = block + "\n"
                adjusted = [(s, e) for s, e in edited if not (s == e == pos)]
                edited = _shift_edited(adjusted, pos, pos, len(insertion))
                current = normalize_instruction_text(current[:pos] + insertion + current[pos:])
            elif pos < len(current) and current[pos] == "\n":
                insert_at = pos + 1
                insertion = block + "\n"
                adjusted = [(s, e) for s, e in edited if not (s == e == insert_at)]
                edited = _shift_edited(adjusted, insert_at, insert_at, len(insertion))
                current = normalize_instruction_text(
                    current[:insert_at] + insertion + current[insert_at:]
                )
            else:
                insertion = "\n" + block + "\n"
                edited = _shift_edited(edited, pos, pos, len(insertion))
                current = normalize_instruction_text(current[:pos] + insertion + current[pos:])
            continue
        if not anchor:
            raise RetroPatchError("missing_anchor", f"{operation.op} requires anchor_text")
        positions = _unique_positions(current, anchor)
        if not positions:
            raise RetroPatchError("missing_anchor", f"{operation.op} anchor not found in target")
        if len(positions) > 1:
            raise RetroPatchError("duplicate_anchor", f"{operation.op} anchor must be unique")
        start = positions[0]
        end = start + len(anchor)
        if _overlapping((start, end), edited):
            raise RetroPatchError("overlapping_edit", "operation anchor overlaps a prior edit")
        if operation.op == "remove":
            new_current = current[:start] + current[end:]
            edited = _shift_edited(edited, start, end, 0)
        else:
            block = _normalize_block(operation.content or "")
            new_current = current[:start] + block + current[end:]
            edited = _shift_edited(edited, start, end, len(block))
        current = normalize_instruction_text(new_current)
    return current


render_retro_patch = render_operations


def compute_policy_sha256(policy: Mapping[str, Any]) -> str:
    """Canonical hash of operator policy payload excluding its self digest."""

    data = {key: value for key, value in policy.items() if key != "policy_sha256"}
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def is_protected_relative_path(path_text: str) -> bool:
    """Return whether a normalized relative path is hard-excluded by Law 4."""

    if not isinstance(path_text, str) or not path_text.strip():
        return True
    lowered = path_text.replace("\\", "/")
    while lowered.startswith("./"):
        lowered = lowered[2:]
    folded = lowered.casefold()
    return any(
        folded.startswith(prefix) or folded == prefix.rstrip("/")
        for prefix in PROTECTED_PATH_PREFIXES
    )


def is_safe_instruction_target(path_text: str) -> tuple[bool, str]:
    """Validate exact relative target path shape, suffix, and protected exclusions."""

    if not isinstance(path_text, str) or not path_text or "\x00" in path_text:
        return False, "invalid_target_path"
    if path_text.startswith("/") or "\\" in path_text:
        return False, "invalid_target_path"
    parts = path_text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False, "invalid_target_path"
    if any(ch in path_text for ch in "*?[]"):
        return False, "invalid_target_path"
    if is_protected_relative_path(path_text):
        return False, "protected_path"
    if Path(path_text).suffix.lower() not in ALLOWED_INSTRUCTION_SUFFIXES:
        return False, "non_instruction_extension"
    return True, "ok"


@dataclass(frozen=True)
class OperatorPolicy:
    """Loaded, self-verified operator policy bound to one workspace and registry."""

    source_path: Path
    policy_sha256: str
    workspace_root: Path
    workspace_root_id: str
    registry_path: Path
    target_allowlist: tuple[str, ...]
    max_delta_cps: Decimal | None
    min_repaired_flips: int
    max_total_lines: int | None
    max_total_chars: int
    max_net_delta_chars: int
    near_limit_ratio: Decimal
    raw: dict[str, Any]


def safe_open_read_bytes(path: Path, *, label: str) -> bytes:
    """Open a regular non-symlink file with O_NOFOLLOW and read raw bytes."""

    if not isinstance(path, Path):
        path = Path(path)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise RetroPatchError("file_not_found", f"{label} not found") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RetroPatchError("symlink_not_allowed", f"{label} must not be a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise RetroPatchError("not_regular_file", f"{label} must be a regular file")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise RetroPatchError("open_failed", f"unable to open {label}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise RetroPatchError("not_regular_file", f"{label} must be a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _parse_policy_threshold(value: Any, name: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RetroPatchError("invalid_policy", f"{name} must be a finite number")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise RetroPatchError("invalid_policy", f"{name} must be a finite number") from None
    if not number.is_finite():
        raise RetroPatchError("invalid_policy", f"{name} must be a finite number")
    return number


def load_operator_policy(policy_path: str | Path) -> OperatorPolicy:
    """Read and validate an operator-locked policy (self digest + exact allowlist)."""

    source = Path(policy_path)
    from agent_eval_workbench.analysis.io_safety import is_sensitive_filename

    if is_sensitive_filename(source):
        raise RetroPatchError("sensitive_path", "operator policy uses a sensitive filename")
    raw_bytes = safe_open_read_bytes(source, label="operator policy")
    if SecretRedactor().contains_secret(raw_bytes.decode("utf-8", errors="replace")):
        raise RetroPatchError("secret_leak_blocked", "operator policy contains secret material")
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RetroPatchError("invalid_policy", "operator policy is not valid JSON") from None
    if not isinstance(doc, Mapping):
        raise RetroPatchError("invalid_policy", "operator policy must be a JSON object")
    data = {str(k): v for k, v in doc.items()}
    stored_sha = data.get("policy_sha256")
    if not isinstance(stored_sha, str) or not stored_sha:
        raise RetroPatchError("invalid_policy", "operator policy missing policy_sha256")
    canonical_sha = compute_policy_sha256(data)
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if stored_sha not in (canonical_sha, file_sha):
        raise RetroPatchError("policy_tampered", "operator policy policy_sha256 mismatch")

    workspace_raw = data.get("workspace_root")
    if not isinstance(workspace_raw, str) or not workspace_raw.strip():
        raise RetroPatchError("invalid_policy", "operator policy requires workspace_root")
    workspace_path = Path(workspace_raw)
    if not workspace_path.is_absolute():
        workspace_path = (source.parent / workspace_path).resolve()
    try:
        root_info = os.lstat(workspace_path)
    except OSError as exc:
        raise RetroPatchError("invalid_policy", "workspace_root does not exist") from exc
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise RetroPatchError(
            "invalid_policy", "workspace_root must be a real non-symlink directory"
        )
    workspace_real = workspace_path.resolve(strict=True)
    policy_real = source.resolve()
    if policy_real == workspace_real or policy_real.is_relative_to(workspace_real):
        raise RetroPatchError(
            "policy_inside_workspace",
            "operator policy must reside outside workspace_root",
        )
    workspace_root_id = data.get("workspace_root_id")
    if not isinstance(workspace_root_id, str) or not workspace_root_id.strip():
        raise RetroPatchError("invalid_policy", "operator policy requires workspace_root_id")

    registry_raw = data.get("registry_path")
    if not isinstance(registry_raw, str) or not registry_raw.strip():
        raise RetroPatchError("invalid_policy", "operator policy requires registry_path")
    registry_path = Path(registry_raw)
    if not registry_path.is_absolute():
        registry_path = (source.parent / registry_path).resolve()
    if registry_path.is_symlink():
        raise RetroPatchError("symlink_not_allowed", "registry_path must not be a symlink")
    if is_sensitive_filename(registry_path):
        raise RetroPatchError("sensitive_path", "registry_path uses a sensitive filename")
    registry_real = registry_path.resolve()
    if registry_real == workspace_real or registry_real.is_relative_to(workspace_real):
        raise RetroPatchError(
            "registry_inside_workspace",
            "authoritative registry_path must reside outside workspace_root",
        )
    lock_real = Path(f"{registry_real}.lock").resolve()
    if lock_real == workspace_real or lock_real.is_relative_to(workspace_real):
        raise RetroPatchError(
            "registry_inside_workspace",
            "authoritative registry lock file must reside outside workspace_root",
        )
    allow_raw = data.get("target_allowlist", data.get("allowed_targets"))
    if not isinstance(allow_raw, list):
        raise RetroPatchError("invalid_policy", "operator policy requires target_allowlist list")
    allowlist: list[str] = []
    for item in allow_raw:
        if not isinstance(item, str):
            raise RetroPatchError("invalid_policy", "target_allowlist entries must be strings")
        ok, reason = is_safe_instruction_target(item)
        if not ok:
            raise RetroPatchError("invalid_policy", f"target_allowlist entry rejected ({reason})")
        allowlist.append(item)
    if len(allowlist) != len(set(allowlist)):
        raise RetroPatchError("invalid_policy", "target_allowlist contains duplicates")

    law3 = data.get("law3") if isinstance(data.get("law3"), Mapping) else {}
    thresholds = data.get("thresholds") if isinstance(data.get("thresholds"), Mapping) else {}
    gate_cfg = data.get("gate") if isinstance(data.get("gate"), Mapping) else {}
    max_delta_raw = data.get(
        "max_delta_cps",
        thresholds.get("max_delta_cps", gate_cfg.get("max_delta_cps")),
    )
    max_total_lines_raw = data.get("max_total_lines", law3.get("max_total_lines"))
    max_total_lines = (
        int(max_total_lines_raw)
        if isinstance(max_total_lines_raw, int) and not isinstance(max_total_lines_raw, bool)
        else None
    )
    max_total_chars_raw = data.get(
        "max_total_chars", law3.get("max_total_chars", DEFAULT_MAX_TOTAL_CHARS)
    )
    if not isinstance(max_total_chars_raw, int) or isinstance(max_total_chars_raw, bool):
        raise RetroPatchError("invalid_policy", "max_total_chars must be an integer")
    max_net_delta_raw = data.get(
        "max_net_delta_chars", law3.get("max_net_delta_chars", DEFAULT_MAX_NET_DELTA_CHARS)
    )
    if not isinstance(max_net_delta_raw, int) or isinstance(max_net_delta_raw, bool):
        raise RetroPatchError("invalid_policy", "max_net_delta_chars must be an integer")
    ratio_raw = data.get(
        "near_limit_ratio", law3.get("near_limit_ratio", str(DEFAULT_NEAR_LIMIT_RATIO))
    )
    ratio = _parse_policy_threshold(ratio_raw, "near_limit_ratio") or DEFAULT_NEAR_LIMIT_RATIO
    if not (Decimal("0") < ratio <= Decimal("1")):
        raise RetroPatchError("invalid_policy", "near_limit_ratio must be in (0, 1]")
    min_flips = data.get("min_repaired_flips", 1)
    if not isinstance(min_flips, int) or isinstance(min_flips, bool) or min_flips < 1:
        raise RetroPatchError("invalid_policy", "min_repaired_flips must be integer >= 1")

    return OperatorPolicy(
        source_path=source.resolve(),
        policy_sha256=stored_sha,
        workspace_root=workspace_real,
        workspace_root_id=workspace_root_id,
        registry_path=registry_path,
        target_allowlist=tuple(allowlist),
        max_delta_cps=_parse_policy_threshold(max_delta_raw, "max_delta_cps"),
        min_repaired_flips=min_flips,
        max_total_lines=max_total_lines,
        max_total_chars=max_total_chars_raw,
        max_net_delta_chars=max_net_delta_raw,
        near_limit_ratio=ratio,
        raw=data,
    )


def validate_target_file(policy: OperatorPolicy, target_path: str) -> tuple[Path, bytes, str]:
    """Enforce exact allowlist, protected path exclusions, containment, and non-symlink."""

    ok, reason = is_safe_instruction_target(target_path)
    if not ok:
        raise RetroPatchError(reason, f"target_path rejected: {reason}")
    if target_path not in policy.target_allowlist:
        raise RetroPatchError(
            "target_not_allowlisted", "target_path must exactly match operator allowlist"
        )
    root = policy.workspace_root
    candidate = root / target_path
    current = root
    for part in Path(target_path).parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise RetroPatchError("symlink_not_allowed", "target parent must not be a symlink")
    raw = safe_open_read_bytes(candidate, label="target file")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or resolved != candidate:
        raise RetroPatchError("path_alias", "target path alias or containment violation")
    return candidate, raw, hashlib.sha256(raw).hexdigest()


def has_symlink_ancestor(path: Path) -> bool:
    """Return True if any existing path component (including the leaf) is a symlink."""

    current = path
    parts = current.parts
    for index in range(1, len(parts) + 1):
        partial = Path(*parts[:index])
        try:
            info = os.lstat(partial)
        except OSError:
            continue
        if stat.S_ISLNK(info.st_mode):
            return True
    return False


def path_is_protected_under(path: Path, root: Path | None) -> bool:
    """Check whether an absolute path lies under protected prefixes of root/cwd."""

    roots = [p for p in (root, Path.cwd().resolve()) if p is not None]
    resolved = Path(os.path.realpath(path))
    for base in roots:
        try:
            rel = resolved.relative_to(Path(base).resolve())
        except ValueError:
            continue
        rel_text = rel.as_posix()
        if rel_text and is_protected_relative_path(rel_text):
            return True
    folded_parts = [part.casefold() for part in resolved.parts]
    protected_component_dirs = frozenset({"src", "tests", "scripts", "examples", ".github", ".git"})
    for index in range(len(folded_parts) - 1):
        if folded_parts[index] == "docs" and folded_parts[index + 1] == "specs":
            return True
        if folded_parts[index] in protected_component_dirs and index < len(folded_parts) - 1:
            return True
    return False


def _aliases_target(candidate: Path, other: Path) -> bool:
    if candidate.resolve() == other.resolve():
        return True
    if candidate.exists() and other.exists():
        try:
            st_c, st_o = os.stat(candidate), os.stat(other)
        except OSError:
            return False
        return (st_c.st_dev, st_c.st_ino) == (st_o.st_dev, st_o.st_ino)
    return False


def read_system_appendix(
    path: str | Path,
    *,
    workspace_root: Path | None = None,
    alias_paths: Sequence[Path] = (),
    redactor: SecretRedactor | None = None,
) -> str:
    """Read a safe, non-symlink, non-protected, secret-free system appendix file."""

    from agent_eval_workbench.analysis.io_safety import is_sensitive_filename

    candidate = Path(path)
    if is_sensitive_filename(candidate):
        raise RetroPatchError("sensitive_path", "system appendix uses a sensitive filename")
    if candidate.is_symlink() or has_symlink_ancestor(candidate):
        raise RetroPatchError("symlink_not_allowed", "system appendix must not be a symlink")
    resolved = candidate.resolve()
    if workspace_root is not None:
        ws_real = workspace_root.resolve()
        if not resolved.is_relative_to(ws_real):
            raise RetroPatchError(
                "path_outside_root", "system appendix must reside under workspace_root"
            )
    for alias in alias_paths:
        if _aliases_target(candidate, alias):
            raise RetroPatchError("path_alias", "system appendix aliases another protected file")
    if path_is_protected_under(resolved, workspace_root):
        raise RetroPatchError("protected_path", "system appendix is in a protected path")
    raw = safe_open_read_bytes(candidate, label="system appendix")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise RetroPatchError("invalid_utf8", "system appendix is not valid UTF-8") from None
    active = redactor or SecretRedactor()
    if active.contains_secret(text):
        raise RetroPatchError("secret_leak_blocked", "system appendix contains secret material")
    return text


def validate_out_evidence_path(
    out_path: str | Path,
    *,
    workspace_root: Path | None,
    protected: Sequence[Path] = (),
    alias_paths: Sequence[Path] = (),
) -> Path:
    """Validate an --out-evidence destination before any write (Law 4)."""

    from agent_eval_workbench.analysis.io_safety import is_sensitive_filename

    candidate = Path(out_path)
    if is_sensitive_filename(candidate):
        raise RetroPatchError("sensitive_path", "out-evidence uses a sensitive filename")
    if candidate.is_symlink() or has_symlink_ancestor(candidate.parent):
        raise RetroPatchError("symlink_not_allowed", "out-evidence must not be a symlink")
    parent = candidate.parent if str(candidate.parent) else Path(".")
    resolved = (
        (parent.resolve() / candidate.name)
        if parent.exists()
        else Path(os.path.realpath(candidate))
    )
    if candidate.exists() and not candidate.is_file():
        raise RetroPatchError("not_regular_file", "out-evidence must be a regular file path")
    if workspace_root is not None:
        ws_real = workspace_root.resolve()
        if not resolved.is_relative_to(ws_real):
            raise RetroPatchError(
                "path_outside_root", "out-evidence must reside under workspace_root"
            )
    for other in (*protected, *alias_paths):
        if _aliases_target(candidate, other):
            raise RetroPatchError("path_alias", "out-evidence aliases a protected target/input")
    if path_is_protected_under(resolved, workspace_root):
        raise RetroPatchError("protected_path", "out-evidence is in a protected path")
    return resolved


def write_out_evidence(path: Path, payload: Mapping[str, Any], redactor: SecretRedactor) -> None:
    """Write redacted JSON evidence atomically with 0600 and fsync."""

    from agent_eval_workbench.analysis.io_safety import redact_deep
    from agent_eval_workbench.utils.atomic import atomic_write_json_0600

    cleaned = redact_deep(dict(payload), redactor)
    if redactor.contains_secret(canonical_json(cleaned)):
        raise RetroPatchError("secret_leak_blocked", "out-evidence payload contains secrets")
    atomic_write_json_0600(path, cleaned, redactor=redactor, fsync=True)


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n")


def check_law3_limits(
    policy: OperatorPolicy,
    target_path: str,
    prev_text: str,
    projected_text: str,
    operations: Sequence[Any],
) -> None:
    """Enforce absolute caps, net growth cap, and strict near-limit reduction."""

    prev_chars = len(prev_text)
    projected_chars = len(projected_text)
    prev_lines = _line_count(prev_text)
    projected_lines = _line_count(projected_text)
    max_lines = (
        policy.max_total_lines
        if policy.max_total_lines is not None
        else (
            _DEFAULT_MAX_LINES_SKILL
            if Path(target_path).name == "SKILL.md"
            else _DEFAULT_MAX_LINES_OTHER
        )
    )
    if projected_lines > max_lines:
        raise RetroPatchError(
            "line_cap_exceeded", f"projected lines {projected_lines} exceed {max_lines}"
        )
    if projected_chars > policy.max_total_chars:
        raise RetroPatchError(
            "char_cap_exceeded",
            f"projected chars {projected_chars} exceed {policy.max_total_chars}",
        )
    if projected_chars - prev_chars > policy.max_net_delta_chars:
        raise RetroPatchError(
            "net_delta_exceeded",
            f"net char delta {projected_chars - prev_chars} exceeds {policy.max_net_delta_chars}",
        )
    has_reduction_op = any(op.op in ("remove", "consolidate") for op in operations)
    ratio = policy.near_limit_ratio
    lines_near = Decimal(prev_lines) >= Decimal(max_lines) * ratio
    chars_near = Decimal(prev_chars) >= Decimal(policy.max_total_chars) * ratio
    if lines_near or chars_near:
        if not has_reduction_op:
            raise RetroPatchError(
                "near_limit_requires_reduction",
                "target near a hard limit requires remove/consolidate operation",
            )
        if lines_near:
            if projected_lines >= prev_lines:
                raise RetroPatchError(
                    "law3_strict_reduction_required",
                    "near-limit line dimension must strictly reduce",
                )
            if projected_chars > prev_chars:
                raise RetroPatchError(
                    "law3_strict_reduction_required",
                    "other dimension must not grow while lines near limit",
                )
        if chars_near:
            if projected_chars >= prev_chars:
                raise RetroPatchError(
                    "law3_strict_reduction_required",
                    "near-limit char dimension must strictly reduce",
                )
            if projected_lines > prev_lines:
                raise RetroPatchError(
                    "law3_strict_reduction_required",
                    "other dimension must not grow while chars near limit",
                )


def render_diff_preview(prev_text: str, projected_text: str, redactor: SecretRedactor) -> str:
    """Return a redacted unified diff preview."""

    diff = "".join(
        difflib.unified_diff(
            prev_text.splitlines(keepends=True),
            projected_text.splitlines(keepends=True),
            fromfile="prev",
            tofile="projected",
        )
    )
    return redactor.redact_text(diff)


__all__ = [
    "ALLOWED_INSTRUCTION_SUFFIXES",
    "DEFAULT_MAX_NET_DELTA_CHARS",
    "DEFAULT_MAX_TOTAL_CHARS",
    "OperatorPolicy",
    "PROTECTED_PATH_PREFIXES",
    "RetroPatchError",
    "check_law3_limits",
    "compute_policy_sha256",
    "has_symlink_ancestor",
    "is_protected_relative_path",
    "is_safe_instruction_target",
    "load_operator_policy",
    "normalize_instruction_text",
    "path_is_protected_under",
    "read_system_appendix",
    "render_diff_preview",
    "render_operations",
    "render_retro_patch",
    "safe_open_read_bytes",
    "validate_out_evidence_path",
    "validate_target_file",
    "write_out_evidence",
]
