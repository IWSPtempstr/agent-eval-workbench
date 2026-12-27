"""Atomic pair I/O, crash recovery, blind projection, and secret guards for label-dp."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.analysis.io_safety import redact_deep
from agent_eval_workbench.cli_common import CLIConfigError, parse_json_document
from agent_eval_workbench.schemas.decision_point import DecisionPointEvaluation
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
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


def _truncate_leaf_strings(value: Any, max_chars: int = 2000) -> Any:
    if isinstance(value, str):
        return _truncate_field_text(value, max_chars)
    if isinstance(value, Mapping):
        return {k: _truncate_leaf_strings(v, max_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate_leaf_strings(item, max_chars) for item in value]
    return value


def derive_row_hmac_key(export_hmac_key: bytes, sample_id: str) -> bytes:
    """Derive a per-item ephemeral HMAC key scoped to one blind sample_id."""

    return hmac.new(export_hmac_key, sample_id.encode("utf-8"), hashlib.sha256).digest()


def extract_effective_horizon(evaluations: Sequence[Any]) -> int:
    """Require all evaluations in one blind queue to share the same effective horizon."""

    if not evaluations:
        return 1
    horizons = sorted({int(ev.max_turns) if ev.max_turns is not None else 1 for ev in evaluations})
    if len(horizons) > 1:
        raise CLIConfigError(
            f"cannot mix evaluations with different max_turns horizons in one blind queue: "
            f"{horizons}"
        )
    return horizons[0]


def is_whole_trajectory_empty(
    content: str | None,
    tool_calls: Sequence[Any],
    rollout_turns: Sequence[Any] | None = None,
) -> bool:
    """Return True iff every turn in a sample has blank content and no tool calls."""

    if rollout_turns:
        for turn in rollout_turns:
            data = turn.model_dump(mode="json") if hasattr(turn, "model_dump") else dict(turn)
            rc = data.get("response_content")
            tcs = data.get("response_tool_calls") or ()
            if (isinstance(rc, str) and rc.strip()) or tcs:
                return False
        return True
    return not (isinstance(content, str) and content.strip()) and not tool_calls


_LEADING_CD_RE = re.compile(r"^\s*cd\s+(?:'[^']+'|\"[^\"]+\"|\S+)\s*&&\s*")
_SHELL_NAMES = frozenset({"Bash", "Shell", "RunCommand", "Terminal"})


def _normalize_blind_call(call: Mapping[str, Any]) -> tuple[str, Any, str | None]:
    raw_id = call.get("call_id") or call.get("id")
    norm_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else None
    if "function" in call and isinstance(call["function"], Mapping):
        fn = call["function"]
        name = str(fn.get("name") or "tool")
        raw_args = fn.get("arguments")
    else:
        name = str(call.get("tool_name") or call.get("name") or "tool")
        raw_args = call.get("arguments")
    parsed_args: Any
    if raw_args is None:
        parsed_args = {}
    elif isinstance(raw_args, Mapping):
        parsed_args = dict(raw_args)
    elif isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            parsed_args = {}
        else:
            try:
                loaded = json.loads(stripped)
                parsed_args = loaded if isinstance(loaded, Mapping) else raw_args
            except json.JSONDecodeError:
                parsed_args = raw_args
    else:
        parsed_args = raw_args
    return name, parsed_args, norm_id


class _BlindCallProjector:
    """Unifies visible tool-call schema, renumbers IDs per item, and computes keyed eq tags."""

    def __init__(
        self, redactor: SecretRedactor, row_hmac_key: bytes, max_field_chars: int = 2000
    ) -> None:
        self._redactor = redactor
        self._row_key = row_hmac_key
        self._max_chars = max_field_chars
        self._id_map: dict[str, str] = {}
        self._counter = 0

    def _assign_id(self, orig_id: str | None) -> str:
        if orig_id is not None and orig_id in self._id_map:
            return self._id_map[orig_id]
        self._counter += 1
        new_id = f"c{self._counter}"
        if orig_id is not None:
            self._id_map[orig_id] = new_id
        return new_id

    def _eq_tag(self, tool_name: str, full_redacted_args: Any) -> str:
        if isinstance(full_redacted_args, Mapping):
            norm = dict(full_redacted_args)
            if tool_name in _SHELL_NAMES and isinstance(norm.get("command"), str):
                norm["command"] = _LEADING_CD_RE.sub("", norm["command"].strip())
        else:
            norm = full_redacted_args
        digest = hmac.new(
            self._row_key,
            canonical_json({"tool_name": tool_name, "arguments": norm}).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:12]
        return f"eq_{digest}"

    def project_call(self, raw_call: Mapping[str, Any]) -> dict[str, Any]:
        name, parsed_args, orig_id = _normalize_blind_call(raw_call)
        full_red_args = redact_deep(parsed_args, self._redactor)
        tag = self._eq_tag(name, full_red_args)
        new_id = self._assign_id(orig_id)
        return {
            "call_id": new_id,
            "tool_name": name,
            "arguments": _truncate_leaf_strings(full_red_args, self._max_chars),
            "call_eq_tag": tag,
        }

    def project_output(self, raw_out: Mapping[str, Any]) -> dict[str, Any]:
        red_out = redact_deep(raw_out, self._redactor)
        orig_id = red_out.get("call_id") or red_out.get("id")
        mapped_id = (
            self._id_map.get(orig_id) or self._assign_id(orig_id)
            if isinstance(orig_id, str) and orig_id.strip()
            else self._assign_id(None)
        )
        out_val = red_out.get("output")
        return {
            "call_id": mapped_id,
            "tool_name": red_out.get("tool_name"),
            "status": red_out.get("status"),
            "output": _truncate_leaf_strings(out_val, self._max_chars),
        }


def project_blind_context(
    instance: Any,
    redactor: SecretRedactor,
    *,
    max_turns: int = 3,
    max_field_chars: int = 2000,
    row_hmac_key: bytes | None = None,
    _projector: _BlindCallProjector | None = None,
) -> list[dict[str, Any]]:
    """Project trailing 3 prefix steps structurally, with unified tool calls and eq tags."""

    projector = _projector or _BlindCallProjector(
        redactor, row_hmac_key or os.urandom(32), max_field_chars
    )
    raw_steps = [
        step.model_dump(mode="json") if hasattr(step, "model_dump") else dict(step)
        for step in list(getattr(instance, "prefix_messages", ()))[-max_turns:]
    ]
    projected: list[dict[str, Any]] = []
    for raw in raw_steps:
        entry: dict[str, Any] = {
            "step_index": raw.get("step_index"),
            "role": raw.get("role"),
        }
        content = raw.get("content")
        if content is not None and content != "":
            entry["content"] = _truncate_leaf_strings(
                redact_deep(content, redactor), max_field_chars
            )
        tcs = raw.get("tool_calls") or ()
        if tcs:
            entry["tool_calls"] = [projector.project_call(c) for c in tcs if isinstance(c, Mapping)]
        tos = raw.get("tool_outputs") or ()
        if tos:
            entry["tool_outputs"] = [
                projector.project_output(o) for o in tos if isinstance(o, Mapping)
            ]
        err = raw.get("error")
        if err is not None and err != {}:
            entry["error"] = _truncate_leaf_strings(redact_deep(err, redactor), max_field_chars)
        projected.append(entry)
    _assert_no_secrets(projected, redactor)
    return projected


def project_blind_candidate_response(
    content: str | None,
    tool_calls: Sequence[Mapping[str, Any]],
    rollout_turns: Sequence[Any] | None,
    redactor: SecretRedactor,
    *,
    horizon: int = 1,
    max_field_chars: int = 2000,
    row_hmac_key: bytes | None = None,
    _projector: _BlindCallProjector | None = None,
) -> dict[str, Any]:
    """Project single- or multi-turn candidate response stripping all provenance fields."""

    projector = _projector or _BlindCallProjector(
        redactor, row_hmac_key or os.urandom(32), max_field_chars
    )
    if horizon <= 1:
        red_content = (
            _truncate_field_text(redactor.redact_text(content), max_field_chars)
            if isinstance(content, str)
            else None
        )
        result: dict[str, Any] = {
            "response_content": red_content,
            "response_tool_calls": [
                projector.project_call(c) for c in tool_calls if isinstance(c, Mapping)
            ],
        }
        _assert_no_secrets(result, redactor)
        return result

    raw_turns = (
        list(rollout_turns)
        if rollout_turns
        else [
            {
                "turn_index": 1,
                "response_content": content,
                "response_tool_calls": list(tool_calls),
                "tool_outputs": [],
            }
        ]
    )
    projected_turns: list[dict[str, Any]] = []
    for turn in raw_turns:
        td = turn.model_dump(mode="json") if hasattr(turn, "model_dump") else dict(turn)
        rc = td.get("response_content")
        red_rc = (
            _truncate_field_text(redactor.redact_text(rc), max_field_chars)
            if isinstance(rc, str)
            else None
        )
        p_calls = [
            projector.project_call(c)
            for c in (td.get("response_tool_calls") or ())
            if isinstance(c, Mapping)
        ]
        p_outs = [
            projector.project_output(o)
            for o in (td.get("tool_outputs") or ())
            if isinstance(o, Mapping)
        ]
        # Strictly strip output_source, source_step_index, and stop_reason
        projected_turns.append(
            {
                "turn_index": td.get("turn_index"),
                "response_content": red_rc,
                "response_tool_calls": p_calls,
                "tool_outputs": p_outs,
            }
        )
    result = {"turns": projected_turns}
    _assert_no_secrets(result, redactor)
    return result


def project_blind_pair(
    instance: Any,
    content: str | None,
    tool_calls: Sequence[Mapping[str, Any]],
    rollout_turns: Sequence[Any] | None,
    redactor: SecretRedactor,
    *,
    horizon: int = 1,
    row_hmac_key: bytes | None = None,
    max_turns: int = 3,
    max_field_chars: int = 2000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project context_tail and candidate_response sharing one per-item ID/HMAC projector."""

    projector = _BlindCallProjector(redactor, row_hmac_key or os.urandom(32), max_field_chars)
    ctx = project_blind_context(
        instance,
        redactor,
        max_turns=max_turns,
        max_field_chars=max_field_chars,
        _projector=projector,
    )
    cand = project_blind_candidate_response(
        content,
        tool_calls,
        rollout_turns,
        redactor,
        horizon=horizon,
        max_field_chars=max_field_chars,
        _projector=projector,
    )
    return ctx, cand


def _load_bundles(bundle_paths: Sequence[Path]) -> dict[str, EvalBundle]:
    bundles_by_id: dict[str, EvalBundle] = {}
    for path in bundle_paths:
        doc = parse_json_document(path)
        try:
            bundle = EvalBundle.model_validate(doc)
        except (ValueError, TypeError) as exc:
            raise CLIConfigError(f"invalid EvalBundle {path}: {exc}") from None
        if bundle.bundle_id in bundles_by_id:
            raise CLIConfigError(f"duplicate bundle_id {bundle.bundle_id} across --bundle inputs")
        bundles_by_id[bundle.bundle_id] = bundle
    return bundles_by_id


def _load_evaluations(
    eval_paths: Sequence[Path], benchmark_sha256: str
) -> list[DecisionPointEvaluation]:
    evals: list[DecisionPointEvaluation] = []
    for path in eval_paths:
        doc = parse_json_document(path)
        try:
            ev = DecisionPointEvaluation.model_validate(doc)
        except (ValueError, TypeError) as exc:
            raise CLIConfigError(f"invalid decision_point_eval {path}: {exc}") from None
        if ev.benchmark_sha256 != benchmark_sha256:
            raise CLIConfigError(
                f"evaluation {path} benchmark_sha256={ev.benchmark_sha256} != {benchmark_sha256}"
            )
        evals.append(ev)
    return evals


def _load_existing_resume_map(
    out_path: Path, overwrite: bool
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, str], dict[str, Any]]]:
    if overwrite or not out_path.exists():
        return [], {}
    if out_path.is_symlink() or out_path.is_dir():
        raise CLIConfigError(f"invalid existing --out path: {out_path}")
    doc = parse_json_document(out_path)
    entries = doc.get("records") if isinstance(doc, Mapping) else doc
    if not isinstance(entries, list):
        raise CLIConfigError(
            f"existing --out {out_path} must be a JSON list of calibration records"
        )
    by_quad: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, Mapping):
            raise CLIConfigError(f"invalid record in existing --out {out_path}")
        rec = dict(item)
        quad = (
            str(rec.get("instance_id") or ""),
            str(rec.get("source") or ""),
            str(rec.get("evaluated_model") or ""),
            str(rec.get("response_sha256") or ""),
        )
        if quad in by_quad:
            prev_h = by_quad[quad].get("human_violation_present")
            cur_h = rec.get("human_violation_present")
            if prev_h != cur_h:
                raise CLIConfigError(
                    f"conflicting human_violation_present in {out_path} for {quad}"
                )
        by_quad[quad] = rec
        records.append(rec)
    return records, by_quad
