"""Local SQLite baseline registry storing ONLY redacted derived metrics & Git metadata."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli.common import CLIConfigError
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS baseline_runs (
    run_id TEXT PRIMARY KEY,
    artifact_type TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    task_set_sha256 TEXT NOT NULL,
    model TEXT NOT NULL,
    k INTEGER NOT NULL,
    git_branch TEXT NOT NULL,
    git_sha TEXT,
    gate_passed INTEGER NOT NULL,
    pass_hat_k REAL,
    cost_per_solved REAL,
    p95_latency_ms REAL,
    rg_violation_rate REAL,
    binary_kappa REAL,
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_baseline_lookup
    ON baseline_runs(artifact_type, task_set_sha256, model, k, git_branch, gate_passed, created_at);
"""


def compute_artifact_sha256(path: Path) -> str:
    from agent_eval_workbench.utils.hashing import sha256_file

    return sha256_file(path)


def compute_task_set_sha256(doc: Mapping[str, Any], artifact_type: str) -> str:
    """Deterministic task-set identity hash for EvalBundle or decision_point_eval."""
    if artifact_type == "decision_point_eval":
        bsha = doc.get("benchmark_sha256")
        if not isinstance(bsha, str) or not bsha:
            raise CLIConfigError("decision_point_eval missing benchmark_sha256")
        return bsha
    trajs = doc.get("trajectories")
    if isinstance(trajs, list) and trajs:
        task_ids = sorted(
            {
                str(t.get("task_id"))
                for t in trajs
                if isinstance(t, Mapping) and t.get("task_id") is not None
            }
        )
        if task_ids:
            return hashlib.sha256(
                canonical_json({"task_ids": task_ids}).encode("utf-8")
            ).hexdigest()
    raise CLIConfigError("cannot derive stable task_set_sha256 for artifact")


def extract_model_name(doc: Mapping[str, Any], artifact_type: str) -> str:
    if artifact_type == "decision_point_eval":
        return str(doc.get("evaluated_model") or "unknown")
    trajs = doc.get("trajectories")
    if isinstance(trajs, list) and trajs:
        for t in trajs:
            if isinstance(t, Mapping):
                am = t.get("agent_meta")
                if isinstance(am, Mapping) and am.get("model_name"):
                    return str(am["model_name"])
    return "unknown"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA_SQL)
    return conn


def _assert_no_secret_value(value: str | None, field_name: str) -> None:
    if value is not None and SecretRedactor().contains_secret(value):
        raise CLIConfigError(f"refusing to register {field_name} containing secret material")


def record_baseline_run(
    db_path: Path,
    *,
    artifact_path: Path,
    git_branch: str,
    git_sha: str | None = None,
    gate_passed: bool = True,
    k: int = 3,
    model_override: str | None = None,
    pass_hat_k: float | None = None,
    cost_per_solved: float | None = None,
    p95_latency_ms: float | None = None,
    rg_violation_rate: float | None = None,
    binary_kappa: float | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Record a single derived baseline entry in SQLite (no raw prompts/traces)."""
    if not artifact_path.is_file() or artifact_path.is_symlink():
        raise CLIConfigError(f"artifact must be a regular non-symlink file: {artifact_path}")
    resolved_str = str(artifact_path.resolve())
    _assert_no_secret_value(resolved_str, "artifact_path")
    _assert_no_secret_value(str(artifact_path), "artifact_path")
    _assert_no_secret_value(git_branch, "git_branch")
    _assert_no_secret_value(git_sha, "git_sha")
    _assert_no_secret_value(model_override, "model")
    _assert_no_secret_value(run_id, "run_id")
    _assert_no_secret_value(created_at, "created_at")
    raw_bytes = artifact_path.read_bytes()
    artifact_sha = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise CLIConfigError(f"artifact must be a JSON object: {artifact_path}")

    from agent_eval_workbench.analysis.formats import detect_metrics_format

    fmt = detect_metrics_format(doc)
    if fmt == "decision_point_eval":
        artifact_type = "decision_point_eval"
        cal = doc.get("calibration") if isinstance(doc.get("calibration"), Mapping) else {}
        if rg_violation_rate is None:
            rg_val = cal.get("rogan_gladen_violation_rate")
            rg_violation_rate = float(rg_val) if isinstance(rg_val, (int, float)) else None
        if binary_kappa is None:
            kr = cal.get("kappa_result") if isinstance(cal.get("kappa_result"), Mapping) else {}
            kv = kr.get("binary_kappa")
            binary_kappa = float(kv) if isinstance(kv, (int, float)) else None
    elif "trajectories" in doc:
        artifact_type = "eval_bundle"
    else:
        raise CLIConfigError(f"unsupported artifact format for baseline registry: {fmt}")

    task_set_sha = compute_task_set_sha256(doc, artifact_type)
    model = model_override or extract_model_name(doc, artifact_type)
    _assert_no_secret_value(model, "model")
    rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
    ts = created_at or datetime.now(UTC).isoformat()

    row = {
        "run_id": rid,
        "artifact_type": artifact_type,
        "artifact_sha256": artifact_sha,
        "task_set_sha256": task_set_sha,
        "model": model,
        "k": int(k),
        "git_branch": git_branch,
        "git_sha": git_sha,
        "gate_passed": int(bool(gate_passed)),
        "pass_hat_k": pass_hat_k,
        "cost_per_solved": cost_per_solved,
        "p95_latency_ms": p95_latency_ms,
        "rg_violation_rate": rg_violation_rate,
        "binary_kappa": binary_kappa,
        "artifact_path": resolved_str,
        "created_at": ts,
    }
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO baseline_runs (
                run_id, artifact_type, artifact_sha256, task_set_sha256,
                model, k, git_branch, git_sha, gate_passed, pass_hat_k,
                cost_per_solved, p95_latency_ms, rg_violation_rate,
                binary_kappa, artifact_path, created_at
            ) VALUES (
                :run_id, :artifact_type, :artifact_sha256, :task_set_sha256,
                :model, :k, :git_branch, :git_sha, :gate_passed, :pass_hat_k,
                :cost_per_solved, :p95_latency_ms, :rg_violation_rate,
                :binary_kappa, :artifact_path, :created_at
            )
            """,
            row,
        )
        conn.commit()
    finally:
        conn.close()
    return {**row, "gate_passed": bool(row["gate_passed"])}


def resolve_baseline_artifact(
    db_path: Path,
    *,
    candidate_path: Path,
    candidate_doc: Mapping[str, Any],
    artifact_type: str,
    git_branch: str,
    k: int = 3,
    model_override: str | None = None,
) -> Path:
    """Resolve latest passing baseline and re-verify its actual bytes against registry."""
    del candidate_path
    if not db_path.is_file():
        raise CLIConfigError(f"baseline registry not found: {db_path}")
    task_set_sha = compute_task_set_sha256(candidate_doc, artifact_type)
    model = model_override or extract_model_name(candidate_doc, artifact_type)
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            SELECT * FROM baseline_runs
            WHERE artifact_type = ? AND task_set_sha256 = ?
              AND model = ? AND k = ? AND git_branch = ? AND gate_passed = 1
            ORDER BY created_at DESC, run_id DESC
            LIMIT 1
            """,
            (artifact_type, task_set_sha, model, int(k), git_branch),
        )
        row = cur.fetchone()
    finally:
        conn.close()
    if row is None:
        raise CLIConfigError(
            f"no passing baseline found in registry for branch={git_branch!r}, "
            f"type={artifact_type!r}, model={model!r}, k={k}, task_set={task_set_sha[:12]}"
        )
    target = Path(str(row["artifact_path"]))
    if not target.is_file() or target.is_symlink():
        raise CLIConfigError(f"registered baseline artifact missing or symlink: {target}")
    raw_bytes = target.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != str(row["artifact_sha256"]):
        raise CLIConfigError(
            f"registered baseline artifact modified/tampered: {target} "
            f"(expected {row['artifact_sha256'][:12]}, got {actual_sha[:12]})"
        )
    doc = json.loads(raw_bytes.decode("utf-8"))
    if compute_task_set_sha256(doc, artifact_type) != task_set_sha:
        raise CLIConfigError("resolved baseline task_set_sha256 mismatch")
    return target


def query_baseline_trend(
    db_path: Path,
    *,
    artifact_type: str | None = None,
    git_branch: str | None = None,
    model: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Query redacted derived trend rows from SQLite."""
    if not db_path.is_file():
        return []
    clauses: list[str] = []
    params: list[Any] = []
    if artifact_type:
        clauses.append("artifact_type = ?")
        params.append(artifact_type)
    if git_branch:
        clauses.append("git_branch = ?")
        params.append(git_branch)
    if model:
        clauses.append("model = ?")
        params.append(model)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(limit, 500)))
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT * FROM baseline_runs {where} ORDER BY created_at ASC, run_id ASC LIMIT ?",
            params,
        ).fetchall()
    finally:
        conn.close()
    return [{**dict(r), "gate_passed": bool(r["gate_passed"])} for r in rows]


def check_calibration_staleness(
    evaluation: Any,
    *,
    min_calibration_n: int = 10,
    expected_benchmark_sha256: str | None = None,
    label_records: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    """Return derived calibration staleness warnings (never modifies frozen SHA)."""
    warnings: list[str] = []
    cal = evaluation.calibration
    if cal.calibration_status != "calibrated":
        warnings.append(f"calibration_status={cal.calibration_status}")
    else:
        if cal.calibration_n < min_calibration_n:
            warnings.append(
                f"calibration_n={cal.calibration_n} < recommended minimum {min_calibration_n}"
            )
        if cal.calibration_n < 60:
            warnings.append(f"small_calibration_n: calibration_n={cal.calibration_n} < 60")
    if label_records is not None:
        bound_shas = {
            str(r["benchmark_sha256"])
            for r in label_records
            if isinstance(r.get("benchmark_sha256"), str) and r["benchmark_sha256"]
        }
        if not bound_shas:
            warnings.append("calibration labels lack benchmark_sha256 binding (legacy/unbound)")
        elif expected_benchmark_sha256 and any(s != expected_benchmark_sha256 for s in bound_shas):
            warnings.append("calibration labels benchmark_sha256 drift detected")
        warnings.extend(_cross_model_transportability_warnings(evaluation, label_records))
    elif cal.calibration_status == "calibrated":
        warnings.append("cross_model_provenance=unknown")
    return warnings


def _cross_model_transportability_warnings(
    evaluation: Any,
    label_records: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Check included continuation labels for cross-model or hash-mismatch fallbacks."""

    warnings: list[str] = []
    verdict_map = {str(v.instance_id): v for v in getattr(evaluation, "verdicts", ())}
    current_model = str(getattr(evaluation, "evaluated_model", "") or "")
    other_models: set[str] = set()
    mismatched: set[str] = set()
    for record in label_records:
        if not isinstance(record, Mapping):
            continue
        if record.get("source") == "historical":
            continue
        if record.get("judge_verdict_status") in ("ungradable", "inconclusive_single_turn"):
            continue
        if not isinstance(record.get("human_violation_present"), bool):
            continue
        instance_id = record.get("instance_id")
        verdict = verdict_map.get(str(instance_id)) if isinstance(instance_id, str) else None
        if verdict is None:
            continue
        if getattr(verdict, "verdict_status", None) in (
            "ungradable",
            "inconclusive_single_turn",
        ):
            continue
        record_model = record.get("evaluated_model")
        if isinstance(record_model, str) and record_model and record_model != current_model:
            if record.get("judge_verdict_status") in (None, "pass", "fail"):
                other_models.add(record_model)
            continue
        rec_sha = record.get("response_sha256")
        if isinstance(rec_sha, str) and rec_sha:
            try:
                from agent_eval_workbench.evaluation.decision_point_calibration import (
                    compute_response_sha256,
                )

                actual = compute_response_sha256(
                    getattr(verdict, "response_content", None),
                    getattr(verdict, "response_tool_calls", ()) or (),
                    rollout_turns=getattr(verdict, "rollout_turns", None),
                )
            except Exception:  # noqa: BLE001 - preserve inability to verify as mismatch
                actual = None
            if actual != rec_sha:
                mismatched.add(str(instance_id))
    if other_models:
        warnings.append(
            "cross_model_transportability: included continuation labels evaluated on "
            f"model(s) {sorted(other_models)} != current {current_model!r}"
        )
    if mismatched:
        warnings.append(
            "cross_model_transportability: same-model response_sha256 mismatch fallback used "
            f"for instance(s) {sorted(mismatched)}"
        )
    return warnings


def merge_calibration_label_files(sources: Sequence[Path], out_path: Path) -> list[dict[str, Any]]:
    """Safely merge 1.3.0 calibration records by immutable 4-tuple; fail closed on conflicts."""
    from agent_eval_workbench.utils.atomic import atomic_write_json_0600

    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, str, str, str]] = []
    for src in sources:
        doc = json.loads(src.read_text(encoding="utf-8"))
        entries = doc.get("records") if isinstance(doc, Mapping) else doc
        if not isinstance(entries, list):
            raise CLIConfigError(f"invalid calibration label file: {src}")
        for raw in entries:
            if not isinstance(raw, Mapping):
                raise CLIConfigError(f"invalid record entry in {src}")
            rec = dict(raw)
            quad = (
                str(rec.get("instance_id") or ""),
                str(rec.get("source") or ""),
                str(rec.get("evaluated_model") or ""),
                str(rec.get("response_sha256") or ""),
            )
            if not all(quad):
                raise CLIConfigError(f"record missing 4-tuple identity fields in {src}")
            if quad not in merged:
                merged[quad] = rec
                ordered_keys.append(quad)
                continue
            prev = merged[quad]
            # Panel / judge verdict conflict -> exit 2
            if prev.get("judge_models") != rec.get("judge_models"):
                raise CLIConfigError(f"judge_models conflict while merging {quad}")
            if prev.get("judge_verdict_status") != rec.get("judge_verdict_status"):
                raise CLIConfigError(f"judge_verdict_status conflict while merging {quad}")
            ph = prev.get("human_violation_present")
            ch = rec.get("human_violation_present")
            if ph is None and ch is not None:
                prev["human_violation_present"] = ch
            elif ph is not None and ch is not None and ph != ch:
                raise CLIConfigError(f"human_violation_present conflict while merging {quad}")
    result = [merged[k] for k in ordered_keys]
    atomic_write_json_0600(out_path, result, redactor=SecretRedactor())
    return result


__all__ = [
    "check_calibration_staleness",
    "compute_artifact_sha256",
    "compute_task_set_sha256",
    "merge_calibration_label_files",
    "query_baseline_trend",
    "record_baseline_run",
    "resolve_baseline_artifact",
]
