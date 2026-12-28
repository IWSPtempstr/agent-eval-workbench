"""Exclusive-lock retro patch preview/validate/apply with durable fsync transaction."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent_eval_workbench.analysis.baseline_registry import (
    get_committed_head,
    get_issued_evidence,
    get_pending_ledger_rows,
    insert_patch_ledger_row,
    patch_id_has_active_row,
    registry_exclusive_lock,
    update_patch_ledger_status,
)
from agent_eval_workbench.analysis.retro_gate import (
    compute_evaluated_intervention_sha256,
    compute_evidence_sha256,
    compute_promotion_gate,
)
from agent_eval_workbench.analysis.retro_patch import (
    RetroPatch,
    RetroPatchError,
    ValidatedRetroPatch,
    prepare_retro_patch,
    render_diff_preview,
    validate_target_file,
)
from agent_eval_workbench.analysis.retro_policy import (
    OperatorPolicy,
    load_operator_policy,
    safe_open_read_bytes,
)
from agent_eval_workbench.cli.common import EXIT_OK, parse_json_document
from agent_eval_workbench.security import SecretRedactor

_ISSUED_ROW_FIELDS = (
    "evidence_sha256",
    "policy_sha256",
    "patch_sha256",
    "workspace_root_id",
    "target_path",
    "target_generation",
    "prev_file_sha256",
    "projected_file_sha256",
    "benchmark_sha256",
    "baseline_eval_sha256",
    "candidate_eval_sha256",
    "labels_sha256",
    "evaluated_intervention_sha256",
    "issued_at",
)


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _target_stat_quadruple(path: Path) -> tuple[int, int, int, str]:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise RetroPatchError("file_not_found", "target file not found") from exc
    if stat.S_ISLNK(info.st_mode):
        raise RetroPatchError("symlink_not_allowed", "target file must not be a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise RetroPatchError("not_regular_file", "target file must be regular")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise RetroPatchError("open_failed", "unable to open target file") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RetroPatchError("not_regular_file", "target file must be regular")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        return (
            int(fst.st_dev),
            int(fst.st_ino),
            int(fst.st_size),
            hashlib.sha256(raw).hexdigest(),
        )
    finally:
        os.close(fd)


def _parent_identity(path: Path) -> tuple[int, int]:
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise RetroPatchError("invalid_parent", "target parent must be a real directory")
    return int(info.st_dev), int(info.st_ino)


def _write_backup(target_path: Path, data: bytes) -> Path:
    backup = target_path.parent / f".{target_path.name}.retro.bak"
    if backup.is_symlink():
        raise RetroPatchError("symlink_not_allowed", "backup path must not be a symlink")
    if backup.exists():
        try:
            existing_info = os.lstat(backup)
        except OSError as exc:
            raise RetroPatchError("backup_failed", "unable to inspect existing backup") from exc
        if stat.S_ISLNK(existing_info.st_mode) or not stat.S_ISREG(existing_info.st_mode):
            raise RetroPatchError("backup_failed", "existing backup is not a regular file")
        if existing_info.st_nlink > 1:
            raise RetroPatchError(
                "backup_hardlink_not_allowed",
                "existing backup path has multiple hardlinks",
            )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.retro.bak.", suffix=".tmp", dir=str(target_path.parent)
    )
    tmp_backup = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_backup, backup)
    except OSError as exc:
        if fd >= 0:
            os.close(fd)
        try:
            tmp_backup.unlink(missing_ok=True)
        except OSError:
            pass
        raise RetroPatchError("backup_failed", "unable to create backup file") from exc
    info = os.lstat(backup)
    if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise RetroPatchError("backup_failed", "backup file is not a regular file")
    return backup


def _write_temp(target_path: Path, data: bytes, projected_sha256: str, original_mode: int) -> Path:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.retro.", suffix=".tmp", dir=str(target_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, original_mode & 0o777)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    os.close(fd)
    tmp_raw = safe_open_read_bytes(tmp_path, label="temp file")
    if hashlib.sha256(tmp_raw).hexdigest() != projected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise RetroPatchError("temp_hash_mismatch", "temp file bytes hash mismatch")
    return tmp_path


def _load_evidence(evidence_path: Path) -> tuple[dict[str, Any], str]:
    raw = safe_open_read_bytes(evidence_path, label="promotion evidence")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RetroPatchError("invalid_evidence", "evidence is not valid JSON") from None
    if not isinstance(doc, Mapping):
        raise RetroPatchError("invalid_evidence", "evidence must be a JSON object")
    data = dict(doc)
    computed = compute_evidence_sha256(data)
    if data.get("evidence_sha256") != computed:
        raise RetroPatchError("evidence_sha256_mismatch", "evidence self digest mismatch")
    return data, computed


def _verify_issued_row(
    row: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    evidence_sha: str,
) -> None:
    if row.get("evidence_sha256") != evidence_sha:
        raise RetroPatchError("issued_row_mismatch", "issued_evidence digest mismatch")
    for field in _ISSUED_ROW_FIELDS:
        if field in ("evidence_sha256",):
            continue
        if field not in evidence:
            raise RetroPatchError("issued_field_mismatch", f"evidence missing {field}")
        if str(row.get(field)) != str(evidence.get(field)):
            raise RetroPatchError(
                "issued_field_mismatch", f"issued_evidence field {field} mismatch"
            )


def _resolve_pending(
    registry_path: Path,
    *,
    workspace_root_id: str,
    target_path: str,
    target_file: Path,
) -> None:
    pending_rows = get_pending_ledger_rows(
        registry_path, workspace_root_id=workspace_root_id, target_path=target_path
    )
    if not pending_rows:
        return
    if len(pending_rows) > 1:
        raise RetroPatchError(
            "multiple_pending_rows", "multiple pending rows require manual intervention"
        )
    pending = pending_rows[0]
    head = get_committed_head(
        registry_path, workspace_root_id=workspace_root_id, target_path=target_path
    )
    if head is not None and pending["prev_file_sha256"] != head["new_file_sha256"]:
        raise RetroPatchError(
            "pending_predecessor_mismatch", "pending prev hash does not match committed head"
        )
    _parent_identity(target_file.parent)
    disk_sha = _target_stat_quadruple(target_file)[3]
    if disk_sha == pending["prev_file_sha256"]:
        update_patch_ledger_status(registry_path, int(pending["ledger_id"]), status="rolled_back")
        raise RetroPatchError(
            "pending_rolled_back", "pending journal rolled back; disk holds previous version"
        )
    if disk_sha == pending["new_file_sha256"]:
        _fsync_dir(target_file.parent)
        update_patch_ledger_status(registry_path, int(pending["ledger_id"]), status="committed")
        return
    raise RetroPatchError(
        "pending_third_hash",
        "target hash is neither pending prev nor pending new; manual intervention required",
    )


def _check_all_fields(
    *,
    row: Mapping[str, Any],
    evidence: Mapping[str, Any],
    validated: ValidatedRetroPatch,
    policy: OperatorPolicy,
    disk_sha: str,
    current_generation: int,
    allow_stale: bool,
) -> int:
    patch = validated.patch
    checks: list[tuple[str, Any, Any]] = [
        ("policy_sha256", evidence.get("policy_sha256"), policy.policy_sha256),
        ("patch_sha256", evidence.get("patch_sha256"), validated.patch_sha256),
        ("workspace_root_id", evidence.get("workspace_root_id"), policy.workspace_root_id),
        ("target_path", evidence.get("target_path"), patch.target_path),
        ("prev_file_sha256", evidence.get("prev_file_sha256"), patch.expected_prev_file_sha256),
        (
            "projected_file_sha256",
            evidence.get("projected_file_sha256"),
            validated.projected_file_sha256,
        ),
        ("benchmark_sha256", evidence.get("benchmark_sha256"), patch.benchmark_sha256),
        ("patch_id", evidence.get("patch_id"), patch.patch_id),
    ]
    for name, evidence_value, expected in checks:
        if evidence_value != expected:
            raise RetroPatchError("field_mismatch", f"evidence {name} mismatch")
    if evidence.get("prev_file_sha256") != disk_sha:
        raise RetroPatchError("prev_file_sha_mismatch", "disk target hash mismatch")
    if validated.patch.projected_file_sha256 is not None and (
        validated.patch.projected_file_sha256 != validated.projected_file_sha256
    ):
        raise RetroPatchError("projected_sha_mismatch", "patch projected hash mismatch")
    if evidence.get("evaluated_intervention_sha256") != compute_evaluated_intervention_sha256(
        validated.prev_text, validated.projected_text
    ):
        raise RetroPatchError("intervention_sha_mismatch", "evaluated_intervention_sha256 mismatch")
    baseline_doc = evidence.get("baseline_eval")
    candidate_doc = evidence.get("candidate_eval")
    if not isinstance(baseline_doc, Mapping) or not isinstance(candidate_doc, Mapping):
        raise RetroPatchError("missing_evaluations", "evidence must embed baseline/candidate evals")
    if baseline_doc.get("evaluation_sha256") != evidence.get("baseline_eval_sha256"):
        raise RetroPatchError("baseline_eval_sha_mismatch", "baseline eval sha mismatch")
    if candidate_doc.get("evaluation_sha256") != evidence.get("candidate_eval_sha256"):
        raise RetroPatchError("candidate_eval_sha_mismatch", "candidate eval sha mismatch")

    evidence_generation = evidence.get("target_generation")
    if not isinstance(evidence_generation, int) or isinstance(evidence_generation, bool):
        raise RetroPatchError("generation_mismatch", "evidence target_generation invalid")
    if evidence_generation != current_generation and not allow_stale:
        raise RetroPatchError(
            "generation_mismatch",
            f"target_generation={evidence_generation} != current={current_generation}",
        )
    cited = evidence.get("cited_failure_instance_ids")
    expected_cited = [f"{patch.trace_id}@step{patch.cut_step_index}"]
    if cited != expected_cited:
        raise RetroPatchError("cited_failure_mismatch", "cited failure instance binding mismatch")
    return current_generation + 1


def _recompute_gate(
    evidence: Mapping[str, Any], patch: RetroPatch, policy: OperatorPolicy
) -> dict[str, Any]:
    if policy.max_delta_cps is None:
        raise RetroPatchError("invalid_policy", "operator policy missing max_delta_cps")
    if not isinstance(policy.max_delta_cps, Decimal):
        raise RetroPatchError("invalid_policy", "max_delta_cps must be Decimal")
    gate = compute_promotion_gate(
        evidence,
        cited_failure_instance_ids=[f"{patch.trace_id}@step{patch.cut_step_index}"],
        max_delta_cps=policy.max_delta_cps,
        min_repaired_flips=policy.min_repaired_flips,
    )
    if not gate.get("passed"):
        reasons = ", ".join(gate.get("reasons") or ["gate_failed"])
        raise RetroPatchError("gate_rejected", f"independent promotion gate failed: {reasons}")
    stored_gate = evidence.get("gate")
    if not isinstance(stored_gate, Mapping) or stored_gate.get("passed") is not True:
        raise RetroPatchError("gate_evidence_mismatch", "stored gate is not PASS")
    return gate


def _resolve_context_path(explicit: str | Path | None, embedded: Any, label: str) -> Path:
    if explicit is not None:
        return Path(explicit)
    if isinstance(embedded, str) and embedded.strip():
        return Path(embedded)
    raise RetroPatchError("missing_context_path", f"{label} path required (argument or evidence)")


def execute_retro_apply(
    *,
    policy_path: str | Path,
    patch_path: str | Path,
    evidence_path: str | Path,
    allow_stale: bool = False,
    registry_override: str | Path | None = None,
    bundle_path: str | Path | None = None,
    benchmark_path: str | Path | None = None,
) -> int:
    """Apply an issued RetroPatch under exclusive registry lock with fsync transaction."""

    policy = load_operator_policy(policy_path)
    if registry_override is not None:
        if Path(registry_override).resolve() != policy.registry_path.resolve():
            raise RetroPatchError(
                "non_authoritative_registry", "--registry differs from policy registry_path"
            )
    patch_doc = parse_json_document(patch_path)
    if not isinstance(patch_doc, Mapping):
        raise RetroPatchError("invalid_patch_schema", "patch JSON must be an object")
    try:
        patch_model = RetroPatch.model_validate(dict(patch_doc))
    except Exception as exc:  # noqa: BLE001
        raise RetroPatchError("invalid_patch_schema", f"RetroPatch schema invalid: {exc}") from None

    registry_path = policy.registry_path
    with registry_exclusive_lock(registry_path):
        target_file, _early_raw, _early_sha = validate_target_file(policy, patch_model.target_path)
        _resolve_pending(
            registry_path,
            workspace_root_id=policy.workspace_root_id,
            target_path=patch_model.target_path,
            target_file=target_file,
        )
        disk_quad = _target_stat_quadruple(target_file)
        disk_sha = disk_quad[3]
        head = get_committed_head(
            registry_path,
            workspace_root_id=policy.workspace_root_id,
            target_path=patch_model.target_path,
        )
        current_generation = int(head["target_generation"]) if head is not None else 0
        if head is not None and disk_sha != head["new_file_sha256"]:
            raise RetroPatchError(
                "committed_head_tamper",
                "target bytes differ from latest committed patch_ledger head",
            )

        evidence, evidence_sha = _load_evidence(Path(evidence_path))
        row = get_issued_evidence(registry_path, evidence_sha)
        if row is None:
            raise RetroPatchError("unissued_evidence", "evidence_sha not found in issued_evidence")
        if (
            row.get("policy_sha256") != policy.policy_sha256
            or evidence.get("policy_sha256") != policy.policy_sha256
        ):
            raise RetroPatchError("policy_revoked_or_mismatch", "current policy_sha256 mismatch")
        _verify_issued_row(row, evidence, evidence_sha=evidence_sha)

        resolved_bundle = _resolve_context_path(bundle_path, evidence.get("bundle_path"), "bundle")
        resolved_benchmark = _resolve_context_path(
            benchmark_path, evidence.get("benchmark_path"), "benchmark"
        )
        validated = prepare_retro_patch(
            patch_doc,
            policy,
            bundle_path=resolved_bundle,
            benchmark_path=resolved_benchmark,
            attribution_path=(
                patch_doc.get("attribution_path")
                if isinstance(patch_doc.get("attribution_path"), str)
                else None
            ),
        )
        new_generation = _check_all_fields(
            row=row,
            evidence=evidence,
            validated=validated,
            policy=policy,
            disk_sha=disk_sha,
            current_generation=current_generation,
            allow_stale=allow_stale,
        )
        if patch_id_has_active_row(registry_path, validated.patch.patch_id):
            raise RetroPatchError("duplicate_patch_id", "patch_id already has an active ledger row")
        _recompute_gate(evidence, validated.patch, policy)

        captured_quad = _target_stat_quadruple(target_file)
        if captured_quad != (
            disk_quad[0],
            disk_quad[1],
            disk_quad[2],
            validated.patch.expected_prev_file_sha256,
        ):
            raise RetroPatchError("staging_stat_mismatch", "target identity changed before staging")
        captured_parent = _parent_identity(target_file.parent)
        original_mode = os.lstat(target_file).st_mode & 0o777

        ledger_id = insert_patch_ledger_row(
            registry_path,
            patch_id=validated.patch.patch_id,
            workspace_root_id=policy.workspace_root_id,
            target_path=validated.patch.target_path,
            target_generation=new_generation,
            prev_file_sha256=disk_sha,
            new_file_sha256=validated.projected_file_sha256,
            evidence_sha256=evidence_sha,
            status="pending",
            stale_override=1 if allow_stale else 0,
        )
        backup_path = _write_backup(target_file, validated.prev_bytes)
        tmp_path = _write_temp(
            target_file,
            validated.projected_bytes,
            validated.projected_file_sha256,
            original_mode,
        )
        try:
            live_quad = _target_stat_quadruple(target_file)
            if live_quad != captured_quad:
                raise RetroPatchError(
                    "staging_external_tamper",
                    "target file identity changed during staging before replace",
                )
            if _parent_identity(target_file.parent) != captured_parent:
                raise RetroPatchError("staging_parent_changed", "target parent directory changed")
            os.replace(tmp_path, target_file)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        _fsync_dir(target_file.parent)
        update_patch_ledger_status(registry_path, ledger_id, status="committed")
        summary = {
            "applied": True,
            "patch_id": validated.patch.patch_id,
            "target_path": validated.patch.target_path,
            "new_target_generation": new_generation,
            "prev_file_sha256": validated.patch.expected_prev_file_sha256,
            "projected_file_sha256": validated.projected_file_sha256,
            "backup_path": str(backup_path),
            "stale_override": bool(allow_stale),
        }
        print(json.dumps(summary, sort_keys=True))
        return EXIT_OK


def execute_retro_preview(
    *,
    policy_path: str | Path,
    patch_path: str | Path,
    registry_override: str | Path | None = None,
    bundle_path: str | Path | None = None,
    benchmark_path: str | Path | None = None,
) -> int:
    """Preview deterministic rendered bytes and redacted diff without writing anything."""

    policy = load_operator_policy(policy_path)
    if registry_override is not None:
        if Path(registry_override).resolve() != policy.registry_path.resolve():
            raise RetroPatchError(
                "non_authoritative_registry", "--registry differs from policy registry_path"
            )
    patch_doc = parse_json_document(patch_path)
    if not isinstance(patch_doc, Mapping):
        raise RetroPatchError("invalid_patch_schema", "patch JSON must be an object")
    with registry_exclusive_lock(policy.registry_path):
        require_law5 = bundle_path is not None or benchmark_path is not None
        validated = prepare_retro_patch(
            patch_doc,
            policy,
            bundle_path=bundle_path,
            benchmark_path=benchmark_path,
            require_law5=require_law5,
        )
    redactor = SecretRedactor()
    payload = {
        "status": "ok",
        "preview": True,
        "patch_id": validated.patch.patch_id,
        "target_path": validated.patch.target_path,
        "patch_sha256": validated.patch_sha256,
        "projected_file_sha256": validated.projected_file_sha256,
        "prev_file_sha256": validated.patch.expected_prev_file_sha256,
        "root_cause_layer": validated.layer,
        "learning_signature_dim": validated.learning_signature_dim,
        "system_appendix_preview": redactor.redact_text(validated.projected_text[:4000]),
        "diff_preview": render_diff_preview(
            validated.prev_text, validated.projected_text, redactor
        ),
    }
    print(json.dumps(payload, sort_keys=True))
    return EXIT_OK


def execute_retro_validate(
    *,
    policy_path: str | Path,
    patch_path: str | Path,
    registry_override: str | Path | None = None,
    bundle_path: str | Path | None = None,
    benchmark_path: str | Path | None = None,
    attribution_path: str | Path | None = None,
) -> int:
    """Validate one patch (Law 3/4/5) with zero disk writes."""

    policy = load_operator_policy(policy_path)
    if registry_override is not None:
        if Path(registry_override).resolve() != policy.registry_path.resolve():
            raise RetroPatchError(
                "non_authoritative_registry", "--registry differs from policy registry_path"
            )
    patch_doc = parse_json_document(patch_path)
    if not isinstance(patch_doc, Mapping):
        raise RetroPatchError("invalid_patch_schema", "patch JSON must be an object")
    with registry_exclusive_lock(policy.registry_path):
        validated = prepare_retro_patch(
            patch_doc,
            policy,
            bundle_path=bundle_path,
            benchmark_path=benchmark_path,
            attribution_path=attribution_path,
            require_law5=True,
        )
    redactor = SecretRedactor()
    payload = {
        "status": "ok",
        "valid": True,
        "patch_id": validated.patch.patch_id,
        "target_path": validated.patch.target_path,
        "patch_sha256": validated.patch_sha256,
        "projected_file_sha256": validated.projected_file_sha256,
        "root_cause_layer": validated.layer,
        "learning_signature_dim": validated.learning_signature_dim,
        "agent_rx_category": validated.agent_rx_category,
        "system_appendix_preview": redactor.redact_text(validated.projected_text[:4000]),
        "diff_preview": render_diff_preview(
            validated.prev_text, validated.projected_text, redactor
        ),
    }
    print(json.dumps(payload, sort_keys=True))
    return EXIT_OK


__all__ = [
    "execute_retro_apply",
    "execute_retro_preview",
    "execute_retro_validate",
]
