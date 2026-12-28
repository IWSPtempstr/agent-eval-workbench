"""v2.1 Phase 11 tests: strict-cassette retro verify, promotion gate, and durable apply."""

from __future__ import annotations

import json
import stat
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from _retro_support import (
    JUDGE,
    MODEL,
    NEW_TEXT,
    OLD_TEXT,
    _build_cassette,
    _case,
    _invoke,
    _policy_doc,
    _write_json,
)
from agent_eval_workbench.analysis.baseline_registry import (
    get_committed_head,
    get_issued_evidence,
    get_patch_ledger_rows,
    initialize_retro_schema,
    insert_patch_ledger_row,
    update_patch_ledger_status,
)
from agent_eval_workbench.analysis.retro_apply import execute_retro_apply
from agent_eval_workbench.analysis.retro_patch import RetroPatchError


def _verify_args(
    case: dict[str, Any], cassette: Path, out: Path, *, extra: list[str] | None = None
) -> list[str]:
    args = [
        "retro",
        "verify",
        "--policy",
        str(case["policy"]),
        "--patch",
        str(case["patch_path"]),
        "--benchmark",
        str(case["benchmark_path"]),
        "--bundle",
        str(case["bundle"]),
        "--model",
        MODEL,
        "--judge-model",
        JUDGE,
        "--out-evidence",
        str(out),
        "--offline",
        "--cassette",
        str(cassette),
    ]
    return args + (extra or [])


def test_retro_verify_apply_end_to_end_and_ledger_durability(tmp_path: Path) -> None:
    case = _case(tmp_path)
    cassette = _build_cassette(tmp_path, benchmark=case["benchmark"])
    evidence = case["workspace"] / "out" / "evidence.json"
    res = _invoke(_verify_args(case, cassette, evidence))
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output.splitlines()[-1])
    assert summary["gate"]["passed"] is True
    assert Decimal(summary["gate"]["delta_cps"]) < Decimal("0.001")
    assert summary["gate"]["baseline_pass_count"] == 1
    assert summary["gate"]["candidate_pass_count"] == 2
    assert summary["gate"]["repaired_instance_ids"] == ["trace-retro-0001@step1"]
    assert summary["issued"] is True
    assert evidence.is_file()
    ev = json.loads(evidence.read_text(encoding="utf-8"))
    assert ev["evidence_sha256"] == summary["evidence_sha256"]
    assert ev["evaluated_model_pricing"]["model_id"] == MODEL
    assert "judge" not in ev["evaluated_model_pricing"]
    row = get_issued_evidence(case["registry"], ev["evidence_sha256"])
    assert row is not None and row["patch_sha256"] == ev["patch_sha256"]
    # No target writes during verify
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT

    res_preview = _invoke(
        ["retro", "preview", "--policy", str(case["policy"]), "--patch", str(case["patch_path"])]
    )
    assert res_preview.exit_code == 0
    preview = json.loads(res_preview.output)
    assert preview["projected_file_sha256"] == ev["projected_file_sha256"]
    assert "+Verify every tool result" in preview["diff_preview"]
    res_validate = _invoke(
        [
            "retro",
            "validate",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--bundle",
            str(case["bundle"]),
            "--benchmark",
            str(case["benchmark_path"]),
        ]
    )
    assert res_validate.exit_code == 0 and json.loads(res_validate.output)["valid"] is True

    res_apply = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_apply.exit_code == 0, res_apply.output
    assert case["target"].read_text(encoding="utf-8") == NEW_TEXT
    rows = get_patch_ledger_rows(
        case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert len(rows) == 1 and rows[0]["status"] == "committed"
    assert rows[0]["target_generation"] == 1
    head = get_committed_head(
        case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert head is not None and head["new_file_sha256"] == ev["projected_file_sha256"]
    backup = case["target"].parent / ".CLAUDE.md.retro.bak"
    assert backup.is_file() and stat.S_IMODE(backup.stat().st_mode) == 0o600
    assert backup.read_text(encoding="utf-8") == OLD_TEXT


def test_retro_verify_gate_rejections_and_judge_price_isolation(tmp_path: Path) -> None:
    # Judge model price change must not affect continuation CPS.
    case = _case(tmp_path)
    pricing_a = tmp_path / "pricing_a.yaml"
    pricing_b = tmp_path / "pricing_b.yaml"
    from agent_eval_workbench.metrics.pricing import default_pricing_path

    base = default_pricing_path().read_text(encoding="utf-8")
    pricing_a.write_text(base, encoding="utf-8")
    pricing_b.write_text(base.replace("output: 0.60", "output: 9.99", 1), encoding="utf-8")
    cassette = _build_cassette(tmp_path, benchmark=case["benchmark"])
    ev_a = case["workspace"] / "ev_a.json"
    ev_b = case["workspace"] / "ev_b.json"
    res_a = _invoke(_verify_args(case, cassette, ev_a, extra=["--pricing", str(pricing_a)]))
    res_b = _invoke(_verify_args(case, cassette, ev_b, extra=["--pricing", str(pricing_b)]))
    assert res_a.exit_code == 0 and res_b.exit_code == 0, (res_a.output, res_b.output)
    sum_a = json.loads(res_a.output.splitlines()[-1])
    sum_b = json.loads(res_b.output.splitlines()[-1])
    assert sum_a["gate"]["baseline_cps"] == sum_b["gate"]["baseline_cps"]
    assert sum_a["gate"]["candidate_cps"] == sum_b["gate"]["candidate_cps"]

    for platform, extra_check in (
        ("zero_pass", "unsolved"),
        ("coverage_regress", "coverage"),
        ("cost_surge", "delta_cps"),
    ):
        sub = tmp_path / platform
        sub.mkdir()
        case2 = _case(sub, policy_extra={"max_delta_cps": "0.0000001"})
        cass2 = _build_cassette(sub, benchmark=case2["benchmark"], platform=platform)
        ev2 = case2["workspace"] / "rejected.json"
        res = _invoke(_verify_args(case2, cass2, ev2))
        assert res.exit_code == 1, res.output
        payload = json.loads(res.output.splitlines()[-1])
        if platform == "zero_pass":
            assert payload["gate"]["cps_status"] == "unsolved"
        else:
            assert extra_check in " ".join(payload["gate"]["reasons"])
        assert not ev2.exists()
        assert get_issued_evidence(case2["registry"], payload["evidence_sha256"]) is None


def test_retro_apply_tamper_patch_mismatch_policy_revocation_and_monotonic_generation(
    tmp_path: Path,
) -> None:
    case = _case(tmp_path)
    cassette = _build_cassette(tmp_path, benchmark=case["benchmark"])
    evidence = case["workspace"] / "evidence.json"
    assert _invoke(_verify_args(case, cassette, evidence)).exit_code == 0
    ev = json.loads(evidence.read_text(encoding="utf-8"))

    # P evidence + Q patch (same target/prev but different content) must be rejected zero-write.
    patch_q = json.loads(case["patch_path"].read_text(encoding="utf-8"))
    patch_q["patch_id"] = "patch-q"
    patch_q["operations"][0]["content"] = "Different instruction"
    patch_q_path = _write_json(tmp_path / "patch_q.json", patch_q)
    res_pq = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(patch_q_path),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_pq.exit_code == 2
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT
    assert (
        get_patch_ledger_rows(
            case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
        )
        == []
    )

    # Policy revocation/change (new policy self hash) rejects issued evidence.
    revoked = _policy_doc(case["workspace"], case["registry"], max_delta_cps="100")
    revoked_path = _write_json(tmp_path / "revoked_policy.json", revoked)
    res_rev = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(revoked_path),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_rev.exit_code == 2
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT

    # Parallel/foreign registry override rejected.
    other_db = tmp_path / "other.db"
    initialize_retro_schema(other_db)
    res_par = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
            "--registry",
            str(other_db),
        ]
    )
    assert res_par.exit_code == 2

    # Tamper evidence field -> rejected
    tampered = json.loads(evidence.read_text(encoding="utf-8"))
    tampered["gate"]["passed"] = True
    tampered["prev_file_sha256"] = "f" * 64
    tampered_path = _write_json(tmp_path / "tampered_ev.json", tampered)
    res_tamper = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(tampered_path),
        ]
    )
    assert res_tamper.exit_code == 2

    # Stale generation: evidence target_generation=0; fake committed head gen=1 with same disk hash.

    insert_patch_ledger_row(
        case["registry"],
        patch_id="fake-gen1",
        workspace_root_id="ws-retro-1",
        target_path="CLAUDE.md",
        target_generation=1,
        prev_file_sha256="a" * 64,
        new_file_sha256=ev["prev_file_sha256"],
        evidence_sha256=ev["evidence_sha256"],
        status="committed",
    )
    res_stale = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_stale.exit_code == 2
    res_stale_ok = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
            "--allow-stale",
        ]
    )
    assert res_stale_ok.exit_code == 0, res_stale_ok.output
    head = get_committed_head(
        case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert head is not None and head["target_generation"] == 2 and head["stale_override"] == 1
    rows = get_patch_ledger_rows(
        case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    applied = [row for row in rows if row["patch_id"] == "patch-1"]
    assert applied and applied[0]["stale_override"] == 1 and applied[0]["status"] == "committed"


def test_retro_apply_pending_reconciliation_crash_branches_and_staging_tamper(
    tmp_path: Path,
) -> None:

    case = _case(tmp_path)
    cassette = _build_cassette(tmp_path, benchmark=case["benchmark"])
    evidence = case["workspace"] / "evidence.json"
    assert _invoke(_verify_args(case, cassette, evidence)).exit_code == 0
    ev = json.loads(evidence.read_text(encoding="utf-8"))
    registry = case["registry"]

    # Branch A: pending row with disk == prev -> rolled_back + abort exit2
    insert_patch_ledger_row(
        registry,
        patch_id="crash-a",
        workspace_root_id="ws-retro-1",
        target_path="CLAUDE.md",
        target_generation=1,
        prev_file_sha256=ev["prev_file_sha256"],
        new_file_sha256=ev["projected_file_sha256"],
        evidence_sha256=ev["evidence_sha256"],
        status="pending",
    )
    res_a = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_a.exit_code == 2
    rows = get_patch_ledger_rows(registry, workspace_root_id="ws-retro-1", target_path="CLAUDE.md")
    assert rows[0]["status"] == "rolled_back"
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT

    # Third hash pending -> fail-closed manual, no status change
    case["target"].write_text("third hash\n", encoding="utf-8")
    insert_patch_ledger_row(
        registry,
        patch_id="crash-third",
        workspace_root_id="ws-retro-1",
        target_path="CLAUDE.md",
        target_generation=1,
        prev_file_sha256=ev["prev_file_sha256"],
        new_file_sha256=ev["projected_file_sha256"],
        evidence_sha256=ev["evidence_sha256"],
        status="pending",
    )
    res_third = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_third.exit_code == 2
    rows3 = get_patch_ledger_rows(registry, workspace_root_id="ws-retro-1", target_path="CLAUDE.md")
    assert rows3[-1]["status"] == "pending"

    # Branch B: pending row with disk == new -> fsync parent + committed
    update_patch_ledger_status(registry, int(rows3[-1]["ledger_id"]), status="rolled_back")
    case["target"].write_text(NEW_TEXT, encoding="utf-8")
    insert_patch_ledger_row(
        registry,
        patch_id="crash-b",
        workspace_root_id="ws-retro-1",
        target_path="CLAUDE.md",
        target_generation=1,
        prev_file_sha256=ev["prev_file_sha256"],
        new_file_sha256=ev["projected_file_sha256"],
        evidence_sha256=ev["evidence_sha256"],
        status="pending",
    )
    res_b = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    # Pending reconciled to committed; continued apply rejects mismatch but ledger is durable.
    assert res_b.exit_code == 2
    rows4 = get_patch_ledger_rows(registry, workspace_root_id="ws-retro-1", target_path="CLAUDE.md")
    assert rows4[-1]["status"] == "committed" and rows4[-1]["patch_id"] == "crash-b"

    # Staging external tamper leaves pending row and never replaces target.
    case5 = _case(tmp_path / "staging")
    cas5 = _build_cassette(tmp_path / "staging", benchmark=case5["benchmark"])
    ev5_path = case5["workspace"] / "ev.json"
    assert _invoke(_verify_args(case5, cas5, ev5_path)).exit_code == 0
    import agent_eval_workbench.analysis.retro_apply as apply_mod

    original_write_temp = apply_mod._write_temp

    def tampering_write_temp(target_path, data, projected_sha256, original_mode):
        tmp = original_write_temp(target_path, data, projected_sha256, original_mode)
        target_path.write_text("external write during staging\n", encoding="utf-8")
        return tmp

    apply_mod._write_temp = tampering_write_temp
    try:
        with pytest.raises(RetroPatchError) as exc:
            execute_retro_apply(
                policy_path=case5["policy"],
                patch_path=case5["patch_path"],
                evidence_path=ev5_path,
            )
    finally:
        apply_mod._write_temp = original_write_temp
    assert exc.value.error_code == "staging_external_tamper"
    assert case5["target"].read_text(encoding="utf-8") == "external write during staging\n"
    rows5 = get_patch_ledger_rows(
        case5["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert rows5 and rows5[0]["status"] == "pending"

    # Concurrent applies serialize on <registry>.lock after clearing the pending row.
    update_patch_ledger_status(case5["registry"], int(rows5[0]["ledger_id"]), status="rolled_back")
    case5["target"].write_text(OLD_TEXT, encoding="utf-8")
    outcomes: list[str] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        try:
            execute_retro_apply(
                policy_path=case5["policy"],
                patch_path=case5["patch_path"],
                evidence_path=ev5_path,
            )
            outcomes.append("ok")
        except Exception as exc:  # noqa: BLE001
            outcomes.append(type(exc).__name__)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 1
    rows5b = get_patch_ledger_rows(
        case5["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert sum(row["status"] == "committed" for row in rows5b) == 1
    assert (
        get_committed_head(
            case5["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
        )["target_generation"]
        == 1
    )


def test_retro_verify_missing_usage_and_no_repaired_flip_rejections(tmp_path: Path) -> None:
    case = _case(tmp_path)
    cassette = _build_cassette(tmp_path, benchmark=case["benchmark"])
    doc = json.loads(cassette.read_text(encoding="utf-8"))
    for entry in doc["exchanges"]:
        if entry["role"] == "candidate.continuation":
            entry["response"].pop("usage", None)
    no_usage = tmp_path / "strict_cassette.json"
    no_usage.write_text(json.dumps(doc), encoding="utf-8")
    out = case["workspace"] / "no_usage_ev.json"
    res = _invoke(_verify_args(case, no_usage, out))
    assert res.exit_code == 1, res.output
    payload = json.loads(res.output.splitlines()[-1])
    assert payload["gate"]["cps_status"] == "insufficient_data"
    assert any("usage" in reason for reason in payload["gate"]["reasons"])
    assert not out.exists()

    sub = tmp_path / "no_flip"
    sub.mkdir()
    case2 = _case(sub)
    cass2 = _build_cassette(sub, benchmark=case2["benchmark"], platform="no_flip")
    ev2 = case2["workspace"] / "no_flip_ev.json"
    res2 = _invoke(_verify_args(case2, cass2, ev2))
    assert res2.exit_code == 1, res2.output
    payload2 = json.loads(res2.output.splitlines()[-1])
    assert "no_repaired_cited_failure_flip" in payload2["gate"]["reasons"]
    assert not ev2.exists()


def test_retro_apply_a_to_b_to_a_copied_registry_concurrency_and_rollback_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)
    cassette = _build_cassette(tmp_path, benchmark=case["benchmark"])
    evidence = case["workspace"] / "evidence.json"
    assert _invoke(_verify_args(case, cassette, evidence)).exit_code == 0
    ev = json.loads(evidence.read_text(encoding="utf-8"))

    # Crash right after pending journal (backup failure) -> pending; retry rolls back; 3rd commits.
    import agent_eval_workbench.analysis.retro_apply as apply_mod

    original_backup = apply_mod._write_backup

    def failing_backup(target_path, data):
        raise RuntimeError("simulated crash before backup")

    monkeypatch.setattr(apply_mod, "_write_backup", failing_backup)
    with pytest.raises(RuntimeError):
        execute_retro_apply(
            policy_path=case["policy"], patch_path=case["patch_path"], evidence_path=evidence
        )
    monkeypatch.setattr(apply_mod, "_write_backup", original_backup)
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT
    rows = get_patch_ledger_rows(
        case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert rows and rows[0]["status"] == "pending"
    res_rollback = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_rollback.exit_code == 2
    rows = get_patch_ledger_rows(
        case["registry"], workspace_root_id="ws-retro-1", target_path="CLAUDE.md"
    )
    assert rows[0]["status"] == "rolled_back"

    # Retry is allowed after rollback and commits generation 1 atomically.
    res_ok = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert case["target"].read_text(encoding="utf-8") == NEW_TEXT

    # A -> B -> A: reverting disk externally after committed head is rejected.
    case["target"].write_text(OLD_TEXT, encoding="utf-8")
    res_aba = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    assert res_aba.exit_code == 2
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT

    # Copied registry cannot be substituted.
    copy_db = tmp_path / "copied_registry.db"
    copy_db.write_bytes(case["registry"].read_bytes())
    res_copy = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
            "--registry",
            str(copy_db),
        ]
    )
    assert res_copy.exit_code == 2

    assert ev["evidence_sha256"]
