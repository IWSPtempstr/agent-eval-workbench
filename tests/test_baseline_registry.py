"""T-042 tests: SQLite baseline registry, staleness warnings, and label-dp --merge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_eval_workbench.analysis.baseline_registry import (
    check_calibration_staleness,
    merge_calibration_label_files,
    query_baseline_trend,
    record_baseline_run,
    resolve_baseline_artifact,
)
from agent_eval_workbench.cli import app
from agent_eval_workbench.cli_common import CLIConfigError
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointCalibrationSummary,
    DecisionPointEvaluation,
    DecisionPointVerdict,
)

_runner = CliRunner()
_HEX = "b" * 64


def _write_dp_eval(tmp_path: Path, name: str, *, raw_viol: float = 0.1) -> Path:
    verdict = DecisionPointVerdict(
        instance_id="i0",
        evaluated_model="eval-m",
        response_content="ok",
        response_tool_calls=(),
        violation_present=raw_viol > 0,
        evidence_quote="ok" if raw_viol > 0 else None,
        remediation_quality=4,
        is_exploratory_only=False,
        verdict_status="fail" if raw_viol > 0 else "pass",
        ungradable_reason=None,
        judge_models=("j1",),
        judge_scores=(4,),
    )
    cal = DecisionPointCalibrationSummary(
        calibration_status="uncalibrated",
        ci_status="not_computed_uncalibrated",
        positive_class_polarity="violation_present_true",
        calibration_n=0,
        excluded_inconclusive_count=0,
        excluded_ungradable_count=0,
    )
    fields: dict[str, Any] = {
        "benchmark_sha256": _HEX,
        "evaluated_model": "eval-m",
        "seed": 42,
        "total_instances": 1,
        "gradable_for_violation_count": 1,
        "pass_count": 0 if raw_viol > 0 else 1,
        "fail_count": 1 if raw_viol > 0 else 0,
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": 0,
        "ungradable_count": 0,
        "raw_violation_rate": raw_viol,
        "pass_rate": 0.0 if raw_viol > 0 else 1.0,
        "inconclusive_rate": 0.0,
        "ungradable_rate": 0.0,
        "calibration": cal,
        "verdicts": (verdict,),
    }
    unsalted = DecisionPointEvaluation.model_construct(**fields, evaluation_sha256="0" * 64)
    ev = DecisionPointEvaluation(**fields, evaluation_sha256=unsalted.compute_sha256())
    p = tmp_path / name
    p.write_text(ev.model_dump_json(), encoding="utf-8")
    return p


def test_registry_record_resolve_tamper_and_secret_path(tmp_path: Path) -> None:
    db = tmp_path / "registry.db"
    base_p = _write_dp_eval(tmp_path, "base.json", raw_viol=0.0)
    cand_p = _write_dp_eval(tmp_path, "cand.json", raw_viol=0.0)

    row = record_baseline_run(
        db,
        artifact_path=base_p,
        git_branch="main",
        git_sha="abc123",
        gate_passed=True,
        k=3,
    )
    assert row["artifact_type"] == "decision_point_eval"
    assert row["task_set_sha256"] == _HEX

    # Mutually exclusive --baseline and --baseline-branch -> exit 2
    res_mutex = _runner.invoke(
        app,
        [
            "gate",
            str(cand_p),
            "--baseline",
            str(base_p),
            "--baseline-branch",
            "main",
            "--registry",
            str(db),
        ],
    )
    assert res_mutex.exit_code == 2

    # Valid auto-resolved gate via --baseline-branch main
    res_ok = _runner.invoke(
        app,
        [
            "gate",
            str(cand_p),
            "--baseline-branch",
            "main",
            "--registry",
            str(db),
            "--max-violation-rate",
            "0.5",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output

    # Trend query returns recorded row
    trend = query_baseline_trend(db, git_branch="main")
    assert len(trend) == 1
    assert trend[0]["git_sha"] == "abc123"

    # Tampered baseline bytes -> rejected with CLIConfigError / exit 2
    base_p.write_text(base_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(CLIConfigError, match="modified/tampered"):
        resolve_baseline_artifact(
            db,
            candidate_path=cand_p,
            candidate_doc=json.loads(cand_p.read_text(encoding="utf-8")),
            artifact_type="decision_point_eval",
            git_branch="main",
            k=3,
        )

    # Secret in artifact path -> rejected
    secret_name = "sk-" + "proj-" + "1234567890abcdef123456"
    secret_p = _write_dp_eval(tmp_path, f"{secret_name}.json", raw_viol=0.0)
    with pytest.raises(CLIConfigError, match="secret"):
        record_baseline_run(db, artifact_path=secret_p, git_branch="main")

    # Secret in caller metadata (model / git_branch / git_sha / run_id / created_at) -> rejected
    for kwargs in (
        {"git_branch": secret_name},
        {"git_branch": "main", "model_override": secret_name},
        {"git_branch": "main", "git_sha": secret_name},
        {"git_branch": "main", "run_id": secret_name},
        {"git_branch": "main", "created_at": secret_name},
    ):
        with pytest.raises(CLIConfigError, match="secret"):
            record_baseline_run(db, artifact_path=cand_p, **kwargs)

    # CLI baseline record requires explicit --gate-passed or --gate-failed
    res_no_gate = _runner.invoke(app, ["baseline", "record", str(cand_p), "--registry", str(db)])
    assert res_no_gate.exit_code == 2

    # gate on uncalibrated dp eval emits calibration_staleness warning to stderr
    res_warn = _runner.invoke(
        app,
        ["gate", str(cand_p), "--max-violation-rate", "0.5"],
    )
    assert res_warn.exit_code == 0
    assert "calibration_staleness:" in res_warn.output


def test_calibration_staleness_warnings(tmp_path: Path) -> None:
    p = _write_dp_eval(tmp_path, "ev.json", raw_viol=0.0)
    ev = DecisionPointEvaluation.model_validate_json(p.read_text(encoding="utf-8"))
    warns = check_calibration_staleness(
        ev, expected_benchmark_sha256=_HEX, label_records=[{"instance_id": "i0"}]
    )
    assert any("uncalibrated" in w for w in warns)
    assert any("legacy/unbound" in w for w in warns)

    warns_drift = check_calibration_staleness(
        ev,
        expected_benchmark_sha256=_HEX,
        label_records=[{"instance_id": "i0", "benchmark_sha256": "c" * 64}],
    )
    assert any("drift" in w for w in warns_drift)


def test_label_dp_merge_null_fill_and_atomic_conflict_reject(tmp_path: Path) -> None:
    f1 = tmp_path / "l1.json"
    f2 = tmp_path / "l2.json"
    f_conflict = tmp_path / "l_conflict.json"
    out = tmp_path / "merged.json"
    base_rec = {
        "schema_version": "1.3.0",
        "instance_id": "i0",
        "source": "continuation",
        "evaluated_model": "eval-m",
        "response_sha256": "d" * 64,
        "judge_models": ["j1"],
        "judge_verdict_status": "pass",
        "judge_violation_present": False,
        "human_violation_present": None,
    }
    f1.write_text(json.dumps([base_rec]), encoding="utf-8")
    f2.write_text(json.dumps([{**base_rec, "human_violation_present": False}]), encoding="utf-8")
    f_conflict.write_text(
        json.dumps([{**base_rec, "human_violation_present": True}]), encoding="utf-8"
    )

    # None + False -> False
    merged = merge_calibration_label_files([f1, f2], out)
    assert len(merged) == 1
    assert merged[0]["human_violation_present"] is False
    saved_before = out.read_text(encoding="utf-8")

    # False vs True conflict -> exit 2 & preserve existing output untouched
    res_conf = _runner.invoke(
        app,
        ["label-dp", "--merge", str(f2), "--merge", str(f_conflict), "--out", str(out)],
    )
    assert res_conf.exit_code == 2
    assert out.read_text(encoding="utf-8") == saved_before
