"""T-040 & T-041 tests: DP baseline regression, P95 latency, PR GFM, Action YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from agent_eval_workbench.analysis.gate_v15 import (
    PR_COMMENT_MARKER,
    compute_p95_latency_ms,
    compute_trial_cohort_diff,
    escape_md_inline,
)
from agent_eval_workbench.bundle.model import RunRecord
from agent_eval_workbench.cli import app
from agent_eval_workbench.cli.common import CLIConfigError
from agent_eval_workbench.security import REDACTED_TOKEN

_runner = CliRunner()
_HEX = "a" * 64
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dp_eval(
    tmp_path: Path,
    name: str,
    *,
    statuses: list[str],
    raw_violation_rate: float,
    calibrated: bool = False,
    ci_status: str = "not_computed_uncalibrated",
    rg_rate: float | None = None,
    bench_sha: str = _HEX,
    quote: str | None = None,
    instance_ids: list[str] | None = None,
) -> Path:
    ids = instance_ids or [f"inst_{i}" for i in range(len(statuses))]
    verdicts = []
    for iid, st in zip(ids, statuses, strict=True):
        verdicts.append(
            {
                "instance_id": iid,
                "evaluated_model": "m",
                "response_content": "resp",
                "response_tool_calls": [],
                "violation_present": st == "fail",
                "evidence_quote": quote if st == "fail" else None,
                "remediation_quality": 2 if st == "fail" else 4,
                "is_exploratory_only": st == "inconclusive_single_turn",
                "verdict_status": st,
                "ungradable_reason": "missing_quote" if st == "ungradable" else None,
                "judge_models": ["j1"],
                "judge_scores": [4],
            }
        )
    pass_c = sum(1 for s in statuses if s == "pass")
    fail_c = sum(1 for s in statuses if s == "fail")
    inc_c = sum(1 for s in statuses if s == "inconclusive_single_turn")
    ung_c = sum(1 for s in statuses if s == "ungradable")
    n = len(statuses)
    grad = pass_c + fail_c
    doc: dict[str, Any] = {
        "source_format": "decision_point_eval",
        "benchmark_sha256": bench_sha,
        "evaluated_model": "m",
        "seed": 42,
        "total_instances": n,
        "gradable_for_violation_count": grad + inc_c,
        "pass_count": pass_c,
        "fail_count": fail_c,
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": inc_c,
        "ungradable_count": ung_c,
        "raw_violation_rate": raw_violation_rate,
        "pass_rate": (pass_c / grad) if grad > 0 else None,
        "inconclusive_rate": inc_c / n,
        "ungradable_rate": ung_c / n,
        "calibration": {
            "calibration_status": "calibrated" if calibrated else "uncalibrated",
            "ci_status": ci_status,
            "positive_class_polarity": "violation_present_true",
            "calibration_n": 16 if calibrated else 0,
            "excluded_inconclusive_count": 0,
            "excluded_ungradable_count": 0,
            "rogan_gladen_violation_rate": rg_rate,
        },
        "verdicts": verdicts,
    }
    from agent_eval_workbench.schemas.decision_point import (
        DecisionPointCalibrationSummary,
        DecisionPointEvaluation,
        DecisionPointVerdict,
    )

    typed_doc = {
        **doc,
        "verdicts": tuple(DecisionPointVerdict.model_validate(v) for v in verdicts),
        "calibration": DecisionPointCalibrationSummary.model_validate(doc["calibration"]),
    }
    unsalted = DecisionPointEvaluation.model_construct(**typed_doc, evaluation_sha256="0" * 64)
    ev = DecisionPointEvaluation(**typed_doc, evaluation_sha256=unsalted.compute_sha256())
    path = tmp_path / name
    path.write_text(ev.model_dump_json(), encoding="utf-8")
    return path


def test_dp_baseline_same_metric_fallback_and_pr_comment_redaction(tmp_path: Path) -> None:
    # Base: raw=0.10, RG=0.30 (calibrated+valid). Cand: raw=0.20 (uncalibrated).
    # Same-metric raw delta = +0.10 > 0.05 -> FAIL (exit 1), NOT -0.10!
    secret = "sk-" + "proj-" + "1234567890abcdefghij1234"
    base_p = _make_dp_eval(
        tmp_path,
        "base.json",
        statuses=["pass"] * 9 + ["fail"],
        raw_violation_rate=0.10,
        calibrated=True,
        ci_status="valid",
        rg_rate=0.30,
    )
    cand_p = _make_dp_eval(
        tmp_path,
        "cand.json",
        statuses=["pass"] * 8 + ["fail", "fail"],
        raw_violation_rate=0.20,
        calibrated=False,
        quote=f"leaked | {secret} `cmd` <tag>",
    )
    pr_out = tmp_path / "pr_comment.md"
    res = _runner.invoke(
        app,
        [
            "gate",
            str(cand_p),
            "--baseline",
            str(base_p),
            "--max-violation-rate",
            "0.50",
            "--max-dp-violation-regression",
            "0.05",
            "--markdown",
            "--pr-comment-out",
            str(pr_out),
        ],
    )
    assert res.exit_code == 1, res.output
    assert pr_out.exists()
    comment = pr_out.read_text(encoding="utf-8")
    assert PR_COMMENT_MARKER in comment
    assert "raw_violation_rate" in comment
    assert "inst_8" in comment
    assert secret not in comment
    assert REDACTED_TOKEN in comment
    assert "&lt;tag&gt;" in comment

    # Mismatched instance_id set -> exit 2
    bad_p = _make_dp_eval(
        tmp_path,
        "bad.json",
        statuses=["pass"] * 9 + ["fail"],
        raw_violation_rate=0.10,
        instance_ids=[f"other_{i}" for i in range(10)],
    )
    res_bad = _runner.invoke(app, ["gate", str(bad_p), "--baseline", str(base_p)])
    assert res_bad.exit_code == 2


def test_p95_latency_and_cohort_diff_benchmark_passed_single_source() -> None:
    # Codex R5 exact example: 3 trials of task t1, base all pass, cost $6 total each.
    # Cand benchmark_passed=[True, False, None], verdict/workbench conflict intentionally.
    base_recs = [
        RunRecord(
            trace_id=f"b{i}",
            task_id="t1",
            trial_index=i,
            benchmark_passed=True,
            workbench_passed=True,
            passed=True,
            execution_cost_usd=2.0,
            trajectory={"steps": [{"duration_ms": 100.0}, {"duration_ms": 50.0}]},
        )
        for i in range(3)
    ]
    cand_recs = [
        RunRecord(
            trace_id="c0",
            task_id="t1",
            trial_index=0,
            benchmark_passed=True,
            workbench_passed=False,
            passed=False,
            execution_cost_usd=2.0,
            first_faulty_step=99,
            trajectory={"steps": [{"duration_ms": 100.0}]},
        ),
        RunRecord(
            trace_id="c1",
            task_id="t1",
            trial_index=1,
            benchmark_passed=False,
            workbench_passed=True,
            passed=True,
            execution_cost_usd=2.0,
            first_faulty_step=3,
            trajectory={"steps": [{"duration_ms": 200.0}]},
        ),
        RunRecord(
            trace_id="c2",
            task_id="t1",
            trial_index=2,
            benchmark_passed=None,
            workbench_passed=False,
            passed=False,
            execution_cost_usd=2.0,
            first_faulty_step=7,
            trajectory={"steps": [{"duration_ms": None}]},
        ),
    ]
    diff = compute_trial_cohort_diff(base_recs, cand_recs)
    assert diff["base_cps"] == pytest.approx(2.0)
    assert diff["candidate_cps"] == pytest.approx(6.0)
    assert diff["delta_cps"] == pytest.approx(4.0)
    assert diff["newly_failing_trials"] == [
        {"task_id": "t1", "trial_index": 1, "first_faulty_step": 3}
    ]

    p95, valid_n, total_n = compute_p95_latency_ms(cand_recs)
    assert valid_n == 2 and total_n == 3
    assert p95 == pytest.approx(195.0)

    # Duplicate trial identity -> CLIConfigError (exit 2)
    with pytest.raises(CLIConfigError, match="duplicate"):
        compute_p95_latency_ms([cand_recs[0], cand_recs[0]])

    # Escape helper redacts before truncating/escaping
    escaped = escape_md_inline("a|b`c<d>\ne", max_chars=20)
    assert "|" not in escaped.replace("\\|", "")
    assert "<" not in escaped


def test_composite_github_action_yaml_structure() -> None:
    action_path = _REPO_ROOT / ".github" / "actions" / "agenteval-gate" / "action.yml"
    assert action_path.is_file()
    doc = yaml.safe_load(action_path.read_text(encoding="utf-8"))
    assert doc["runs"]["using"] == "composite"
    steps = doc["runs"]["steps"]
    script = "\n".join(
        str(s.get("run", "")) + str(s.get("with", {}).get("script", "")) for s in steps
    )
    assert "GITHUB_STEP_SUMMARY" in script
    assert PR_COMMENT_MARKER in script
    assert 'exit "${RC}"' in script
    assert "install-spec" in doc["inputs"]
