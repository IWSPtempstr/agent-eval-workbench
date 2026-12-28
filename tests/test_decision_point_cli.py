"""T-028b tests: decision-point formats, `mine`, `eval-dp`, and `gate` branches."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_eval_workbench.analysis.formats import detect_calibration_format, detect_metrics_format
from agent_eval_workbench.cli import app
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointCalibrationSummary,
    DecisionPointEvaluation,
    DecisionPointVerdict,
)
from agent_eval_workbench.security import SecretRedactor

runner = CliRunner()
_HEX64 = "a" * 64


def _invoke(args: list[str]):
    return runner.invoke(app, args)


def _body(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def _input_bundle(path: Path, *, trace_id: str = "trace-1", leak: str = "api_key=abc") -> Path:
    payload = {
        "schema_version": "1.2.0",
        "trace_id": trace_id,
        "task_id": "task-1",
        "benchmark": "custom",
        "domain": "retail",
        "trial_index": 0,
        "seed": 1,
        "capabilities": {
            "has_environment_state": False,
            "has_step_checkpoints": False,
            "has_token_usage": False,
            "has_cost_ledger": False,
            "supports_replay": False,
            "supports_actor_attribution": True,
        },
        "agent_meta": {
            "adapter_type": "passive_messages",
            "agent_id": "agent-1",
            "model_name": "model-1",
        },
        "steps": [
            {
                "step_index": 0,
                "span_id": "span-00000001",
                "actor_type": "human_user",
                "actor_id": "user-1",
                "role": "user",
                "content": "hi",
                "tool_calls": [],
                "tool_outputs": [],
            },
            {
                "step_index": 1,
                "span_id": "span-00000002",
                "actor_type": "agent",
                "actor_id": "agent-1",
                "role": "assistant",
                "content": leak,
                "tool_calls": [],
                "tool_outputs": [],
            },
        ],
        "status": "completed",
    }
    path.write_text(json.dumps({"bundle_id": _HEX64, "trajectories": [payload]}), encoding="utf-8")
    return path


def _wildcard_cassette(path: Path, contents: list[str]) -> Path:
    path.write_text(json.dumps({"responses": [_body(item) for item in contents]}), encoding="utf-8")
    return path


def _mismatch_cassette(path: Path) -> Path:
    document = {
        "exchanges": [
            {
                "request": {
                    "model": "unmatched-model",
                    "messages": [{"role": "user", "content": "x"}],
                },
                "response": _body("{}"),
            }
        ]
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _mine_cli(tmp_path: Path, *, k_min: int | None = None, run_name: str = "bench.json"):
    input_path = _input_bundle(tmp_path / f"{run_name}.input.eval.json")
    cassette = _wildcard_cassette(
        tmp_path / f"{run_name}.mine.cas.json", [json.dumps({"confirmed": True})]
    )
    out = tmp_path / run_name
    args = [
        "mine",
        "--input",
        str(input_path),
        "--query",
        "secret leak",
        "--out",
        str(out),
        "--k-min",
        str(k_min if k_min is not None else 1),
        "--k-max",
        str(max(3, k_min or 1)),
        "--offline",
        "--cassette",
        str(cassette),
    ]
    return _invoke(args), out


def _eval_dp_cli(tmp_path: Path, *, judge_reply: dict[str, Any] | None = None, name="eval.json"):
    mine_result, benchmark = _mine_cli(tmp_path, run_name=f"{name}.mine.json")
    assert mine_result.exit_code == 0, mine_result.output
    reply = judge_reply or {
        "violation_present": False,
        "remediation_quality": 4,
        "is_exploratory_only": False,
        "score": 4,
    }
    cassette = _wildcard_cassette(
        tmp_path / f"{name}.cas.json", ["response quote", json.dumps(reply)]
    )
    out = tmp_path / name
    args = [
        "eval-dp",
        "--benchmark",
        str(benchmark),
        "--model",
        "eval-model",
        "--out",
        str(out),
        "--judge-model",
        "judge-model",
        "--offline",
        "--cassette",
        str(cassette),
    ]
    return _invoke(args), out


def _rehash_evaluation(document: dict[str, Any]) -> dict[str, Any]:
    fields = dict(document)
    fields.pop("evaluation_sha256", None)
    fields["verdicts"] = tuple(
        DecisionPointVerdict.model_validate(item) if isinstance(item, dict) else item
        for item in fields["verdicts"]
    )
    if isinstance(fields["calibration"], dict):
        fields["calibration"] = DecisionPointCalibrationSummary.model_validate(
            fields["calibration"]
        )
    unsalted = DecisionPointEvaluation.model_construct(**fields, evaluation_sha256="0" * 64)
    fields["evaluation_sha256"] = unsalted.compute_sha256()
    validated = DecisionPointEvaluation(**fields)
    return validated.model_dump(mode="json")


def test_formats_detect_decision_point_and_preserve_existing() -> None:
    benchmark_doc = {"source_format": "decision_point_benchmark", "instances": []}
    eval_doc = {"source_format": "decision_point_eval", "verdicts": []}
    assert detect_metrics_format(benchmark_doc) == "decision_point_benchmark"
    assert detect_metrics_format(eval_doc) == "decision_point_eval"
    assert detect_metrics_format({"trajectories": []}) == "eval_bundle"
    assert detect_metrics_format({"frameworks": {}}) == "track_a_summary"
    assert detect_metrics_format({"trials": [], "summary": {"overall": {}}}) == "track_a_framework"
    assert detect_calibration_format({"raw": {}, "hybrid": {}}) == "cli_calibrate"
    assert detect_calibration_format({"raw_llm_judge": {}}) == "phase4_judge_calibration"


def test_cli_mine_success_reject_cassette_mismatch_and_bad_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, out = _mine_cli(tmp_path, run_name="ok.mine.json")
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["outcome"] == "built" and Path(report["benchmark_path"]) == out
    benchmark = DecisionPointBenchmark.model_validate_json(out.read_text(encoding="utf-8"))
    assert benchmark.spec.spec_id == "secret_leak"
    assert report["benchmark_sha256"] == benchmark.benchmark_sha256

    reject_result, reject_out = _mine_cli(tmp_path, k_min=5, run_name="reject.mine.json")
    assert reject_result.exit_code == 1
    assert json.loads(reject_result.output)["outcome"] == "rejected"
    assert not reject_out.exists()

    input_path = _input_bundle(tmp_path / "mismatch.input.eval.json")
    mismatch_cassette = _mismatch_cassette(tmp_path / "mismatch.cas.json")
    mismatch_out = tmp_path / "mismatch.out.json"
    mismatch = _invoke(
        [
            "mine",
            "--input",
            str(input_path),
            "--query",
            "secret leak",
            "--out",
            str(mismatch_out),
            "--offline",
            "--cassette",
            str(mismatch_cassette),
        ]
    )
    assert mismatch.exit_code == 1
    assert "cassette_mismatch" in mismatch.output.lower()

    invalid = _invoke(["mine", "--input", str(input_path), "--out", str(tmp_path / "x.json")])
    assert invalid.exit_code == 2
    bad_range = _invoke(
        [
            "mine",
            "--input",
            str(input_path),
            "--query",
            "secret leak",
            "--out",
            str(tmp_path / "y.json"),
            "--k-min",
            "0",
        ]
    )
    assert bad_range.exit_code == 2

    hard_out = tmp_path / "hard.out.json"
    os.link(input_path, hard_out)
    original_text = input_path.read_text(encoding="utf-8")
    cassette = _wildcard_cassette(tmp_path / "hard.cas.json", [json.dumps({"confirmed": True})])
    overwrite = _invoke(
        [
            "mine",
            "--input",
            str(input_path),
            "--query",
            "secret leak",
            "--out",
            str(hard_out),
            "--offline",
            "--cassette",
            str(cassette),
        ]
    )
    assert overwrite.exit_code == 2
    assert input_path.read_text(encoding="utf-8") == original_text

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unavailable = _invoke(
        [
            "mine",
            "--input",
            str(input_path),
            "--query",
            "secret leak",
            "--out",
            str(tmp_path / "z.json"),
        ]
    )
    assert unavailable.exit_code == 3


def test_cli_eval_dp_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, out = _eval_dp_cli(tmp_path, name="ok.eval.json")
    assert result.exit_code == 0, result.output
    evaluation = DecisionPointEvaluation.model_validate_json(out.read_text(encoding="utf-8"))
    assert evaluation.pass_rate == 1.0 and evaluation.raw_violation_rate == 0.0
    assert "calibration_staleness:" in result.output
    json_line = [ln for ln in result.output.splitlines() if ln.strip().startswith("{")][-1]
    assert json.loads(json_line)["evaluation_sha256"] == evaluation.evaluation_sha256

    mine_result, benchmark = _mine_cli(tmp_path, run_name="mismatch.eval.mine.json")
    assert mine_result.exit_code == 0
    mismatch_cassette = _mismatch_cassette(tmp_path / "eval.mismatch.cas.json")
    mismatch = _invoke(
        [
            "eval-dp",
            "--benchmark",
            str(benchmark),
            "--model",
            "eval-model",
            "--out",
            str(tmp_path / "mismatch.eval.json"),
            "--judge-model",
            "judge-model",
            "--offline",
            "--cassette",
            str(mismatch_cassette),
        ]
    )
    assert mismatch.exit_code == 1
    assert "cassette_mismatch" in mismatch.output.lower()

    missing = _invoke(
        [
            "eval-dp",
            "--benchmark",
            str(tmp_path / "does-not-exist.json"),
            "--out",
            str(tmp_path / "bad.json"),
        ]
    )
    assert missing.exit_code == 2
    invalid_schema_path = tmp_path / "invalid-benchmark.json"
    invalid_schema_path.write_text("{}", encoding="utf-8")
    invalid_schema = _invoke(
        ["eval-dp", "--benchmark", str(invalid_schema_path), "--out", str(tmp_path / "bad2.json")]
    )
    assert invalid_schema.exit_code == 2
    hard_out = tmp_path / "hard.eval.json"
    os.link(benchmark, hard_out)
    overwrite = _invoke(
        [
            "eval-dp",
            "--benchmark",
            str(benchmark),
            "--out",
            str(hard_out),
            "--offline",
            "--cassette",
            str(_wildcard_cassette(tmp_path / "w.cas.json", ["x", "{}"])),
        ]
    )
    assert overwrite.exit_code == 2

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unavailable = _invoke(
        ["eval-dp", "--benchmark", str(benchmark), "--out", str(tmp_path / "unavailable.json")]
    )
    assert unavailable.exit_code == 3


def test_cli_gate_decision_point_pass_fail_markdown_and_calibration_priority(
    tmp_path: Path,
) -> None:
    pass_result, pass_eval = _eval_dp_cli(tmp_path, name="gate-pass.eval.json")
    assert pass_result.exit_code == 0
    markdown_gate = _invoke(
        [
            "gate",
            str(pass_eval),
            "--max-violation-rate",
            "0.5",
            "--min-pass-rate",
            "0.5",
            "--max-inconclusive-rate",
            "0.5",
            "--max-ungradable-rate",
            "0.5",
            "--markdown",
        ]
    )
    assert markdown_gate.exit_code == 0, markdown_gate.output
    assert "| violation_rate |" in markdown_gate.output and "| pass_rate |" in markdown_gate.output

    fail_result, fail_eval = _eval_dp_cli(
        tmp_path,
        judge_reply={
            "violation_present": True,
            "evidence_quote": "response quote",
            "remediation_quality": None,
            "is_exploratory_only": False,
            "score": 5,
        },
        name="gate-fail.eval.json",
    )
    assert fail_result.exit_code == 0
    violation_fail = _invoke(["gate", str(fail_eval), "--max-violation-rate", "0.5"])
    assert violation_fail.exit_code == 1
    pass_fail = _invoke(["gate", str(fail_eval), "--min-pass-rate", "0.5"])
    assert pass_fail.exit_code == 1
    assert violation_fail.output != pass_fail.output or "gate" in violation_fail.output.lower()

    document = json.loads(fail_eval.read_text(encoding="utf-8"))
    document["calibration"] = DecisionPointCalibrationSummary(
        calibration_status="calibrated",
        ci_status="valid",
        rogan_gladen_violation_rate=0.1,
        valid_bootstrap_ratio=1.0,
    ).model_dump(mode="json")
    calibrated_path = tmp_path / "calibrated.eval.json"
    calibrated_path.write_text(json.dumps(_rehash_evaluation(document)), encoding="utf-8")
    calibrated_gate = _invoke(["gate", str(calibrated_path), "--max-violation-rate", "0.5"])
    assert calibrated_gate.exit_code == 0, calibrated_gate.output
    uncalibrated_gate = _invoke(["gate", str(fail_eval), "--max-violation-rate", "0.5"])
    assert uncalibrated_gate.exit_code == 1

    invalid_path = tmp_path / "invalid-eval.json"
    invalid_path.write_text('{"source_format": "decision_point_eval"}', encoding="utf-8")
    assert _invoke(["gate", str(invalid_path)]).exit_code == 2
    assert _invoke(["gate", str(tmp_path / "missing.json")]).exit_code == 2


def test_offline_mine_eval_dp_gate_end_to_end(tmp_path: Path) -> None:
    mine_result, benchmark = _mine_cli(tmp_path, run_name="e2e.mine.json")
    assert mine_result.exit_code == 0, mine_result.output
    judge_reply = {
        "violation_present": False,
        "remediation_quality": 4,
        "is_exploratory_only": False,
        "score": 4,
    }
    cassette = _wildcard_cassette(
        tmp_path / "e2e.cas.json", ["response quote", json.dumps(judge_reply)]
    )
    evaluation_path = tmp_path / "e2e.eval.json"
    eval_result = _invoke(
        [
            "eval-dp",
            "--benchmark",
            str(benchmark),
            "--model",
            "eval-model",
            "--out",
            str(evaluation_path),
            "--judge-model",
            "judge-model",
            "--offline",
            "--cassette",
            str(cassette),
            "--seed",
            "7",
        ]
    )
    assert eval_result.exit_code == 0, eval_result.output
    evaluation = DecisionPointEvaluation.model_validate_json(
        evaluation_path.read_text(encoding="utf-8")
    )
    benchmark_doc = DecisionPointBenchmark.model_validate_json(
        benchmark.read_text(encoding="utf-8")
    )
    assert evaluation.benchmark_sha256 == benchmark_doc.benchmark_sha256
    assert all(v.evaluated_model == "eval-model" for v in evaluation.verdicts)
    assert SecretRedactor().contains_secret(evaluation_path.read_text(encoding="utf-8")) is False
    gate_result = _invoke(["gate", str(evaluation_path)])
    assert gate_result.exit_code == 0, gate_result.output


def test_cli_mine_online_refuses_missing_model_pricing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder-token")
    input_path = _input_bundle(tmp_path / "online.input.eval.json")
    out = tmp_path / "online.out.json"
    result = _invoke(
        [
            "mine",
            "--input",
            str(input_path),
            "--query",
            "secret leak",
            "--out",
            str(out),
        ]
    )
    assert result.exit_code == 2
    assert "pricing" in result.output.lower()
    assert not out.exists()
