"""CI fixture, workflow contract, and offline B-track regression gate tests."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from agent_eval_workbench.analysis.bundles import extract_bundle_data, summarize_bundle
from agent_eval_workbench.cli import app
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import EvaluationResult, MetricsResult
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE = REPO_ROOT / "examples" / "ci_baseline.eval.json"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
runner = CliRunner()


def _invoke(args: list[str]) -> Any:
    return runner.invoke(app, args)


def _output(result: Any) -> str:
    text = str(result.output)
    if getattr(result, "stderr_bytes", None):
        try:
            stderr = result.stderr
        except ValueError:
            stderr = ""
        if stderr and stderr not in text:
            text = f"{text}\n{stderr}"
    return text


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for var in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(var, None)
    return env


def _run_cli_subprocess(args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "agent_eval_workbench.cli", *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=_clean_env(),
        timeout=timeout,
        check=False,
    )


def _ci_gate_args(candidate: Path) -> list[str]:
    return [
        "gate",
        str(candidate),
        "--baseline",
        str(BASELINE),
        "--offline",
        "--k",
        "3",
        "--min-pass-hat-k",
        "0.60",
        "--min-coverage",
        "0.90",
        "--min-gradable-coverage",
        "0.90",
        "--max-regression-pp",
        "5.0",
        "--max-cost-per-solved",
        "0.05",
        "--max-guardrail-violations",
        "0",
        "--markdown",
    ]


def _load_baseline() -> dict[str, Any]:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def _write_mutated_bundle(tmp_path: Path, name: str, mutate: Any) -> Path:
    doc = _load_baseline()
    mutate(doc)
    doc.pop("bundle_id", None)
    rewritten = EvalBundle.model_validate(doc).model_dump(mode="json")
    path = tmp_path / name
    path.write_text(canonical_json(rewritten), encoding="utf-8")
    return path


def _job_commands(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job.get("steps", []))


def _job_uses(job: dict[str, Any]) -> list[str]:
    return [str(step.get("uses", "")) for step in job.get("steps", []) if step.get("uses")]


def test_checked_in_baseline_bundle_is_compatible_and_valid() -> None:
    doc = _load_baseline()
    bundle = EvalBundle.model_validate(doc)
    assert doc["bundle_id"] == bundle.bundle_id
    assert len(bundle.trajectories) == 9
    assert len({traj.task_id for traj in bundle.trajectories}) == 3
    trials_by_task: dict[str, set[int]] = {}
    for traj in bundle.trajectories:
        assert traj.schema_version == "1.2.0"
        assert traj.trial_index >= 0
        assert traj.domain == "retail"
        trials_by_task.setdefault(traj.task_id, set()).add(traj.trial_index)
    assert all(indices == {0, 1, 2} for indices in trials_by_task.values())

    derived = doc["execution_metadata"]["derived"]
    evaluations = [EvaluationResult.model_validate(item) for item in derived["evaluations"]]
    metrics = [MetricsResult.model_validate(item) for item in derived["metrics"]]
    assert len(evaluations) == 9
    assert len(metrics) == 1
    assert metrics[0].pass_pow_k == pytest.approx(1.0)

    data = extract_bundle_data(BASELINE, doc)
    cohort = sorted({record.task_id for record in data.records})
    summary = summarize_bundle(
        data,
        k=3,
        cohort_task_ids=cohort,
        min_coverage=0.90,
        min_gradable_coverage=0.90,
    )
    assert summary.pass_pow_k is not None and summary.pass_pow_k == pytest.approx(1.0)
    assert summary.cost_per_solved is not None and summary.cost_per_solved <= 0.05
    assert summary.guardrail_violations == 0
    assert summary.task_coverage_k == pytest.approx(1.0)
    assert summary.gradable_rate == pytest.approx(1.0)


def test_ci_workflow_yaml_contract_and_no_hardcoded_secrets() -> None:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    assert isinstance(workflow, dict)

    triggers = workflow.get("on")
    if triggers is None:
        triggers = workflow.get(True)
    assert isinstance(triggers, dict)
    assert {"push", "pull_request", "workflow_dispatch"} <= set(triggers)
    for event in ("push", "pull_request"):
        branches = triggers[event].get("branches")
        assert branches == ["main"] or "main" in (branches or [])
    assert workflow.get("permissions", {}).get("contents") == "read"

    jobs = workflow["jobs"]
    for job_name in ("lint-and-test", "ui-build-check", "eval-regression-gate"):
        assert job_name in jobs, job_name

    lint = jobs["lint-and-test"]
    lint_commands = _job_commands(lint)
    assert "ruff check ." in lint_commands
    assert "ruff format --check ." in lint_commands
    assert "pytest -q" in lint_commands
    assert '-e ".[dev]"' in lint_commands
    lint_uses = _job_uses(lint)
    assert any(use.startswith("actions/checkout@v4") for use in lint_uses)
    setup_python = [
        step
        for step in lint["steps"]
        if str(step.get("uses", "")).startswith("actions/setup-python@v5")
    ]
    assert setup_python
    assert str(setup_python[0]["with"]["python-version"]) == "3.12"

    ui = jobs["ui-build-check"]
    ui_commands = _job_commands(ui)
    assert "pnpm --dir ui install --frozen-lockfile" in ui_commands
    assert "pnpm --dir ui run typecheck" in ui_commands
    assert "pnpm --dir ui run build" in ui_commands
    assert "_web_assets/report_template.html" in ui_commands
    ui_uses = _job_uses(ui)
    assert "pnpm/action-setup@v4" in ui_uses
    assert "actions/setup-node@v4" in ui_uses
    assert "actions/upload-artifact@v4" in ui_uses
    setup_node = [
        step
        for step in ui["steps"]
        if str(step.get("uses", "")).startswith("actions/setup-node@v4")
    ]
    assert str(setup_node[0]["with"]["node-version"]) == "22"

    eval_job = jobs["eval-regression-gate"]
    assert eval_job["needs"] == "lint-and-test"
    eval_commands = _job_commands(eval_job)
    assert "agenteval run" not in eval_commands
    assert "agenteval ingest --input ci_btrack_messages.jsonl" in eval_commands
    assert "agenteval gate examples/ci_baseline.eval.json" in eval_commands
    assert "--baseline examples/ci_baseline.eval.json" in eval_commands
    assert "agenteval gate examples/benchmarks/v12_dp_eval_gpt6luna.json" in eval_commands
    assert "--baseline examples/benchmarks/v12_dp_eval_deepseek.json" in eval_commands
    assert "--offline" in eval_commands
    assert "--markdown" in eval_commands
    assert "GITHUB_STEP_SUMMARY" in eval_commands
    assert "failing control" in eval_commands.lower()
    assert "control_code" in eval_commands and "-ne 1" in eval_commands
    assert (
        "agenteval bundle ci_btrack_candidate.eval.json --output dist_report/report.html"
        in eval_commands
    )
    eval_uses = _job_uses(eval_job)
    assert "actions/upload-artifact@v4" in eval_uses

    pages = jobs.get("pages")
    assert pages is not None
    assert set(pages.get("needs") or []) == {"eval-regression-gate", "ui-build-check"}
    assert "github.event_name == 'push'" in str(pages.get("if", ""))
    assert "refs/heads/main" in str(pages.get("if", ""))
    assert pages.get("permissions", {}).get("pages") == "write"
    assert pages.get("permissions", {}).get("id-token") == "write"
    pages_commands = _job_commands(pages)
    assert "agenteval run" not in pages_commands
    assert "agenteval ingest --input ci_btrack_messages.jsonl" in pages_commands
    assert "agenteval bundle ci_btrack_candidate.eval.json --output _site" in pages_commands
    pages_uses = _job_uses(pages)
    assert "actions/upload-pages-artifact@v3" in pages_uses
    assert "actions/deploy-pages@v4" in pages_uses

    assert re.search(r"sk-[A-Za-z0-9_-]{12,}", text) is None
    assert "${{ secrets." not in text
    assert SecretRedactor(include_env=False).contains_secret(text) is False


def test_baseline_self_gate_with_cassette_passes() -> None:
    result = _invoke(_ci_gate_args(BASELINE))
    assert result.exit_code == 0, _output(result)
    assert "Overall: **PASS**" in _output(result)
    assert "| Check | Value | Threshold | Status | Detail |" in _output(result)


def test_offline_cli_subprocess_gate_passes(tmp_path: Path) -> None:
    candidate = tmp_path / "ci_candidate.eval.json"
    candidate.write_bytes(BASELINE.read_bytes())
    gate = _run_cli_subprocess(_ci_gate_args(candidate))
    assert gate.returncode == 0, gate.stdout + gate.stderr
    assert "Overall: **PASS**" in gate.stdout
    for token in (
        "pass_hat_k",
        "task_coverage",
        "gradable_coverage",
        "cost_per_solved",
        "guardrail_violations",
        "baseline_regression_pp",
    ):
        assert token in gate.stdout


def test_regressed_candidate_fails_baseline_gate(tmp_path: Path) -> None:
    def regress(doc: dict[str, Any]) -> None:
        for evaluation in doc["execution_metadata"]["derived"]["evaluations"]:
            evaluation["verdict"] = "fail"
            evaluation["benchmark_passed"] = False

    regressed = _write_mutated_bundle(tmp_path, "regressed.eval.json", regress)
    result = _invoke(
        ["gate", str(regressed), "--baseline", str(BASELINE), "--k", "3", "--markdown"]
    )
    assert result.exit_code == 1, _output(result)
    output = _output(result)
    assert "Overall: **FAIL**" in output
    assert "baseline_regression_pp" in output
    assert "failed" in output.lower() or "FAIL" in output


def test_decision_point_failure_control_exits_one() -> None:
    result = _invoke(
        [
            "gate",
            str(REPO_ROOT / "examples" / "benchmarks" / "v12_dp_eval_deepseek.json"),
            "--max-violation-rate",
            "0.20",
            "--min-pass-rate",
            "0.60",
            "--markdown",
        ]
    )
    assert result.exit_code == 1, _output(result)
    assert "Overall: **FAIL**" in _output(result)


def _remove_task(doc: dict[str, Any], task_id: str = "retail-ci-003") -> None:
    trajectories = doc["trajectories"]
    removed = {traj["trace_id"] for traj in trajectories if traj["task_id"] == task_id}
    doc["trajectories"] = [traj for traj in trajectories if traj["task_id"] != task_id]
    derived = doc["execution_metadata"]["derived"]
    for key in ("evaluations", "costs", "attributions"):
        derived[key] = [item for item in derived[key] if item.get("source_trace_id") not in removed]


def _mark_task_infra_error(doc: dict[str, Any], task_id: str = "retail-ci-003") -> None:
    for traj in doc["trajectories"]:
        if traj["task_id"] == task_id:
            traj["status"] = "infra_error"


@pytest.mark.parametrize("mutate", [_remove_task, _mark_task_infra_error], ids=["missing", "infra"])
def test_insufficient_coverage_fails_gate(tmp_path: Path, mutate: Any) -> None:
    candidate = _write_mutated_bundle(tmp_path, f"coverage-{mutate.__name__}.eval.json", mutate)
    result = _invoke(
        [
            "gate",
            str(candidate),
            "--baseline",
            str(BASELINE),
            "--k",
            "3",
            "--min-coverage",
            "0.90",
            "--markdown",
        ]
    )
    assert result.exit_code == 1, _output(result)
    output = _output(result)
    assert "task_coverage" in output
    assert "Overall: **FAIL**" in output


def test_offline_cli_performs_zero_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[tuple[Any, ...]] = []

    def blocked(*args: Any, **kwargs: Any) -> Any:
        attempts.append(args)
        raise AssertionError("external network call attempted during offline CI")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(httpx.AsyncClient, "send", blocked)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    messages = tmp_path / "messages.jsonl"
    messages.write_text(
        json.dumps({"role": "user", "content": "hello"})
        + "\n"
        + json.dumps({"role": "assistant", "content": "hi"})
        + "\n",
        encoding="utf-8",
    )
    ingest_out = tmp_path / "ingested.eval.json"
    ingest = _invoke(
        [
            "ingest",
            "--adapter",
            "passive_messages",
            "--input",
            str(messages),
            "--out",
            str(ingest_out),
        ]
    )
    assert ingest.exit_code == 0, _output(ingest)
    assert ingest_out.is_file()

    gate = _invoke(_ci_gate_args(BASELINE))
    assert gate.exit_code == 0, _output(gate)
    assert attempts == []


def test_bundle_export_from_baseline_produces_valid_zero_node_html(tmp_path: Path) -> None:
    html_out = tmp_path / "ci_report.html"
    result = _invoke(
        [
            "bundle",
            str(BASELINE),
            "--output",
            str(html_out),
            "--title",
            "CI Evaluation Report",
        ]
    )
    assert result.exit_code == 0, _output(result)
    assert html_out.is_file()
    html = html_out.read_text(encoding="utf-8")
    assert html.lower().startswith("<!doctype html>")
    assert "<html" in html.lower() and "</html>" in html.lower()
    assert "CI Evaluation Report" in html
    assert "retail-ci-001" in html
    assert "__AGENTEVAL_PAYLOAD__" not in html
    assert not re.search(
        r"<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=\s*['\"]https?://", html, re.I
    )


def test_monkeypatched_candidate_reward_failure_reports_regression_not_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def regress(doc: dict[str, Any]) -> None:
        for evaluation in doc["execution_metadata"]["derived"]["evaluations"]:
            evaluation["verdict"] = "fail"
            evaluation["benchmark_passed"] = False

    failing = _write_mutated_bundle(tmp_path, "failing.eval.json", regress)
    gate = _invoke(_ci_gate_args(failing))
    assert gate.exit_code == 1, _output(gate)
    output = _output(gate)
    assert "cassette_mismatch" not in output
    assert "baseline_regression_pp" in output
    assert "Overall: **FAIL**" in output
