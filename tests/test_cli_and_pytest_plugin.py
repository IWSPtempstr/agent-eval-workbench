"""T-017 tests: Rich CLI subcommands, FastAPI viewer, and pytest plugin gates."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_eval_workbench import harness as h
from agent_eval_workbench.cli import app
from agent_eval_workbench.otel import trajectory_to_otel_jsonl
from agent_eval_workbench.schemas import TrajectoryIR
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor
from agent_eval_workbench.server.app import create_app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_sk() -> str:
    return "sk-" + "TESTONLY1234567890abcdef"


def _invoke(args: list[str]):
    return runner.invoke(app, args)


def _trajectory(
    trace_id: str,
    task_id: str,
    *,
    trial_index: int = 0,
    model: str = "model-a",
    cache_rate: float = 0.8,
    content: str = "ok",
) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "task_id": task_id,
        "benchmark": "custom",
        "domain": "retail",
        "trial_index": trial_index,
        "seed": 7,
        "status": "completed",
        "agent_meta": {"adapter_type": "reference", "agent_id": "agent-1", "model_name": model},
        "harness_telemetry": {"prefix_cache_hit_rate": cache_rate},
        "steps": [
            {
                "step_index": 0,
                "span_id": "span-00000001",
                "actor_type": "agent",
                "actor_id": "agent-1",
                "role": "assistant",
                "content": content,
                "tool_calls": [],
                "tool_outputs": [],
            }
        ],
    }


def _bundle_doc(
    *,
    tasks: tuple[str, ...] = ("task-1", "task-2", "task-3", "task-4"),
    trials: int = 3,
    pass_fn: Any = None,
    raw_cps: float = 0.01,
    calibrated_est_cps: float = 0.012,
    cache_rate: float = 0.8,
    guardrail_violated: bool = False,
    failing_first_step: int = 1,
    model: str = "model-a",
) -> dict[str, Any]:
    pass_fn = pass_fn or (lambda task, trial: True)
    trajectories: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    attributions: list[dict[str, Any]] = []
    for task in tasks:
        for trial in range(trials):
            trace_id = f"{task}-tr{trial}-{('0' * 20)}"
            passed = bool(pass_fn(task, trial))
            trajectories.append(
                _trajectory(trace_id, task, trial_index=trial, model=model, cache_rate=cache_rate)
            )
            evaluations.append(
                {
                    "source_trace_id": trace_id,
                    "evaluator_version": "eval-v1",
                    "verdict": "pass" if passed else "fail",
                    "progress_score": 1.0 if passed else 0.25,
                    "guardrail_violated": guardrail_violated,
                }
            )
            costs.append(
                {
                    "source_trace_id": trace_id,
                    "raw_cps": raw_cps,
                    "calibrated_est_cps": calibrated_est_cps,
                }
            )
            attributions.append(
                {
                    "source_trace_id": trace_id,
                    "first_faulty_step": None if passed else failing_first_step,
                    "root_cause_candidates": [
                        {
                            "category": "invalid_tool_invocation",
                            "step_index": None if passed else failing_first_step,
                        }
                    ],
                }
            )
    return {
        "trajectories": trajectories,
        "evaluations": evaluations,
        "costs": costs,
        "attributions": attributions,
    }


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _messages_jsonl(path: Path, content: str = "hello") -> Path:
    lines = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": content},
    ]
    path.write_text("\n".join(json.dumps(item) for item in lines), encoding="utf-8")
    return path


def _otel_input(path: Path) -> Path:
    secret = _fake_sk()
    trajectory = TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": "0123456789abcdef0123456789abcdef",
            "task_id": "task-otel-1",
            "benchmark": "custom",
            "domain": "retail",
            "trial_index": 0,
            "seed": 3,
            "status": "completed",
            "capabilities": {
                "has_environment_state": False,
                "has_step_checkpoints": False,
                "has_token_usage": False,
                "has_cost_ledger": False,
                "supports_replay": False,
                "supports_actor_attribution": True,
            },
            "agent_meta": {
                "adapter_type": "passive_otel",
                "agent_id": "otel-agent",
                "model_name": "m",
            },
            "steps": [
                {
                    "step_index": 0,
                    "span_id": "span-otel-0000001",
                    "actor_type": "agent",
                    "actor_id": "otel-agent",
                    "role": "assistant",
                    "content": f"otel secret {secret}",
                    "tool_calls": [],
                    "tool_outputs": [],
                }
            ],
        }
    )
    text = trajectory_to_otel_jsonl(trajectory).replace(REDACTED_TOKEN, secret)
    path.write_text(text, encoding="utf-8")
    return path


def test_version_option_works() -> None:
    result = _invoke(["--version"])
    assert result.exit_code == 0
    assert "agenteval 0.1.0" in result.output


def test_run_passive_otel_and_messages_emit_redacted_bundles(tmp_path: Path) -> None:
    secret = _fake_sk()
    for adapter, input_file in (
        ("passive_otel", _otel_input(tmp_path / "spans.jsonl")),
        ("passive_messages", _messages_jsonl(tmp_path / "messages.jsonl", f"secret {secret}")),
    ):
        output = tmp_path / f"{adapter}.eval.json"
        result = _invoke(
            [
                "run",
                "--benchmark",
                "custom",
                "--adapter",
                adapter,
                "--input",
                str(input_file),
                "--domain",
                "retail",
                "--out",
                str(output),
            ]
        )
        assert result.exit_code == 0, result.output
        text = output.read_text(encoding="utf-8")
        assert secret not in text
        assert REDACTED_TOKEN in text
        data = json.loads(text)
        assert data["trajectories"]
        assert data["trajectories"][0]["steps"][0]["content"]


def test_run_offline_cassette_match_and_mismatch(tmp_path: Path) -> None:
    input_file = _messages_jsonl(tmp_path / "messages.jsonl", "first recorded answer")
    cassette = tmp_path / "cassette"
    first_out = tmp_path / "recorded.eval.json"
    record = _invoke(
        [
            "run",
            "--benchmark",
            "custom",
            "--adapter",
            "passive_messages",
            "--input",
            str(input_file),
            "--domain",
            "retail",
            "--cassette",
            str(cassette),
            "--out",
            str(first_out),
        ]
    )
    assert record.exit_code == 0, record.output
    assert any(cassette.glob("*.eval.json"))

    replay_out = tmp_path / "replayed.eval.json"
    replay = _invoke(
        [
            "run",
            "--benchmark",
            "custom",
            "--adapter",
            "passive_messages",
            "--input",
            str(input_file),
            "--domain",
            "retail",
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(replay_out),
        ]
    )
    assert replay.exit_code == 0, replay.output
    assert replay_out.is_file()

    _messages_jsonl(tmp_path / "messages.jsonl", "changed input answer")
    mismatch = _invoke(
        [
            "run",
            "--benchmark",
            "custom",
            "--adapter",
            "passive_messages",
            "--input",
            str(input_file),
            "--domain",
            "retail",
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(tmp_path / "mismatch.eval.json"),
        ]
    )
    assert mismatch.exit_code == 1
    assert "cassette_mismatch" in mismatch.output


def test_run_reference_http_cassette_offline_match_and_mismatch(tmp_path: Path) -> None:
    cassette = _write_json(
        tmp_path / "cassette.json",
        {
            "exchanges": [
                {
                    "request": {
                        "model": "mock-model",
                        "messages": [{"role": "user", "content": "hello"}],
                    },
                    "response": {"content": "recorded reply"},
                }
            ]
        },
    )
    input_file = _messages_jsonl(tmp_path / "prompt.jsonl", "unused")
    matched = _invoke(
        [
            "run",
            "--benchmark",
            "custom",
            "--adapter",
            "reference",
            "--model",
            "mock-model",
            "--input",
            str(input_file),
            "--trials",
            "1",
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(tmp_path / "ref.eval.json"),
        ]
    )
    assert matched.exit_code == 0, matched.output
    assert (
        json.loads((tmp_path / "ref.eval.json").read_text())["trajectories"][0]["steps"][0][
            "content"
        ]
        == "recorded reply"
    )

    (tmp_path / "prompt.jsonl").write_text(
        json.dumps({"role": "user", "content": "different prompt"}), encoding="utf-8"
    )
    mismatch = _invoke(
        [
            "run",
            "--benchmark",
            "custom",
            "--adapter",
            "reference",
            "--model",
            "mock-model",
            "--input",
            str(tmp_path / "prompt.jsonl"),
            "--trials",
            "1",
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(tmp_path / "ref2.eval.json"),
        ]
    )
    assert mismatch.exit_code == 1
    assert "cassette_mismatch" in mismatch.output


def test_run_missing_gateway_credentials_exits_3_without_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "env-secret-" + "Z9Y8X7W6V5U4T3S2R1"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AGENTEVAL_TEST_API_KEY", secret)
    result = _invoke(
        [
            "run",
            "--benchmark",
            "custom",
            "--adapter",
            "reference",
            "--model",
            "mock-model",
            "--trials",
            "1",
            "--out",
            str(tmp_path / "missing.eval.json"),
        ]
    )
    assert result.exit_code == 3
    assert secret not in result.output
    assert not (tmp_path / "missing.eval.json").exists()


def test_diff_table_json_markdown_and_fail_on_regression(tmp_path: Path) -> None:
    base = _write_json(tmp_path / "base.eval.json", _bundle_doc())
    candidate = _write_json(tmp_path / "cand.eval.json", _bundle_doc())
    for fmt in ("table", "json", "markdown"):
        result = _invoke(["diff", str(base), str(candidate), "--k", "3", "--format", fmt])
        assert result.exit_code == 0, result.output
        if fmt == "json":
            payload = json.loads(result.output)
            assert payload["metrics"]["pass_at_1"]["base"] == pytest.approx(1.0)
            assert "newly_failing_first_faulty_steps" in payload
        else:
            assert "pass@1" in result.output
            assert "pass^3" in result.output
            assert "progress_score" in result.output
            assert "prefix_cache_hit_rate" in result.output
            if fmt == "markdown":
                assert "| Metric | Base | Candidate | Delta |" in result.output

    regressed = _write_json(
        tmp_path / "regressed.eval.json", _bundle_doc(pass_fn=lambda task, trial: False)
    )
    regression = _invoke(
        [
            "diff",
            str(base),
            str(regressed),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )
    assert regression.exit_code == 1
    payload = json.loads(regression.output)
    assert payload["status"] == "fail"
    assert payload["newly_failing_first_faulty_steps"]
    assert payload["newly_failing_first_faulty_steps"][0]["candidate_first_faulty_step"] == 1

    low = _write_json(tmp_path / "low.eval.json", _bundle_doc(tasks=("task-1", "task-2", "task-3")))
    low_coverage = _invoke(
        [
            "diff",
            str(base),
            str(low),
            "--format",
            "table",
            "--min-coverage",
            "0.90",
            "--fail-on-regression",
        ]
    )
    assert low_coverage.exit_code == 1


def test_gate_passes_good_candidate_and_prints_markdown(tmp_path: Path) -> None:
    good = _write_json(tmp_path / "good.eval.json", _bundle_doc())
    result = _invoke(["gate", str(good), "--k", "3", "--markdown"])
    assert result.exit_code == 0, result.output
    assert "| Check | Value | Threshold | Status | Detail |" in result.output
    assert "pass_hat_k" in result.output
    assert "PASS" in result.output


def test_gate_fails_threshold_regression_coverage_and_cassette(tmp_path: Path) -> None:
    good_doc = _bundle_doc()
    good = _write_json(tmp_path / "good.eval.json", good_doc)
    baseline = _write_json(tmp_path / "base.eval.json", _bundle_doc())

    regressed = _write_json(
        tmp_path / "reg.eval.json",
        _bundle_doc(pass_fn=lambda task, trial: trial == 0, raw_cps=0.01),
    )
    assert _invoke(["gate", str(regressed), "--baseline", str(baseline)]).exit_code == 1

    for name, doc, extra in (
        ("guard", _bundle_doc(guardrail_violated=True), []),
        ("cost", _bundle_doc(raw_cps=0.25), []),
        (
            "passk",
            _bundle_doc(pass_fn=lambda task, trial: False),
            ["--min-pass-hat-k", "0.50"],
        ),
    ):
        path = _write_json(tmp_path / f"{name}.eval.json", doc)
        result = _invoke(["gate", str(path), "--k", "3", *extra])
        assert result.exit_code == 1, name

    low = _write_json(tmp_path / "low.eval.json", _bundle_doc(tasks=("task-1", "task-2", "task-3")))
    low_gate = _invoke(["gate", str(low), "--baseline", str(baseline), "--markdown"])
    assert low_gate.exit_code == 1
    assert "task_coverage" in low_gate.output

    cassette = _write_json(
        tmp_path / "cassette.eval.json",
        _bundle_doc(tasks=("task-1", "task-2", "task-3", "task-4"), trials=1),
    )
    cassette_gate = _invoke(
        ["gate", str(good), "--cassette", str(cassette), "--offline", "--markdown"]
    )
    assert cassette_gate.exit_code == 1
    assert "cassette_mismatch" in cassette_gate.output

    matching_cassette = _write_json(tmp_path / "match.eval.json", good_doc)
    matching = _invoke(
        ["gate", str(good), "--cassette", str(matching_cassette), "--offline", "--markdown"]
    )
    assert matching.exit_code == 0, matching.output


def _replay_bundle_file(tmp_path: Path) -> Path:
    spec = h.HarnessSpec(
        name="cli-replay-harness",
        version="1.0.0",
        context=h.ContextPolicySpec(
            strategy="raw_append",
            max_messages=20,
            max_chars=4096,
            offload_threshold_chars=2048,
        ),
    )

    async def run_once() -> dict[str, Any]:
        runtime = h.HarnessRuntime(
            spec,
            system_prompt="sys",
            tool_schema={},
            trace_id="replay-trace-000001",
            task_id="task-replay",
        )
        result = await runtime.run([{"content": "first"}])
        return result.bundle.model_dump(mode="json")

    return _write_json(tmp_path / "source.eval.json", asyncio.run(run_once()))


def test_replay_single_trace_defaults_and_invalid_step(tmp_path: Path) -> None:
    bundle_path = _replay_bundle_file(tmp_path)
    default = _invoke(["replay", str(bundle_path), "--from-step", "0"])
    assert default.exit_code == 0, default.output
    default_out = tmp_path / "source.eval.replay.json"
    assert default_out.is_file()
    payload = json.loads(default_out.read_text(encoding="utf-8"))
    assert payload["replay_mode"] == "exact_replay"
    assert payload["passed"] is True

    explicit_out = tmp_path / "explicit.replay.json"
    explicit = _invoke(
        [
            "replay",
            str(bundle_path),
            "--trace-id",
            "replay-trace-000001",
            "--from-step",
            "0",
            "--out",
            str(explicit_out),
        ]
    )
    assert explicit.exit_code == 0, explicit.output
    assert explicit_out.is_file()

    invalid = _invoke(["replay", str(bundle_path), "--from-step", "99"])
    assert invalid.exit_code == 2

    counterfactual = _invoke(
        [
            "replay",
            str(bundle_path),
            "--from-step",
            "0",
            "--mode",
            "counterfactual_replay",
            "--inject-hint",
            "verify before answering",
            "--patch-memory",
            '{"slot": 1}',
            "--override-context-policy",
            "sliding_window",
            "--trials",
            "1",
            "--out",
            str(tmp_path / "cf.json"),
        ]
    )
    assert counterfactual.exit_code == 0, counterfactual.output


def test_calibrate_writes_redacted_json_report(tmp_path: Path) -> None:
    secret = _fake_sk()
    samples = []
    for index in range(30):
        human = "pass" if index < 15 else "fail"
        raw = "pass" if index < 13 or 20 <= index < 24 else "fail"
        hybrid = "pass" if index < 15 or index in (20,) else "fail"
        samples.append(
            {
                "sample_id": f"sample-{index}",
                "expected_verdict": human,
                "raw_judge_verdict": raw,
                "hybrid_judge_verdict": hybrid,
                "note": f"rationale {secret}" if index == 0 else "ok",
            }
        )
    dataset = _write_json(
        tmp_path / "calibration.json",
        {"calibration_dataset_id": "cal-v1", "judge_version": "judge-v1", "samples": samples},
    )
    eval_bundle = _write_json(
        tmp_path / "eval_bundle.json",
        {
            "trajectories": [],
            "evaluations": [
                {
                    "source_trace_id": f"trace-{index}",
                    "evaluator_version": "eval-v1",
                    "verdict": "pass" if index < 15 else "fail",
                }
                for index in range(30)
            ],
        },
    )
    out = tmp_path / "calibration_report.json"
    result = _invoke(
        [
            "calibrate",
            "--dataset",
            str(dataset),
            "--eval-bundle",
            str(eval_bundle),
            "--bootstrap-samples",
            "200",
            "--out",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    text = out.read_text(encoding="utf-8")
    assert secret not in text
    assert REDACTED_TOKEN in text
    report = json.loads(text)
    for key in (
        "confusion_matrix",
        "raw_judge_confusion_matrix",
        "hybrid_judge_confusion_matrix",
        "precision",
        "tpr",
        "fpr",
        "youden_j",
        "valid_bootstrap_ratio",
        "theta_rg",
        "ci_lower",
        "ci_upper",
        "raw_vs_hybrid",
    ):
        assert key in report
    assert report["theta_rg"] is not None


def test_bundle_exports_self_contained_html_and_directory(tmp_path: Path) -> None:
    secret = _fake_sk()
    doc = _bundle_doc()
    doc["trajectories"][0]["steps"][0]["content"] = f"secret {secret}"
    run_file = _write_json(tmp_path / "run.eval.json", doc)
    html_out = tmp_path / "report.html"
    result = _invoke(
        ["bundle", str(run_file), "--output", str(html_out), "--title", "T-017 Report"]
    )
    assert result.exit_code == 0, result.output
    html = html_out.read_text(encoding="utf-8")
    assert html.lower().startswith("<!doctype html>")
    assert secret not in html
    assert not re.search(
        r"<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=\s*['\"]https?://", html, re.I
    )

    dir_out = tmp_path / "report_dir"
    dir_result = _invoke(["bundle", str(run_file), "-o", str(dir_out), "--title", "Dir Report"])
    assert dir_result.exit_code == 0, dir_result.output
    assert (dir_out / "index.html").is_file()
    assert (dir_out / "payload.json").is_file()
    assert secret not in (dir_out / "payload.json").read_text(encoding="utf-8")


def test_view_rejects_non_loopback_host(tmp_path: Path) -> None:
    result = _invoke(["view", str(tmp_path), "--host", "0.0.0.0", "--no-browser"])
    assert result.exit_code == 2
    assert "loopback" in result.output


def test_fastapi_viewer_endpoints_traversal_and_annotations(tmp_path: Path) -> None:
    secret = _fake_sk()
    literal_secret = "synthetic-annotation-secret-abc123"
    runs = tmp_path / "runs"
    runs.mkdir()
    doc = _bundle_doc()
    doc["trajectories"][0]["steps"][0]["content"] = f"leaked {secret}"
    _write_json(runs / "bundle.eval.json", doc)
    redactor = SecretRedactor(extra_literals=[literal_secret])
    app_obj = create_app(runs, redactor=redactor)
    client = TestClient(app_obj)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "host_policy": "loopback_only"}

    index = client.get("/")
    assert index.status_code == 200
    assert index.text.lower().startswith("<!doctype html>")
    assert secret not in index.text

    listing = client.get("/api/bundles")
    assert listing.status_code == 200
    assert "bundle.eval.json" in listing.json()["bundles"]

    served = client.get("/api/bundles/bundle.eval.json")
    assert served.status_code == 200
    assert secret not in served.text
    assert REDACTED_TOKEN in served.text

    traversal = client.get("/api/bundles/..%2F..%2Fetc%2Fpasswd")
    assert traversal.status_code in {400, 403, 404}
    assert "root:" not in traversal.text

    annotation_path = runs / "annotations.jsonl"
    posted = client.post(
        "/api/annotations",
        json={
            "trace_id": "trace-1",
            "label": "pass",
            "note": f"contains {secret} and {literal_secret}",
            "reviewer": "reviewer-1",
            "step_index": 0,
        },
    )
    assert posted.status_code == 200
    assert secret not in posted.text
    assert literal_secret not in posted.text
    assert REDACTED_TOKEN in posted.text

    lines = annotation_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert secret not in lines[0]
    assert literal_secret not in lines[0]
    stored = json.loads(lines[0])
    assert stored["trace_id"] == "trace-1" and stored["label"] == "pass"

    listed = client.get("/api/annotations")
    assert listed.status_code == 200
    payload = listed.json()
    assert payload["count"] == 1
    assert payload["annotations"][0]["note"].count(REDACTED_TOKEN) == 2
    assert secret not in listed.text

    invalid = client.post("/api/annotations", json={"trace_id": "trace-2", "label": "bogus"})
    assert invalid.status_code == 422


def test_pytest_plugin_marker_gating(tmp_path: Path) -> None:
    test_file = tmp_path / "test_markers.py"
    test_file.write_text(
        """
import pytest

@pytest.mark.agent_eval
def test_offline_marker(agent_eval_bundle_path, agent_eval_live_enabled):
    assert agent_eval_live_enabled is False
    assert agent_eval_bundle_path is None or agent_eval_bundle_path.exists()

@pytest.mark.agent_eval_live
def test_live_marker(agent_eval_live_enabled):
    assert agent_eval_live_enabled is True
""".strip()
        + "\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    bundle_path = _write_json(tmp_path / "bundle.eval.json", {"trajectories": []})

    def run_pytest(extra: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(test_file), *extra],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=env,
            timeout=60,
            check=False,
        )

    default_run = run_pytest([])
    assert default_run.returncode == 0, default_run.stdout
    assert "2 skipped" in default_run.stdout

    offline_run = run_pytest(["--agent-eval", "--agent-eval-bundle", str(bundle_path)])
    assert offline_run.returncode == 0, offline_run.stdout
    assert "1 passed, 1 skipped" in offline_run.stdout
    assert "live agent_eval" in offline_run.stdout or "1 skipped" in offline_run.stdout

    live_run = run_pytest(["--agent-eval-live"])
    assert live_run.returncode == 0, live_run.stdout
    assert "1 passed, 1 skipped" in live_run.stdout
