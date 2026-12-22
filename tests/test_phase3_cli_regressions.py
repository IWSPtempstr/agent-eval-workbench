"""Phase 3 Fix Batch 2 regression tests for CLI, server, replay, and plugin."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import agent_eval_workbench.cli_run as cli_run
from agent_eval_workbench import harness as h
from agent_eval_workbench.cli import app
from agent_eval_workbench.cli_bundles import extract_bundle_data, summarize_bundle
from agent_eval_workbench.cli_calibrate import execute_calibrate
from agent_eval_workbench.cli_gate import execute_diff, execute_gate
from agent_eval_workbench.cli_replay import execute_replay
from agent_eval_workbench.cli_run import execute_run
from agent_eval_workbench.datasets import Tau2Task
from agent_eval_workbench.schemas.trajectory import TrajectoryIR
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _trajectory_dict(
    task_id: str, trial_index: int, *, status: str = "completed"
) -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": f"{task_id}-t{trial_index}-" + "0" * 16,
        "task_id": task_id,
        "benchmark": "custom",
        "domain": "retail",
        "trial_index": trial_index,
        "seed": 1,
        "capabilities": {
            "has_environment_state": False,
            "has_step_checkpoints": False,
            "has_token_usage": False,
            "has_cost_ledger": False,
            "supports_replay": False,
            "supports_actor_attribution": True,
        },
        "agent_meta": {"adapter_type": "reference", "agent_id": "a", "model_name": "m"},
        "steps": [
            {
                "step_index": 0,
                "span_id": "span-00000001",
                "actor_type": "agent",
                "actor_id": "a",
                "role": "assistant",
                "content": "ok",
            }
        ],
        "status": status,
    }


def _bundle_doc(
    tasks: list[tuple[str, int]],
    pass_fn: Any,
    *,
    costs: bool = True,
    guardrail_halted_task: str | None = None,
) -> dict[str, Any]:
    trajectories: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    for task_id, trial_count in tasks:
        for trial_index in range(trial_count):
            passed = bool(pass_fn(task_id, trial_index))
            trace_id = f"{task_id}-t{trial_index}-" + "0" * 16
            status = (
                "guardrail_halted"
                if guardrail_halted_task is not None and task_id == guardrail_halted_task
                else "completed"
            )
            trajectories.append(_trajectory_dict(task_id, trial_index, status=status))
            evaluations.append(
                {
                    "source_trace_id": trace_id,
                    "evaluator_version": "eval-v1",
                    "verdict": "pass" if passed else "fail",
                    "benchmark_passed": passed,
                    "workbench_passed": passed,
                    "guardrail_violated": False,
                }
            )
            if costs:
                cost_rows.append(
                    {
                        "source_trace_id": trace_id,
                        "pricing_version": "pricing-1",
                        "execution_cost_usd": 0.01,
                    }
                )
    document: dict[str, Any] = {
        "trajectories": trajectories,
        "evaluations": evaluations,
        "costs": cost_rows,
    }
    return document


def _invoke(args: list[str]) -> Any:
    return runner.invoke(app, args)


def test_legacy_cassette_invalid_schema_exits_2_without_writing(tmp_path: Path) -> None:
    bad_cassette = _write_json(
        tmp_path / "bad.eval.json",
        {
            "trajectories": [_trajectory_dict("task-1", 0, status="made_up")],
            "execution_metadata": {
                "cli": {
                    "benchmark": "tau2-bench",
                    "adapter": "reference",
                    "model": "m",
                    "domains": ["retail"],
                    "seed": 1,
                    "trials": 1,
                    "max_steps": 5,
                }
            },
        },
    )
    out = tmp_path / "out.eval.json"
    result = _invoke(
        [
            "run",
            "--benchmark",
            "tau2",
            "--adapter",
            "reference",
            "--model",
            "m",
            "--domain",
            "retail",
            "--trials",
            "1",
            "--seed",
            "1",
            "--max-steps",
            "5",
            "--cassette",
            str(bad_cassette),
            "--offline",
            "--out",
            str(out),
        ]
    )
    assert result.exit_code == 2, result.output
    assert "error:" in result.output
    assert not out.exists()


def test_legacy_cassette_recomputes_reward_instead_of_echoing_stale_derived(
    tmp_path: Path,
) -> None:
    baseline = json.loads(
        (REPO_ROOT / "examples" / "ci_baseline.eval.json").read_text(encoding="utf-8")
    )
    stale = dict(baseline)
    stale.pop("bundle_id", None)
    stale["execution_metadata"] = dict(baseline["execution_metadata"])
    stale["execution_metadata"]["derived"] = {
        "evaluations": [
            {
                "source_trace_id": trace["trace_id"],
                "evaluator_version": "stale-evaluator",
                "verdict": "pass",
                "benchmark_passed": True,
            }
            for trace in baseline["trajectories"]
        ]
    }
    for trace in stale["trajectories"]:
        for step in trace["steps"]:
            step["tool_calls"] = []
            step["tool_outputs"] = []
    cassette = _write_json(tmp_path / "legacy.eval.json", stale)
    out = tmp_path / "fresh.eval.json"
    result = _invoke(
        [
            "run",
            "--benchmark",
            "tau2",
            "--adapter",
            "reference",
            "--model",
            "ci-reference",
            "--domain",
            "retail",
            "--trials",
            "3",
            "--seed",
            "42",
            "--max-steps",
            "30",
            "--dataset-path",
            str(REPO_ROOT / "examples" / "ci_regression_cassette" / "tasks.json"),
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    document = json.loads(out.read_text(encoding="utf-8"))
    evaluations = document["execution_metadata"]["derived"]["evaluations"]
    assert len(evaluations) == 9
    assert all(item["evaluator_version"] != "stale-evaluator" for item in evaluations)
    assert all(item["benchmark_passed"] is False for item in evaluations)


def test_fastapi_validation_error_redacts_secret_and_never_echoes_input(tmp_path: Path) -> None:
    secret = "sk-" + "A1b2C3d4" + "A1b2C3d4"
    runs = tmp_path / "runs"
    runs.mkdir()
    redactor = SecretRedactor(extra_literals=[secret])
    client = TestClient(create_app(runs, redactor=redactor))
    response = client.post("/api/annotations", json={"trace_id": "trace-1", "label": secret})
    assert response.status_code == 422
    assert secret not in response.text
    body = response.json()
    assert body["detail"]
    assert "input" not in json.dumps(body)


def test_true_fixed_cohort_intersection_counterexample(tmp_path: Path) -> None:
    baseline = _bundle_doc(
        [(f"task-{index}", 3) for index in range(10)],
        lambda task_id, trial: task_id != "task-9",
    )
    candidate = _bundle_doc(
        [(f"task-{index}", 3) for index in range(9)],
        lambda task_id, trial: not (task_id == "task-8" and trial == 0),
    )
    base_path = _write_json(tmp_path / "base.eval.json", baseline)
    cand_path = _write_json(tmp_path / "cand.eval.json", candidate)
    from contextlib import redirect_stdout
    from io import StringIO

    buffer = StringIO()
    with redirect_stdout(buffer):
        code = execute_diff(
            base_path, cand_path, k=3, output_format="json", fail_on_regression=True
        )
    assert code == 1
    payload = json.loads(buffer.getvalue())
    assert payload["metrics"]["pass_pow_k"]["base"] == pytest.approx(1.0)
    assert payload["metrics"]["pass_pow_k"]["candidate"] == pytest.approx(8 / 9)
    assert payload["regression_pp"] == pytest.approx(11.111111111, rel=1e-4)
    assert payload["coverage"]["task_coverage_k"] == pytest.approx(0.90)
    gate_code = execute_gate(cand_path, baseline=base_path, k=3, min_coverage=0.90, markdown=True)
    assert gate_code == 1


def test_stale_metrics_overridden_guardrail_halted_and_dual_labels(tmp_path: Path) -> None:
    document = _bundle_doc(
        [("task-1", 1)],
        lambda task_id, trial: False,
        guardrail_halted_task="task-1",
    )
    document["metrics"] = [
        {"k": 1, "pass_pow_k": 1.0, "pass_at_k": 1.0, "task_coverage_k": 1.0, "gradable_rate": 1.0}
    ]
    document["evaluations"][0].update(
        {
            "verdict": "pass",
            "score_label_source": "workbench_passed",
            "benchmark_passed": False,
            "workbench_passed": True,
            "guardrail_violated": False,
        }
    )
    path = _write_json(tmp_path / "stale.eval.json", document)
    data = extract_bundle_data(path)
    records = data.records
    assert records[0].benchmark_passed is False
    assert records[0].workbench_passed is True
    summary = summarize_bundle(data, k=1)
    assert summary.pass_pow_k == pytest.approx(0.0)
    assert summary.pass_at_1 == pytest.approx(0.0)
    assert summary.guardrail_violations == 1
    assert summary.task_coverage_k == pytest.approx(1.0)


def test_missing_cost_fails_gate_uncomputable(tmp_path: Path) -> None:
    candidate = _write_json(
        tmp_path / "no_cost.eval.json",
        _bundle_doc([("task-1", 1)], lambda task_id, trial: True, costs=False),
    )
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO

    buffer = StringIO()
    with redirect_stdout(buffer), redirect_stderr(buffer):
        code = execute_gate(candidate, k=1, markdown=True, max_cost_per_solved=0.05)
    assert code == 1
    assert "UNCOMPUTABLE" in buffer.getvalue()


def test_duplicate_trial_index_rejected_not_renumbered(tmp_path: Path) -> None:
    document = _bundle_doc([("task-1", 2)], lambda task_id, trial: True)
    duplicate = document["trajectories"][1]
    duplicate["trial_index"] = 0
    duplicate["trace_id"] = "duplicate-trace-" + "0" * 18
    path = _write_json(tmp_path / "dup.eval.json", document)
    result = _invoke(["gate", str(path), "--k", "1"])
    assert result.exit_code == 2
    assert "duplicate" in result.output


def test_tau2_suite_type_base_and_stress_preserved_in_export(tmp_path: Path) -> None:
    cassette = _write_json(tmp_path / "wildcard.json", {"responses": [{"content": "done"}]})
    out = tmp_path / "telecom.eval.json"
    execute_run(
        benchmark="tau2",
        adapter="reference",
        model="m",
        dataset_path=REPO_ROOT / "tests" / "fixtures" / "tau2_telecom_sample.json",
        trials=1,
        seed=1,
        cassette=cassette,
        offline=True,
        out=out,
    )
    from agent_eval_workbench.bundle import ReportPayloadBuilder

    document = json.loads(out.read_text(encoding="utf-8"))
    payload = ReportPayloadBuilder().add_runs(document).build()
    assert payload["suite_split"] == {"base": 1, "stress": 1}


def test_callable_adapter_target_and_missing_target_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = tmp_path / "cli_adapter_target.py"
    module.write_text(
        "def agent(request):\n"
        "    if request.step_index == 0:\n"
        "        return {'content': 'done'}\n"
        "    return {'content': 'done'}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        out = tmp_path / "callable.eval.json"
        execute_run(
            benchmark="tau2",
            adapter="callable",
            adapter_target="cli_adapter_target:agent",
            model="m",
            dataset_path=REPO_ROOT / "tests" / "fixtures" / "tau2_retail_sample.json",
            domain="retail",
            trials=1,
            seed=1,
            out=out,
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert all(
            traj["agent_meta"]["adapter_type"] == "callable" for traj in data["trajectories"]
        )
    finally:
        sys.modules.pop("cli_adapter_target", None)
    missing = _invoke(["run", "--adapter", "callable", "--trials", "1"])
    assert missing.exit_code == 2
    assert "--adapter-target" in missing.output


def test_run_uses_semaphore_bounded_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [
        {
            "task_id": f"task-{index}",
            "domain": "retail",
            "user_instructions": "hi",
            "initial_state": {},
        }
        for index in range(4)
    ]
    dataset = _write_json(tmp_path / "tasks.json", tasks)
    active = {"current": 0, "max": 0, "calls": 0}
    lock = threading.Lock()

    def stub(**kwargs: Any) -> TrajectoryIR:
        with lock:
            active["calls"] += 1
            active["current"] += 1
            active["max"] = max(active["max"], active["current"])
        time.sleep(0.05)
        with lock:
            active["current"] -= 1
        task = kwargs["task"]
        trial = int(kwargs["trial_index"])
        seed = int(kwargs["seed"])
        return _trajectory_ir(str(task["task_id"]), trial, seed)

    monkeypatch.setattr(cli_run, "_run_reference_trial", stub)
    cassette = _write_json(tmp_path / "wildcard.json", {"responses": [{"content": "done"}]})
    out = tmp_path / "concurrent.eval.json"
    execute_run(
        benchmark="tau2",
        adapter="reference",
        model="m",
        dataset_path=dataset,
        trials=2,
        concurrency=2,
        seed=1,
        cassette=cassette,
        offline=True,
        out=out,
    )
    assert active["calls"] == 8
    assert active["max"] <= 2
    assert active["max"] >= 2


def _trajectory_ir(task_id: str, trial_index: int, seed: int) -> TrajectoryIR:
    trace_id = f"{task_id}-t{trial_index}-seed{seed}-" + "0" * 8
    return TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": trace_id[:32],
            "task_id": task_id,
            "benchmark": "tau2-bench",
            "domain": "retail",
            "trial_index": trial_index,
            "seed": seed,
            "capabilities": {
                "has_environment_state": False,
                "has_step_checkpoints": False,
                "has_token_usage": False,
                "has_cost_ledger": False,
                "supports_replay": False,
                "supports_actor_attribution": True,
            },
            "agent_meta": {"adapter_type": "reference", "agent_id": "a", "model_name": "m"},
            "steps": [
                {
                    "step_index": 0,
                    "span_id": "span-00000001",
                    "actor_type": "agent",
                    "actor_id": "a",
                    "role": "assistant",
                    "content": "done",
                }
            ],
            "status": "completed",
        }
    )


def _replay_bundle(path: Path) -> Path:
    task = Tau2Task.model_validate(
        {
            "task_id": "task-replay",
            "domain": "retail",
            "suite_type": "base",
            "reward_basis": ["COMMUNICATE"],
            "user_instructions": "Explain the return policy.",
            "initial_state": {},
            "communicate_criteria": ["confirmed"],
            "forbidden_claims": [],
        }
    )
    spec = h.HarnessSpec(
        name="h",
        version="1.0.0",
        context=h.ContextPolicySpec(
            strategy="raw_append",
            max_messages=20,
            max_chars=4096,
            offload_threshold_chars=2048,
        ),
    )

    async def build() -> dict[str, Any]:
        runtime = h.HarnessRuntime(
            spec,
            system_prompt="sys",
            tool_schema={},
            trace_id="trace-replay-00000001",
            task_id="task-replay",
            initial_db_state={},
        )
        result = await runtime.run([{"content": "wrong answer"}])
        bundle = result.bundle.model_dump(mode="json")
        bundle["execution_metadata"]["tasks"] = {"task-replay": task.model_dump(mode="json")}
        return bundle

    return _write_json(path, asyncio.run(build()))


def test_counterfactual_replay_no_fabrication_and_response_map_grading(tmp_path: Path) -> None:
    source = _replay_bundle(tmp_path / "source.eval.json")
    fallback_out = tmp_path / "fallback.json"
    execute_replay(
        source,
        from_step=0,
        mode="counterfactual_replay",
        inject_hint="please confirm",
        trials=1,
        out=fallback_out,
    )
    fallback = json.loads(fallback_out.read_text(encoding="utf-8"))
    assert fallback["treatment_runs"][0]["terminal_status"] == "error"
    assert fallback["treatment_runs"][0]["passed"] is None
    assert "replay complete" not in fallback_out.read_text(encoding="utf-8")

    response_map = _write_json(
        tmp_path / "map.json",
        {
            "rules": [
                {
                    "when": {"hint_contains": "confirm"},
                    "response": {"content": "CONFIRMED answer"},
                },
                {
                    "when": {"arm": "control"},
                    "response": {"content": "wrong answer"},
                },
            ]
        },
    )
    mapped_out = tmp_path / "mapped.json"
    execute_replay(
        source,
        from_step=0,
        mode="counterfactual_replay",
        inject_hint="please confirm",
        trials=1,
        out=mapped_out,
        response_map=str(response_map),
    )
    mapped = json.loads(mapped_out.read_text(encoding="utf-8"))
    assert mapped["outcome"] == "improved"
    assert mapped["control_runs"][0]["passed"] is False
    assert mapped["treatment_runs"][0]["passed"] is True


def test_calibration_joins_eval_bundle_by_trace_and_reports_unmatched(tmp_path: Path) -> None:
    annotations = tmp_path / "annotations.jsonl"
    lines = [
        {
            "trace_id": f"trace-{index}",
            "label": "pass" if index < 2 else "fail",
            "judge_version": "judge-v2",
        }
        for index in range(4)
    ]
    lines.append({"trace_id": "trace-missing", "label": "pass"})
    annotations.write_text("\n".join(json.dumps(item) for item in lines) + "\n", encoding="utf-8")
    eval_bundle = _write_json(
        tmp_path / "eval.json",
        {
            "trajectories": [],
            "evaluations": [
                {
                    "source_trace_id": f"trace-{index}",
                    "evaluator_version": "eval-v1",
                    "verdict": "pass" if index < 3 else "fail",
                }
                for index in range(4)
            ],
        },
    )
    report_path = execute_calibrate(
        annotations, eval_bundle=eval_bundle, bootstrap_samples=50, out=tmp_path / "cal.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["raw_judge_confusion_matrix"]["tp"] == 2
    assert report["raw_judge_confusion_matrix"]["fp"] == 1
    assert report["raw_judge_confusion_matrix"]["tn"] == 1
    assert report["unmatched_trace_ids"] == ["trace-missing"]
    assert report["judge_version"] == "judge-v2"


def test_pytest_plugin_blocks_non_loopback_network_in_offline_agent_eval(tmp_path: Path) -> None:
    test_file = tmp_path / "test_net.py"
    test_file.write_text(
        "import pytest\n"
        "import socket\n"
        "@pytest.mark.agent_eval\n"
        "def test_live_attempt():\n"
        "    socket.create_connection(('example.com', 80), timeout=1)\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    blocked = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(test_file), "--agent-eval"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
        check=False,
    )
    assert blocked.returncode != 0
    assert "offline agent_eval network guard blocked" in blocked.stdout + blocked.stderr

    skipped = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(test_file)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
        check=False,
    )
    assert skipped.returncode == 0
    assert "1 skipped" in skipped.stdout
