"""B-track Phase 3 CLI regressions: gate, bundle metrics, and server redaction."""

from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_eval_workbench.analysis.bundles import extract_bundle_data, summarize_bundle
from agent_eval_workbench.analysis.gate import execute_diff, execute_gate
from agent_eval_workbench.cli import app
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.server.app import create_app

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
