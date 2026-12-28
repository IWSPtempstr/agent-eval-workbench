"""B-track final fix-batch regressions: recomputed cost, dual labels, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_eval_workbench.analysis.bundles import extract_bundle_data, summarize_bundle
from agent_eval_workbench.bundle import ReportPayloadBuilder
from agent_eval_workbench.cli import app

runner = CliRunner()

_CAPABILITIES = {
    "has_environment_state": False,
    "has_step_checkpoints": False,
    "has_token_usage": False,
    "has_cost_ledger": False,
    "supports_replay": False,
    "supports_actor_attribution": True,
}


def _invoke(args: list[str]) -> Any:
    return runner.invoke(app, args)


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _trajectory_doc(
    trace_id: str,
    task_id: str,
    trial_index: int = 0,
    *,
    model: str = "model-a",
) -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": trace_id,
        "task_id": task_id,
        "benchmark": "custom",
        "domain": "retail",
        "trial_index": trial_index,
        "seed": 1,
        "capabilities": dict(_CAPABILITIES),
        "agent_meta": {"adapter_type": "reference", "agent_id": "a", "model_name": model},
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
        "status": "completed",
    }


def _cost_bundle(*, include_costs: bool) -> dict[str, Any]:
    trajectories: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    for task_index in range(3):
        task_id = f"task-{task_index}"
        for trial_index in range(3):
            trace_id = f"{task_id}-t{trial_index}-" + "0" * 16
            trajectories.append(_trajectory_doc(trace_id, task_id, trial_index))
            evaluations.append(
                {
                    "source_trace_id": trace_id,
                    "evaluator_version": "eval-v1",
                    "verdict": "pass",
                    "benchmark_passed": True,
                    "workbench_passed": True,
                }
            )
            if include_costs:
                costs.append(
                    {
                        "source_trace_id": trace_id,
                        "pricing_version": "pricing-1",
                        "execution_cost_usd": 0.30,
                    }
                )
    document: dict[str, Any] = {
        "trajectories": trajectories,
        "evaluations": evaluations,
        "metrics": [{"k": 3, "raw_cps": 0.001, "cost_per_solved": 0.001}],
    }
    if include_costs:
        document["costs"] = costs
    return document


def test_p1_r2_recomputed_cost_overrides_stale_summary(tmp_path: Path) -> None:
    costly_path = _write_json(tmp_path / "costly.eval.json", _cost_bundle(include_costs=True))
    costly_data = extract_bundle_data(costly_path)
    costly_summary = summarize_bundle(costly_data, k=3)
    assert costly_summary.cost_per_solved == pytest.approx(0.30)
    assert costly_summary.raw_cps == pytest.approx(0.30)
    gate = _invoke(["gate", str(costly_path), "--k", "3", "--markdown"])
    assert gate.exit_code == 1, gate.output
    assert "0.3000" in gate.output

    missing_path = _write_json(tmp_path / "missing.eval.json", _cost_bundle(include_costs=False))
    missing_data = extract_bundle_data(missing_path)
    missing_summary = summarize_bundle(missing_data, k=3)
    assert missing_summary.cost_per_solved is None
    assert missing_summary.raw_cps is None
    missing_gate = _invoke(["gate", str(missing_path), "--k", "3", "--markdown"])
    assert missing_gate.exit_code == 1, missing_gate.output
    assert "UNCOMPUTABLE" in missing_gate.output


def test_p1_r3_null_labels_and_dual_labels_and_duplicate_trials(tmp_path: Path) -> None:
    null_trace = _trajectory_doc("a" * 32, "task-null", 0)
    null_doc = {
        "trajectories": [null_trace],
        "evaluations": [
            {
                "source_trace_id": "a" * 32,
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": None,
                "workbench_passed": None,
                "score_label_source": None,
            }
        ],
    }
    null_path = _write_json(tmp_path / "null-labels.eval.json", null_doc)
    null_data = extract_bundle_data(null_path)
    rec = null_data.records[0]
    assert rec.verdict is None
    assert rec.passed is None
    assert rec.benchmark_passed is None
    assert rec.workbench_passed is None
    null_summary = summarize_bundle(null_data, k=1)
    assert null_summary.solved_count == 0
    null_gate = _invoke(["gate", str(null_path), "--k", "1"])
    assert null_gate.exit_code == 1, null_gate.output

    dual_trajectories = [
        _trajectory_doc(f"{chr(ord('b') + i)}" * 32, "task-dual", i) for i in range(3)
    ]
    dual_runs = [
        {
            "suite": "base",
            "trajectory": trace,
            "evaluation": {
                "source_trace_id": trace["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": False,
                "workbench_passed": True,
                "score_label_source": "workbench_passed",
            },
        }
        for trace in dual_trajectories
    ]
    payload = ReportPayloadBuilder().add_runs(dual_runs).build()
    metric_row = payload["metrics"][0]
    curve = {point["k"]: point for point in metric_row["stability_curve"]}
    assert curve[3]["pass_pow_k"] == pytest.approx(0.0)
    assert metric_row["n_pass"] == 0

    null_report_runs = [
        {
            "suite": "base",
            "trajectory": null_trace,
            "evaluation": {
                "source_trace_id": null_trace["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": None,
                "workbench_passed": None,
                "score_label_source": None,
            },
        }
    ]
    null_report = ReportPayloadBuilder().add_runs(null_report_runs).build()
    null_row = null_report["metrics"][0]
    assert null_row["n_pass"] == 0
    assert null_row["pass_at_1"] is None

    duplicate_runs = [
        {
            "suite": "base",
            "trajectory": _trajectory_doc("c" * 32, "task-dup", 0),
            "evaluation": {
                "source_trace_id": "c" * 32,
                "evaluator_version": "eval-v1",
                "verdict": "pass",
            },
        },
        {
            "suite": "base",
            "trajectory": _trajectory_doc("d" * 32, "task-dup", 0),
            "evaluation": {
                "source_trace_id": "d" * 32,
                "evaluator_version": "eval-v1",
                "verdict": "pass",
            },
        },
    ]
    with pytest.raises(ValueError, match="duplicate"):
        ReportPayloadBuilder().add_runs(duplicate_runs).build()
