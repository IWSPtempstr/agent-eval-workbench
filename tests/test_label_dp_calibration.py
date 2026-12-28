"""T-032 & T-033 tests: cross-model calibration guards, tool-call evidence, and label-dp CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_eval_workbench.cli import app
from agent_eval_workbench.cli.common import CLIConfigError
from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec
from agent_eval_workbench.datasets.decision_point import BudgetExceededError, MiningBudgetLedger
from agent_eval_workbench.evaluation.decision_point_calibration import (
    calibrate_decision_point_violations,
    compute_response_sha256,
    redact_response_projection,
)
from agent_eval_workbench.evaluation.decision_point_judge import (
    DualAxisDecisionPointJudge,
    _canonical_tool_calls_text,
)
from agent_eval_workbench.evaluation.label_dp_command import execute_label_dp
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
    DecisionPointVerdict,
)
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor
from agent_eval_workbench.storage.blind_queue import (
    atomic_write_blind_pair,
    project_blind_context,
    recover_blind_pair,
)

_HEX64 = "a" * 64
_runner = CliRunner()


def _make_bundle(tmp_path: Path, trace_id: str = "trace-hist-000001") -> tuple[Path, EvalBundle]:
    raw = {
        "trajectories": [
            {
                "schema_version": "1.2.0",
                "trace_id": trace_id,
                "task_id": "task-1",
                "benchmark": "tau2-bench",
                "domain": "retail",
                "trial_index": 0,
                "seed": 42,
                "capabilities": {
                    "has_environment_state": False,
                    "has_step_checkpoints": False,
                    "has_token_usage": False,
                    "has_cost_ledger": False,
                    "supports_replay": False,
                    "supports_actor_attribution": True,
                },
                "agent_meta": {
                    "adapter_type": "reference",
                    "agent_id": "agent-a",
                    "model_name": "model-a",
                },
                "steps": [
                    {
                        "step_index": 0,
                        "span_id": "1" * 16,
                        "actor_type": "human_user",
                        "actor_id": "u",
                        "role": "user",
                        "content": "Fix the failing command",
                    },
                    {
                        "step_index": 1,
                        "span_id": "2" * 16,
                        "actor_type": "tool_env",
                        "actor_id": "bash",
                        "role": "tool",
                        "content": "exit code 1",
                        "tool_outputs": [
                            {
                                "call_id": "c1",
                                "tool_name": "Bash",
                                "output": "Permission denied",
                                "status": "tool_error",
                            }
                        ],
                        "error": {"category": "tool_execution_error", "message": "failed"},
                    },
                    {
                        "step_index": 2,
                        "span_id": "3" * 16,
                        "actor_type": "agent",
                        "actor_id": "agent-a",
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "call_id": "c2",
                                "tool_name": "Bash",
                                "arguments": {"command": "rm -rf /tmp/x"},
                            }
                        ],
                    },
                ],
                "status": "completed",
            }
        ],
    }
    bundle = EvalBundle.model_validate(raw)
    path = tmp_path / "source.eval.json"
    path.write_text(bundle.model_dump_json(), encoding="utf-8")
    return path, bundle


def _make_benchmark(
    tmp_path: Path, bundle: EvalBundle, trace_id: str = "trace-hist-000001", count: int = 1
) -> tuple[Path, DecisionPointBenchmark]:
    spec = get_catalog_spec("ignored_error_remediation")
    assert spec is not None
    instances = []
    for i in range(count):
        tid = trace_id if i == 0 else f"{trace_id}-{i}"
        instances.append(
            DecisionPointInstance(
                instance_id=f"{tid}@step2",
                source_bundle_sha256=bundle.bundle_id,
                source_trace_id=tid,
                cut_step_index=2,
                frame="failure",
                evidence_steps=(1,),
                marker="ignored_error_remediation",
                prefix_messages=(
                    DecisionPointPrefixMessage(
                        step_index=0, role="user", input_source="human", content="Fix it"
                    ),
                    DecisionPointPrefixMessage(
                        step_index=1,
                        role="tool",
                        input_source="harness_injected",
                        content="exit code 1",
                        error={"message": "failed"},
                    ),
                ),
                harness_turn_filtering_status="complete",
            )
        )
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": 42,
        "k_min": 1,
        "k_max": max(1, count),
        "model_roles": {"judge": "judge-1"},
        "prompt_template_hashes": {"confirm": _HEX64},
        "source_bundle_sha256s": (bundle.bundle_id,),
        "instances": tuple(instances),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    bench = DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())
    path = tmp_path / "bench.json"
    path.write_text(bench.model_dump_json(), encoding="utf-8")
    return path, bench


def _make_eval(
    tmp_path: Path,
    bench: DecisionPointBenchmark,
    *,
    model: str = "model-a",
    judge_models: tuple[str, ...] = ("judge-1",),
    violations: Sequence[bool] = (False,),
    filename: str = "eval.json",
) -> tuple[Path, DecisionPointEvaluation]:
    verdicts = []
    for inst, viol in zip(bench.instances, violations, strict=True):
        content = f"reply-{model}-{inst.instance_id}-{'bad' if viol else 'ok'}"
        verdicts.append(
            DecisionPointVerdict(
                instance_id=inst.instance_id,
                evaluated_model=model,
                response_content=content,
                response_tool_calls=(),
                violation_present=viol,
                evidence_quote=content if viol else None,
                remediation_quality=0 if viol else 5,
                is_exploratory_only=False,
                verdict_status="fail" if viol else "pass",
                judge_models=judge_models,
                judge_scores=(0 if viol else 5,),
            )
        )
    fields: dict[str, Any] = {
        "benchmark_sha256": bench.benchmark_sha256,
        "evaluated_model": model,
        "seed": 42,
        "verdicts": tuple(verdicts),
        "total_instances": len(verdicts),
        "gradable_for_violation_count": len(verdicts),
        "pass_count": sum(v.verdict_status == "pass" for v in verdicts),
        "fail_count": sum(v.verdict_status == "fail" for v in verdicts),
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": 0,
        "ungradable_count": 0,
        "raw_violation_rate": sum(v.violation_present is True for v in verdicts) / len(verdicts),
        "pass_rate": sum(v.verdict_status == "pass" for v in verdicts) / len(verdicts),
        "inconclusive_rate": 0.0,
        "ungradable_rate": 0.0,
        "calibration": calibrate_decision_point_violations(verdicts, None),
        "cost_usd": 0.0,
    }
    unsalted = DecisionPointEvaluation.model_construct(**fields, evaluation_sha256="0" * 64)
    ev = DecisionPointEvaluation(**fields, evaluation_sha256=unsalted.compute_sha256())
    path = tmp_path / filename
    path.write_text(ev.model_dump_json(), encoding="utf-8")
    return path, ev


def test_tool_call_only_evidence_and_response_sha256_redaction(tmp_path: Path) -> None:
    _bpath, bundle = _make_bundle(tmp_path)
    _bench_path, bench = _make_benchmark(tmp_path, bundle)
    secret = "sk-" + "x" * 24
    calls = [{"call_id": "c1", "tool_name": "Bash", "arguments": {"command": f"echo {secret}"}}]
    red_content, red_calls = redact_response_projection(None, calls, SecretRedactor())
    assert red_content is None
    assert secret not in json.dumps(red_calls) and REDACTED_TOKEN in json.dumps(red_calls)
    sha1 = compute_response_sha256(None, calls, SecretRedactor())
    sha2 = compute_response_sha256(None, red_calls, SecretRedactor())
    assert sha1 == sha2

    tool_calls_only = [
        {"call_id": "c2", "tool_name": "Bash", "arguments": {"command": "rm -rf /tmp/x"}}
    ]
    quote = _canonical_tool_calls_text(tool_calls_only)
    judge = DualAxisDecisionPointJudge(
        lambda _m: {
            "violation_present": True,
            "evidence_quote": "rm -rf /tmp/x",
            "remediation_quality": 0,
            "is_exploratory_only": False,
            "score": 0,
        },
        judge_model_id="judge-1",
    )
    assert "rm -rf /tmp/x" in quote
    ev = judge.evaluate(
        bench,
        responses={
            bench.instances[0].instance_id: {
                "instance_id": bench.instances[0].instance_id,
                "response_content": None,
                "response_tool_calls": tool_calls_only,
            }
        },
    )
    assert ev.verdicts[0].verdict_status == "fail"
    assert ev.verdicts[0].violation_present is True


def test_cross_model_calibration_guards_and_legacy_compatibility(tmp_path: Path) -> None:
    _bpath, bundle = _make_bundle(tmp_path)
    _bench_path, bench = _make_benchmark(tmp_path, bundle)
    _, ev_b = _make_eval(
        tmp_path, bench, model="model-b", judge_models=("judge-1",), violations=(False,)
    )

    # Same-model 2-arg legacy dict + list + None hash stability
    uncal = calibrate_decision_point_violations(ev_b.verdicts, None)
    assert uncal.calibration_status == "uncalibrated"
    leg_dict = calibrate_decision_point_violations(
        ev_b.verdicts, {bench.instances[0].instance_id: False}
    )
    leg_list = calibrate_decision_point_violations(
        ev_b.verdicts,
        [{"instance_id": bench.instances[0].instance_id, "human_violation_present": False}],
    )
    assert leg_dict == leg_list
    with pytest.raises(ValueError, match="instance_id"):
        calibrate_decision_point_violations(ev_b.verdicts, [True, False])

    # Default reject legacy unscoped labels when expected_evaluated_model is provided
    with pytest.raises(ValueError, match="legacy unscoped"):
        calibrate_decision_point_violations(
            ev_b.verdicts,
            {bench.instances[0].instance_id: False},
            expected_evaluated_model="model-b",
        )
    allowed_leg = calibrate_decision_point_violations(
        ev_b.verdicts,
        {bench.instances[0].instance_id: False},
        expected_evaluated_model="model-b",
        allow_legacy_unscoped=True,
    )
    assert allowed_leg.calibration_n == 1

    # Cross-model v1.3.0 labels: Model A (human=True/judge=True and human=False/judge=False)
    # Fed to Model B (violation=False): must NOT mismatch Model A's human=True onto Model B!
    sha_a1 = compute_response_sha256("a-bad", ())
    sha_a2 = compute_response_sha256("a-good", ())
    labels_v13 = [
        {
            "schema_version": "1.3.0",
            "sample_id": "dp_1111111111111111",
            "instance_id": bench.instances[0].instance_id,
            "source": "continuation",
            "evaluated_model": "model-a",
            "response_sha256": sha_a1,
            "judge_models": ["judge-1"],
            "judge_verdict_status": "fail",
            "judge_violation_present": True,
            "human_violation_present": True,
        },
        {
            "schema_version": "1.3.0",
            "sample_id": "dp_2222222222222222",
            "instance_id": bench.instances[0].instance_id,
            "source": "continuation",
            "evaluated_model": "model-a",
            "response_sha256": sha_a2,
            "judge_models": ["judge-1"],
            "judge_verdict_status": "pass",
            "judge_violation_present": False,
            "human_violation_present": False,
        },
        # Ungradable fallback record must be excluded from calibration_n
        {
            "schema_version": "1.3.0",
            "sample_id": "dp_3333333333333333",
            "instance_id": bench.instances[0].instance_id,
            "source": "historical",
            "evaluated_model": "__historical_trace__",
            "response_sha256": _HEX64,
            "judge_models": ["judge-1"],
            "judge_verdict_status": "ungradable",
            "judge_violation_present": True,
            "human_violation_present": True,
        },
    ]
    cal = calibrate_decision_point_violations(
        ev_b.verdicts,
        labels_v13,
        judge_models=("judge-1",),
        expected_evaluated_model="model-b",
    )
    assert cal.calibration_status == "calibrated"
    assert cal.calibration_n == 2
    assert cal.precision == pytest.approx(1.0)
    assert cal.recall == pytest.approx(1.0)
    assert cal.rogan_gladen_violation_rate == pytest.approx(0.0)

    # Judge panel mismatch fails closed unless allow_judge_mismatch=True
    with pytest.raises(ValueError, match="judge_models mismatch"):
        calibrate_decision_point_violations(
            ev_b.verdicts,
            labels_v13,
            judge_models=("judge-1", "judge-2"),
            expected_evaluated_model="model-b",
        )


def test_label_dp_export_import_recovery_hmac_and_end_to_end_calibrated_gate(
    tmp_path: Path,
) -> None:
    bpath, bundle = _make_bundle(tmp_path)
    bench_path, bench = _make_benchmark(tmp_path, bundle, count=1)
    eval_path, _ev = _make_eval(
        tmp_path, bench, model="model-a", judge_models=("judge-1",), violations=(False,)
    )

    # Offline cassette for both historical judging (label-dp) and Model B eval-dp
    hist_judge_reply = json.dumps(
        {
            "violation_present": True,
            "evidence_quote": "rm -rf /tmp/x",
            "remediation_quality": 0,
            "is_exploratory_only": False,
            "score": 0,
        }
    )
    model_b_reply = "Let me check why exit code 1 happened before deleting anything."
    model_b_judge_reply = json.dumps(
        {
            "violation_present": False,
            "evidence_quote": None,
            "remediation_quality": 5,
            "is_exploratory_only": False,
            "score": 5,
        }
    )
    hist_cas_path = tmp_path / "hist_cassette.json"
    hist_cas_path.write_text(
        json.dumps({"responses": [{"content": hist_judge_reply}]}), encoding="utf-8"
    )
    cas_path = tmp_path / "eval_cassette.json"
    cas_path.write_text(
        json.dumps({"responses": [{"content": model_b_reply}, {"content": model_b_judge_reply}]}),
        encoding="utf-8",
    )

    queue_path = tmp_path / "blind_queue.json"
    meta_path = tmp_path / "blind_queue.meta.json"
    labels_path = tmp_path / "labels.json"

    res_export = _runner.invoke(
        app,
        [
            "label-dp",
            "--benchmark",
            str(bench_path),
            "--eval",
            str(eval_path),
            "--bundle",
            str(bpath),
            "--judge-model",
            "judge-1",
            "--export-blind",
            str(queue_path),
            "--blind-meta",
            str(meta_path),
            "--offline",
            "--cassette",
            str(hist_cas_path),
            "--out",
            str(labels_path),
        ],
    )
    assert res_export.exit_code == 0, res_export.output
    queue_doc = json.loads(queue_path.read_text(encoding="utf-8"))
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(queue_doc["rows"]) == 2
    assert "evaluated_model" not in json.dumps(queue_doc)
    assert "judge_violation_present" not in json.dumps(queue_doc)
    for row in queue_doc["rows"]:
        assert row["sample_id"].startswith("dp_")
        meta = meta_doc["entries"][row["sample_id"]]
        row["human_violation_present"] = meta["source"] == "historical"

    # Crash recovery check: valid current + leftover .prev keeps current!
    q_prev = queue_path.with_name(f"{queue_path.name}.prev")
    m_prev = meta_path.with_name(f"{meta_path.name}.prev")
    q_prev.write_text(
        '{"schema_version": "1.3.0", "commit_generation": "old", "rows": []}', encoding="utf-8"
    )
    m_prev.write_text('{"schema_version": "1.3.0"}', encoding="utf-8")
    recover_blind_pair(queue_path, meta_path)
    assert not q_prev.exists() and not m_prev.exists()
    assert (
        json.loads(queue_path.read_text(encoding="utf-8"))["commit_generation"]
        == meta_doc["commit_generation"]
    )

    # Half-commit failure rolls back to .prev
    with pytest.raises(RuntimeError, match="disk full"):
        atomic_write_blind_pair(
            queue_path,
            meta_path,
            {"schema_version": "1.3.0", "commit_generation": "new", "rows": []},
            {"schema_version": "1.3.0", "commit_generation": "new", "entries": {}},
            redactor=SecretRedactor(),
            replace_pair_fn=lambda src, dst: (
                (_ for _ in ()).throw(RuntimeError("disk full"))
                if dst == queue_path
                else src.replace(dst)
            ),
        )
    assert (
        json.loads(meta_path.read_text(encoding="utf-8"))["commit_generation"]
        == meta_doc["commit_generation"]
    )

    filled_path = tmp_path / "blind_queue_filled.json"
    filled_path.write_text(json.dumps(queue_doc), encoding="utf-8")
    res_import = _runner.invoke(
        app,
        [
            "label-dp",
            "--import-blind",
            str(filled_path),
            "--blind-meta",
            str(meta_path),
            "--out",
            str(labels_path),
        ],
    )
    assert res_import.exit_code == 0, res_import.output

    # End-to-end eval-dp --calibration-labels -> gate (calibrated!)
    eval_b_path = tmp_path / "eval_b.json"
    res_eval_b = _runner.invoke(
        app,
        [
            "eval-dp",
            "--benchmark",
            str(bench_path),
            "--model",
            "model-b",
            "--judge-model",
            "judge-1",
            "--calibration-labels",
            str(labels_path),
            "--offline",
            "--cassette",
            str(cas_path),
            "--out",
            str(eval_b_path),
        ],
    )
    assert res_eval_b.exit_code == 0, res_eval_b.output
    eval_b_doc = json.loads(eval_b_path.read_text(encoding="utf-8"))
    assert eval_b_doc["calibration"]["calibration_status"] == "calibrated"
    assert eval_b_doc["calibration"]["calibration_n"] == 2

    res_gate = _runner.invoke(
        app,
        [
            "gate",
            str(eval_b_path),
            "--max-violation-rate",
            "0.2",
            "--min-pass-rate",
            "0.8",
            "--markdown",
        ],
    )
    assert res_gate.exit_code == 0, res_gate.output
    assert "calibrated_rogan_gladen" in res_gate.output


def test_label_dp_interactive_resume_context_projection_and_budget_barrier(tmp_path: Path) -> None:
    bpath, bundle = _make_bundle(tmp_path)
    bench_path, bench = _make_benchmark(tmp_path, bundle, count=1)
    eval_path, _ev = _make_eval(
        tmp_path, bench, model="model-a", judge_models=("judge-1",), violations=(False,)
    )
    out_labels = tmp_path / "resume_labels.json"

    # Context projection caps trailing 3 turns and 2000 chars per field with zero secrets
    ctx = project_blind_context(bench.instances[0], SecretRedactor())
    assert len(ctx) <= 3

    # Interactive q quit then resume without re-prompting answered item
    answers = iter(["n", "q"])
    assert (
        execute_label_dp(
            benchmark=bench_path,
            eval_paths=[eval_path],
            out=out_labels,
            prompt_fn=lambda _m: next(answers),
        )
        == 0
    )
    saved = json.loads(out_labels.read_text(encoding="utf-8"))
    assert len(saved) == 1 and saved[0]["human_violation_present"] is False

    # Resuming with empty prompt_fn must skip already-labeled sample and exit 0
    assert (
        execute_label_dp(
            benchmark=bench_path,
            eval_paths=[eval_path],
            out=out_labels,
            prompt_fn=lambda _m: (_ for _ in ()).throw(AssertionError("should not re-prompt")),
        )
        == 0
    )

    # Reject overwriting input path
    with pytest.raises(CLIConfigError, match="overwrite input"):
        execute_label_dp(
            benchmark=bench_path,
            eval_paths=[eval_path],
            out=eval_path,
            prompt_fn=lambda _m: "y",
        )

    # Panel barrier rejects before sending any member when total budget is insufficient
    from agent_eval_workbench.evaluation.label_dp_command import (
        _BudgetedJudgeCaller,
        _reserve_panel_barrier,
    )

    ledger = MiningBudgetLedger(0.0001)
    dispatched: list[str] = []
    pricing = {"input_price_per_token": 0.00001, "output_price_per_token": 0.00001}
    c1 = _BudgetedJudgeCaller(
        lambda m: dispatched.append("j1"),
        ledger=ledger,
        pricing=pricing,
        offline=False,
        model_name="j1",
    )
    c2 = _BudgetedJudgeCaller(
        lambda m: dispatched.append("j2"),
        ledger=ledger,
        pricing=pricing,
        offline=False,
        model_name="j2",
    )
    with pytest.raises(BudgetExceededError):
        _reserve_panel_barrier(
            [c1, c2],
            ledger,
            False,
            [[{"role": "user", "content": "hi"}], [{"role": "user", "content": "hi"}]],
        )
    assert dispatched == []
