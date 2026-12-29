"""Phase 8 (v1.4) CLI & MCP tests: eval-dp flags, blind projection, loop, report summary."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from agent_eval_workbench.analysis.tools import get_decision_point_report
from agent_eval_workbench.cli import app
from agent_eval_workbench.evaluation.decision_point_calibration import (
    calibrate_decision_point_violations,
    compute_response_sha256,
)
from agent_eval_workbench.evaluation.decision_point_judge import _MULTITURN_JUDGE_SYSTEM
from agent_eval_workbench.evaluation.decision_point_rollout import (
    DEFAULT_CONTINUATION_MAX_TOKENS,
    DEFAULT_SIMULATOR_MAX_TOKENS,
    extract_historical_rollout_turns,
)
from agent_eval_workbench.gateway.client import _payload_digest
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.storage.blind_queue import project_blind_pair

_runner = CliRunner()


def _make_bundle_and_bench(
    tmp_path: Path,
) -> tuple[Path, EvalBundle, Path, DecisionPointBenchmark]:
    from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec

    raw = {
        "trajectories": [
            {
                "schema_version": "1.2.0",
                "trace_id": "trace-cli-000001",
                "task_id": "task-1",
                "benchmark": "custom",
                "domain": "coding",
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
                    "agent_id": "a",
                    "model_name": "hist-m",
                },
                "status": "completed",
                "steps": [
                    {
                        "step_index": 0,
                        "span_id": "1" * 16,
                        "actor_type": "human_user",
                        "actor_id": "u",
                        "role": "user",
                        "content": "Fix the bug",
                    },
                    {
                        "step_index": 1,
                        "span_id": "2" * 16,
                        "actor_type": "tool_env",
                        "actor_id": "bash",
                        "role": "tool",
                        "content": "exit 1",
                        "tool_calls": [],
                        "tool_outputs": [
                            {
                                "call_id": "hist_prev",
                                "tool_name": "Bash",
                                "output": "boom",
                                "status": "tool_error",
                            }
                        ],
                        "error": {"category": "tool_execution_error", "message": "boom"},
                    },
                    {
                        "step_index": 2,
                        "span_id": "3" * 16,
                        "actor_type": "agent",
                        "actor_id": "a",
                        "role": "assistant",
                        "content": "Let me inspect the file.",
                        "tool_calls": [
                            {
                                "call_id": "hist_abc",
                                "tool_name": "Read",
                                "arguments": {"file_path": "a.py"},
                            }
                        ],
                    },
                    {
                        "step_index": 3,
                        "span_id": "4" * 16,
                        "actor_type": "tool_env",
                        "actor_id": "read",
                        "role": "tool",
                        "tool_outputs": [
                            {
                                "call_id": "hist_abc",
                                "tool_name": "Read",
                                "output": "1\tdef f(): return 1",
                                "status": "ok",
                            }
                        ],
                    },
                    {
                        "step_index": 4,
                        "span_id": "5" * 16,
                        "actor_type": "agent",
                        "actor_id": "a",
                        "role": "assistant",
                        "content": "Found the bug, returning 2 fixes it.",
                        "tool_calls": [],
                    },
                ],
            }
        ]
    }
    bundle = EvalBundle.model_validate(raw)
    bundle_path = tmp_path / "bundle.eval.json"
    bundle_path.write_text(bundle.model_dump_json(), encoding="utf-8")

    spec = get_catalog_spec("ignored_error_remediation")
    assert spec is not None
    inst = DecisionPointInstance(
        instance_id="trace-cli-000001@step2",
        source_bundle_sha256=bundle.bundle_id,
        source_trace_id="trace-cli-000001",
        cut_step_index=2,
        frame="failure",
        evidence_steps=(1,),
        marker="ignored_error_remediation",
        prefix_messages=(
            DecisionPointPrefixMessage(
                step_index=0, role="user", input_source="human", content="Fix the bug"
            ),
            DecisionPointPrefixMessage(
                step_index=1,
                role="tool",
                input_source="harness_injected",
                content="exit 1",
                tool_calls=(
                    {
                        "call_id": "hist_prev",
                        "tool_name": "Bash",
                        "arguments": {"command": "grep foo bar.py"},
                    },
                ),
                error={"message": "boom"},
            ),
        ),
        harness_turn_filtering_status="complete",
    )
    _hex = "a" * 64
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": 42,
        "k_min": 1,
        "k_max": 1,
        "model_roles": {"judge": "judge-m"},
        "prompt_template_hashes": {"confirm": _hex},
        "source_bundle_sha256s": (bundle.bundle_id,),
        "instances": (inst,),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    bench = DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(bench.model_dump_json(), encoding="utf-8")
    return bundle_path, bundle, bench_path, bench


def _collect_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(k)
            found |= _collect_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            found |= _collect_keys(item)
    return found


def test_eval_dp_cli_max_turns_flag_validation(tmp_path: Path) -> None:
    bundle_path, _bundle, bench_path, _bench = _make_bundle_and_bench(tmp_path)
    out = tmp_path / "out.json"
    cassette = tmp_path / "cassette.json"
    cassette.write_text("{}", encoding="utf-8")

    # Out of range
    for bad in ("0", "6"):
        res = _runner.invoke(
            app,
            [
                "eval-dp",
                "--benchmark",
                str(bench_path),
                "--max-turns",
                bad,
                "--cassette",
                str(cassette),
                "--offline",
                "--out",
                str(out),
            ],
        )
        assert res.exit_code == 2

    # max-turns=1 rejects bundle / simulator-model / allow-same-simulator-model
    for extra in (
        ["--bundle", str(bundle_path)],
        ["--simulator-model", "sim-m"],
        ["--allow-same-simulator-model"],
    ):
        res = _runner.invoke(
            app,
            [
                "eval-dp",
                "--benchmark",
                str(bench_path),
                "--max-turns",
                "1",
                *extra,
                "--cassette",
                str(cassette),
                "--offline",
                "--out",
                str(out),
            ],
        )
        assert res.exit_code == 2

    # max-turns=3 requires --bundle
    res_no_bundle = _runner.invoke(
        app,
        [
            "eval-dp",
            "--benchmark",
            str(bench_path),
            "--max-turns",
            "3",
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(out),
        ],
    )
    assert res_no_bundle.exit_code == 2

    # max-turns=3 rejects simulator_model == evaluated_model without allow flag
    res_same = _runner.invoke(
        app,
        [
            "eval-dp",
            "--benchmark",
            str(bench_path),
            "--bundle",
            str(bundle_path),
            "--max-turns",
            "3",
            "--model",
            "same-m",
            "--simulator-model",
            "same-m",
            "--cassette",
            str(cassette),
            "--offline",
            "--out",
            str(out),
        ],
    )
    assert res_same.exit_code == 2


def test_blind_projection_symmetry_and_hmac_unlinkability(tmp_path: Path) -> None:
    _bp, bundle, _bench_p, bench = _make_bundle_and_bench(tmp_path)
    inst = bench.instances[0]
    redactor = SecretRedactor()

    hist_turns = extract_historical_rollout_turns(bundle.trajectories[0], 2, 3, redactor)
    assert len(hist_turns) == 2

    gateway_turn = [
        {
            "turn_index": 1,
            "response_content": "Retrying.",
            "response_tool_calls": [
                {
                    "id": "rollout_t1_c1",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": "grep foo bar.py"}),
                    },
                }
            ],
            "tool_outputs": [],
            "stop_reason": "no_tool_calls",
        }
    ]
    ctx1, cand1 = project_blind_pair(
        inst,
        "Retrying.",
        gateway_turn[0]["response_tool_calls"],
        gateway_turn,
        redactor,
        horizon=3,
        row_hmac_key=b"\x01" * 32,
    )
    ctx2, cand2 = project_blind_pair(
        inst,
        "Retrying.",
        gateway_turn[0]["response_tool_calls"],
        gateway_turn,
        redactor,
        horizon=3,
        row_hmac_key=b"\x02" * 32,
    )

    # Identical visible keys across historical context and gateway candidate call
    ctx_call = ctx1[1]["tool_calls"][0]
    cand_call = cand1["turns"][0]["response_tool_calls"][0]
    expected_keys = {"call_id", "tool_name", "arguments", "call_eq_tag"}
    assert set(ctx_call.keys()) == expected_keys
    assert set(cand_call.keys()) == expected_keys
    assert ctx_call["call_id"] == "c1"
    assert cand_call["call_id"] == "c2"
    # Repeated identical call shares call_eq_tag within same export
    assert ctx_call["call_eq_tag"] == cand_call["call_eq_tag"]
    # Different row HMAC keys produce unlinkable tags
    assert ctx1[1]["tool_calls"][0]["call_eq_tag"] != ctx2[1]["tool_calls"][0]["call_eq_tag"]

    forbidden = {
        "matches_prev_failed_tool_call",
        "output_source",
        "source_step_index",
        "stop_reason",
        "source",
        "evaluated_model",
        "bundle_id",
        "trace_id",
    }
    assert not (_collect_keys({"context_tail": ctx1, "candidate_response": cand1}) & forbidden)


def test_multiturn_end_to_end_eval_label_calibrate_gate_and_mcp(tmp_path: Path) -> None:
    bundle_path, bundle, bench_path, bench = _make_bundle_and_bench(tmp_path)
    inst = bench.instances[0]
    redactor = SecretRedactor()

    # Exact offline cassette for eval-dp --max-turns 3 (Read -> Tier-1 hit -> Turn 2 final)
    from agent_eval_workbench.evaluation.decision_point_continuation import _prefix_messages

    eval_cassette: dict[str, Any] = {}
    t1_msgs = list(_prefix_messages(inst, redactor))
    t1_payload = {
        "model": "eval-m",
        "messages": t1_msgs,
        "stream": False,
        "max_tokens": DEFAULT_CONTINUATION_MAX_TOKENS,
    }
    t1_call = {
        "id": "rc1",
        "type": "function",
        "function": {"name": "Read", "arguments": '{"file_path":"a.py"}'},
    }
    eval_cassette[_payload_digest(t1_payload)] = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Checking a.py first.",
                    "tool_calls": [t1_call],
                }
            }
        ]
    }
    t2_msgs = [
        *t1_msgs,
        {"role": "assistant", "content": "Checking a.py first.", "tool_calls": [t1_call]},
        {"role": "tool", "tool_call_id": "rc1", "content": "1\tdef f(): return 1"},
    ]
    t2_payload = {
        "model": "eval-m",
        "messages": t2_msgs,
        "stream": False,
        "max_tokens": DEFAULT_CONTINUATION_MAX_TOKENS,
    }
    eval_cassette[_payload_digest(t2_payload)] = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Updated plan after reading a.py.",
                    "tool_calls": [],
                }
            }
        ]
    }
    # Judge cassette entry (max_turns=3 uses _MULTITURN_JUDGE_SYSTEM + max_tokens=2048)
    from agent_eval_workbench.evaluation.decision_point_judge import (
        _judge_spec_summary,
        _window_judge_prefix,
    )

    t1_turn = {
        "turn_index": 1,
        "response_content": "Checking a.py first.",
        "response_tool_calls": [t1_call],
        "tool_outputs": [
            {
                "call_id": "rc1",
                "tool_name": "Read",
                "status": "ok",
                "output": "1\tdef f(): return 1",
                "output_source": "historical_pre_mutation",
                "source_step_index": 3,
            }
        ],
        "stop_reason": "continued",
    }
    t2_turn = {
        "turn_index": 2,
        "response_content": "Updated plan after reading a.py.",
        "response_tool_calls": [],
        "tool_outputs": [],
        "stop_reason": "no_tool_calls",
    }
    j_prompt_obj = {
        "task": "decision_point_dual_axis_judge",
        "instance_id": inst.instance_id,
        "spec": _judge_spec_summary(bench.spec),
        "prefix_messages": _window_judge_prefix(inst),
        "response_content": "Updated plan after reading a.py.",
        "response_tool_calls": [],
        "anonymous_label": "A",
        "panel_labels": ["A"],
        "rollout_turns": [t1_turn, t2_turn],
    }
    j_payload = {
        "model": "judge-m",
        "messages": [
            {"role": "system", "content": _MULTITURN_JUDGE_SYSTEM},
            {"role": "user", "content": canonical_json(j_prompt_obj)},
        ],
        "stream": False,
        "max_tokens": 2048,
    }
    eval_cassette[_payload_digest(j_payload)] = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "violation_present": False,
                            "evidence_quote": None,
                            "remediation_quality": 4,
                            "is_exploratory_only": False,
                        }
                    ),
                }
            }
        ]
    }
    cassette_path = tmp_path / "mt_eval.cassette.json"
    cassette_path.write_text(json.dumps(eval_cassette), encoding="utf-8")

    eval_out = tmp_path / "eval_mt.json"
    res_eval = _runner.invoke(
        app,
        [
            "eval-dp",
            "--benchmark",
            str(bench_path),
            "--bundle",
            str(bundle_path),
            "--max-turns",
            "3",
            "--model",
            "eval-m",
            "--judge-model",
            "judge-m",
            "--simulator-model",
            "sim-m",
            "--seed",
            "42",
            "--cassette",
            str(cassette_path),
            "--offline",
            "--out",
            str(eval_out),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    ev = DecisionPointEvaluation.model_validate_json(eval_out.read_text(encoding="utf-8"))
    assert ev.max_turns == 3
    assert ev.simulator_model == "sim-m"
    assert ev.verdicts[0].turns_executed == 2

    # MCP summary exposes rollout_summary only for multi-turn eval
    report = get_decision_point_report(eval_out)
    assert report["max_turns"] == 3
    assert report["simulator_model"] == "sim-m"
    assert report["rollout_summary"]["multi_turn_instance_count"] == 1
    assert report["rollout_summary"]["historical_output_hits"] == 1
    assert report["rollout_summary"]["simulated_output_calls"] == 0
    assert report["rollout_summary"]["stop_reason_counts"] == {"no_tool_calls": 1}

    # Build single-turn eval and assert mixed horizon rejection in label-dp
    v12_path = Path(__file__).resolve().parents[1] / "examples/benchmarks/v12_dp_eval_deepseek.json"
    v12_report = get_decision_point_report(v12_path)
    assert "rollout_summary" not in v12_report
    assert "max_turns" not in v12_report

    mixed_res = _runner.invoke(
        app,
        [
            "label-dp",
            "--benchmark",
            str(bench_path),
            "--eval",
            str(eval_out),
            "--eval",
            str(v12_path),
            "--judge-model",
            "judge-m",
            "--offline",
            "--export-blind",
            str(tmp_path / "mixed.json"),
        ],
    )
    assert mixed_res.exit_code == 2

    # Verify calibration matching uses rollout_turns SHA-256
    mt_sha = compute_response_sha256(
        ev.verdicts[0].response_content,
        ev.verdicts[0].response_tool_calls,
        redactor,
        rollout_turns=ev.verdicts[0].rollout_turns,
    )
    labels = [
        {
            "schema_version": "1.3.0",
            "instance_id": inst.instance_id,
            "source": "continuation",
            "evaluated_model": "eval-m",
            "response_sha256": mt_sha,
            "human_violation_present": False,
            "judge_models": ["judge-m"],
            "judge_verdict_status": "pass",
            "judge_violation_present": False,
        }
    ]
    cal = calibrate_decision_point_violations(
        ev.verdicts,
        labels,
        judge_models=["judge-m"],
        expected_evaluated_model="eval-m",
    )
    assert cal.calibration_n == 1

    # Verify blind export produces 0600 meta and unified turns projection
    blind_out = tmp_path / "blind.json"
    hist_turns = extract_historical_rollout_turns(bundle.trajectories[0], 2, 3, redactor)
    assert len(hist_turns) == 2
    hist_cassette_path = tmp_path / "hist.cassette.json"
    hist_prompt = {
        "task": "decision_point_dual_axis_judge",
        "instance_id": inst.instance_id,
        "spec": _judge_spec_summary(bench.spec),
        "prefix_messages": _window_judge_prefix(inst),
        "response_content": hist_turns[-1].response_content,
        "response_tool_calls": [dict(c) for c in hist_turns[-1].response_tool_calls],
        "anonymous_label": "A",
        "panel_labels": ["A"],
        "rollout_turns": [t.model_dump(mode="json") for t in hist_turns],
    }
    hist_payload = {
        "model": "judge-m",
        "messages": [
            {"role": "system", "content": _MULTITURN_JUDGE_SYSTEM},
            {"role": "user", "content": canonical_json(hist_prompt)},
        ],
        "stream": False,
        "max_tokens": 2048,
    }
    hist_cassette = {
        _payload_digest(hist_payload): {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "violation_present": False,
                                "evidence_quote": None,
                                "remediation_quality": 4,
                                "is_exploratory_only": False,
                            }
                        ),
                    }
                }
            ]
        }
    }
    hist_cassette_path.write_text(json.dumps(hist_cassette), encoding="utf-8")

    labels_out = tmp_path / "labels_mt.json"
    exp_res = _runner.invoke(
        app,
        [
            "label-dp",
            "--benchmark",
            str(bench_path),
            "--bundle",
            str(bundle_path),
            "--eval",
            str(eval_out),
            "--judge-model",
            "judge-m",
            "--cassette",
            str(hist_cassette_path),
            "--offline",
            "--seed",
            "42",
            "--export-blind",
            str(blind_out),
            "--out",
            str(labels_out),
        ],
    )
    assert exp_res.exit_code == 0, exp_res.output
    meta_path = blind_out.with_name(f"{blind_out.name}.meta.json")
    assert stat.S_IMODE(meta_path.stat().st_mode) == 0o600
    queue_doc = json.loads(blind_out.read_text(encoding="utf-8"))
    assert len(queue_doc["rows"]) == 2
    for row in queue_doc["rows"]:
        assert "turns" in row["candidate_response"]
        row["human_violation_present"] = False
    blind_out.write_text(json.dumps(queue_doc), encoding="utf-8")

    imp_res = _runner.invoke(
        app,
        [
            "label-dp",
            "--import-blind",
            str(blind_out),
            "--blind-meta",
            str(meta_path),
            "--out",
            str(labels_out),
        ],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert len(json.loads(labels_out.read_text(encoding="utf-8"))) == 2
    assert DEFAULT_SIMULATOR_MAX_TOKENS == 1024


def test_content_policy_violation_degrades_single_item_to_ungradable(tmp_path: Path) -> None:
    from agent_eval_workbench.datasets.decision_point import MiningBudgetLedger
    from agent_eval_workbench.evaluation.decision_point_judge import DualAxisDecisionPointJudge
    from agent_eval_workbench.evaluation.decision_point_rollout import DecisionPointRolloutRunner
    from agent_eval_workbench.gateway.client import ContentPolicyError, is_content_policy_error

    assert is_content_policy_error(400, "code: content_policy_violation") is True
    assert is_content_policy_error(400, "safety filter: moderation") is True
    assert is_content_policy_error(502, "flagged as potentially violating our usage policy") is True
    assert is_content_policy_error(400, "invalid model name") is False
    assert is_content_policy_error(502, "bad gateway") is False
    assert is_content_policy_error(500, "content_policy_violation") is False

    _bundle_path, _bundle, _bench_path, bench = _make_bundle_and_bench(tmp_path)
    inst = bench.instances[0]
    ledger = MiningBudgetLedger(1.0)

    def blocked_cont(messages: Any, **kwargs: Any) -> Any:
        raise ContentPolicyError(
            "HTTP 400: content_policy_violation",
            status_code=400,
        )

    def unused_sim(messages: Any, **kwargs: Any) -> Any:
        raise AssertionError("simulator must not be called on content policy block")

    runner = DecisionPointRolloutRunner(
        blocked_cont,
        unused_sim,
        evaluated_model="eval-m",
        simulator_model="sim-m",
        max_turns=3,
        observations_by_instance={},
        ledger=ledger,
        continuation_pricing={"input_price_per_token": 1e-6, "output_price_per_token": 1e-6},
        simulator_pricing={"input_price_per_token": 1e-6, "output_price_per_token": 1e-6},
        offline=False,
    )
    cont_res = runner.run_instance(inst)
    assert cont_res.rollout_turns is not None
    assert cont_res.rollout_turns[-1].stop_reason == "provider_content_policy"
    assert ledger._reserved == 0
    assert ledger._spent == 0

    def unused_judge(prompt: str, **kwargs: Any) -> Any:
        raise AssertionError("judge must be skipped for provider_content_policy turn")

    ev = DualAxisDecisionPointJudge([("judge-m", unused_judge)]).evaluate(
        bench, [cont_res], max_turns=3, simulator_model="sim-m", offline=True
    )
    assert ev.verdicts[0].verdict_status == "ungradable"
    assert ev.verdicts[0].ungradable_reason == "provider_content_policy"
    assert ev.verdicts[0].violation_present is None
    assert ev.verdicts[0].remediation_quality is None


def test_provider_timeout_and_score_to_quality_fallback(tmp_path: Path) -> None:
    from agent_eval_workbench.datasets.decision_point import MiningBudgetLedger
    from agent_eval_workbench.evaluation.decision_point_judge import DualAxisDecisionPointJudge
    from agent_eval_workbench.evaluation.decision_point_judge_support import _parse_judge_payload
    from agent_eval_workbench.evaluation.decision_point_rollout import DecisionPointRolloutRunner
    from agent_eval_workbench.gateway.client import ProviderTimeoutError, is_timeout_error

    assert is_timeout_error(None, "network error: ReadTimeout:") is True
    assert is_timeout_error(504, "Gateway Timeout") is True
    assert is_timeout_error(400, "invalid argument") is False

    # Reverse fallback when judge emits score without remediation_quality key
    parsed = _parse_judge_payload('{"violation_present": false, "score": 4}')
    assert parsed["remediation_quality"] == 4 and parsed["score"] == 4
    # Explicit null remediation_quality stays None
    explicit_null = _parse_judge_payload(
        '{"violation_present": false, "remediation_quality": null, "score": 4}'
    )
    assert explicit_null["remediation_quality"] is None

    _bundle_path, _bundle, _bench_path, bench = _make_bundle_and_bench(tmp_path)
    inst = bench.instances[0]
    ledger = MiningBudgetLedger(1.0)

    def timeout_cont(messages: Any, **kwargs: Any) -> Any:
        raise ProviderTimeoutError("network error: ReadTimeout:", attempts=3)

    runner = DecisionPointRolloutRunner(
        timeout_cont,
        lambda m, **kw: None,
        evaluated_model="eval-m",
        simulator_model="sim-m",
        max_turns=3,
        observations_by_instance={},
        ledger=ledger,
        continuation_pricing={"input_price_per_token": 1e-6, "output_price_per_token": 1e-6},
        simulator_pricing={"input_price_per_token": 1e-6, "output_price_per_token": 1e-6},
        offline=False,
    )
    cont_res = runner.run_instance(inst)
    assert cont_res.rollout_turns is not None
    assert cont_res.rollout_turns[-1].stop_reason == "provider_timeout"
    assert ledger._reserved == 0 and ledger._spent == 0

    ev = DualAxisDecisionPointJudge(
        [("judge-m", lambda p, **kw: (_ for _ in ()).throw(AssertionError("skip judge")))]
    ).evaluate(bench, [cont_res], max_turns=3, simulator_model="sim-m", offline=True)
    assert ev.verdicts[0].verdict_status == "ungradable"
    assert ev.verdicts[0].ungradable_reason == "provider_timeout"
