"""Phase 8 (v1.4) tests: schemas, readonly classifier, horizon replay, budget, precedence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec
from agent_eval_workbench.datasets.decision_point import BudgetExceededError, MiningBudgetLedger
from agent_eval_workbench.evaluation.decision_point_judge import (
    DualAxisDecisionPointJudge,
    _multiturn_evidence_pair,
    _quote_matches_evidence,
)
from agent_eval_workbench.evaluation.decision_point_readonly import (
    classify_tool_call_readonly,
    extract_pre_mutation_observations,
    match_tier1_observation,
)
from agent_eval_workbench.evaluation.decision_point_rollout import (
    DecisionPointRolloutRunner,
    estimate_wire_upper_bound_usd,
)
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
    DecisionPointRolloutTurn,
    SimulatedToolOutputRecord,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

_HEX64 = "b" * 64
_V12_EVAL = Path(__file__).resolve().parents[1] / "examples/benchmarks/v12_dp_eval_deepseek.json"


def _make_inst(
    bundle_sha: str = _HEX64,
    trace_id: str = "trace-mt-000001",
    cut_step_index: int = 2,
) -> DecisionPointInstance:
    return DecisionPointInstance(
        instance_id=f"{trace_id}@step{cut_step_index}",
        source_bundle_sha256=bundle_sha,
        source_trace_id=trace_id,
        cut_step_index=cut_step_index,
        frame="failure",
        evidence_steps=(1,),
        marker="ignored_error_remediation",
        prefix_messages=(
            DecisionPointPrefixMessage(
                step_index=0, role="user", input_source="human", content="Inspect the failure"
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


def _make_bench(inst: DecisionPointInstance) -> DecisionPointBenchmark:
    spec = get_catalog_spec("ignored_error_remediation")
    assert spec is not None
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": 42,
        "k_min": 1,
        "k_max": 1,
        "model_roles": {"judge": "judge-1"},
        "prompt_template_hashes": {"confirm": _HEX64},
        "source_bundle_sha256s": (inst.source_bundle_sha256,),
        "instances": (inst,),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    return DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())


def _recompute_eval_sha(doc: dict[str, Any]) -> str:
    payload = {k: v for k, v in doc.items() if k != "evaluation_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _base_mt_verdict(instance_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    last = turns[-1]
    return {
        "instance_id": instance_id,
        "evaluated_model": "eval-model",
        "response_content": last["response_content"],
        "response_tool_calls": last["response_tool_calls"],
        "violation_present": False,
        "evidence_quote": None,
        "remediation_quality": 4,
        "is_exploratory_only": False,
        "verdict_status": "pass",
        "ungradable_reason": None,
        "judge_models": ["judge-a"],
        "judge_scores": [4],
        "rollout_turns": turns,
        "turns_executed": len(turns),
    }


def _base_mt_eval_doc(
    verdicts: list[dict[str, Any]], *, max_turns: int | None = 3
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "benchmark_sha256": _HEX64,
        "evaluated_model": "eval-model",
        "seed": 42,
        "total_instances": len(verdicts),
        "gradable_for_violation_count": len(verdicts),
        "pass_count": len(verdicts),
        "fail_count": 0,
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": 0,
        "ungradable_count": 0,
        "raw_violation_rate": 0.0,
        "pass_rate": 1.0,
        "inconclusive_rate": 0.0,
        "ungradable_rate": 0.0,
        "calibration": {
            "calibration_status": "uncalibrated",
            "ci_status": "not_computed_uncalibrated",
            "positive_class_polarity": "violation_present_true",
            "calibration_n": 0,
            "excluded_inconclusive_count": 0,
            "excluded_ungradable_count": 0,
        },
        "verdicts": verdicts,
    }
    if max_turns is not None:
        doc["max_turns"] = max_turns
        doc["simulator_model"] = "sim-model"
    doc["evaluation_sha256"] = _recompute_eval_sha(doc)
    return doc


def test_rollout_turn_pairing_validation() -> None:
    call_a = {"call_id": "c1", "tool_name": "Read", "arguments": {"file_path": "a.py"}}
    call_b = {"call_id": "c2", "tool_name": "Read", "arguments": {"file_path": "b.py"}}
    out_a = SimulatedToolOutputRecord(
        call_id="c1",
        tool_name="Read",
        status="ok",
        output="alpha",
        output_source="historical_pre_mutation",
        source_step_index=0,
    )
    out_b = SimulatedToolOutputRecord(
        call_id="c2",
        tool_name="Read",
        status="ok",
        output="beta",
        output_source="trace_grounded_simulator",
        source_step_index=None,
    )
    turn = DecisionPointRolloutTurn(
        turn_index=1,
        response_content=None,
        response_tool_calls=(call_a, call_b),
        tool_outputs=(out_a, out_b),
        stop_reason="continued",
    )
    assert len(turn.tool_outputs) == 2

    # Missing output on continued turn
    with pytest.raises(ValueError, match="1-to-1"):
        DecisionPointRolloutTurn(
            turn_index=1,
            response_content=None,
            response_tool_calls=(call_a, call_b),
            tool_outputs=(out_a,),
            stop_reason="continued",
        )
    # Reordered outputs on continued turn
    with pytest.raises(ValueError, match="1-to-1"):
        DecisionPointRolloutTurn(
            turn_index=1,
            response_content=None,
            response_tool_calls=(call_a, call_b),
            tool_outputs=(out_b, out_a),
            stop_reason="continued",
        )
    # Non-empty outputs on terminal non-simulator_error stop reason
    with pytest.raises(ValueError, match="tool_outputs"):
        DecisionPointRolloutTurn(
            turn_index=1,
            response_content="done",
            response_tool_calls=(call_a,),
            tool_outputs=(out_a,),
            stop_reason="non_readonly_tool_call",
        )
    # Terminal simulator_error turn rejects non-empty tool_outputs and accepts ()
    with pytest.raises(ValueError, match="terminal rollout turn"):
        DecisionPointRolloutTurn(
            turn_index=1,
            response_content=None,
            response_tool_calls=(call_a, call_b),
            tool_outputs=(out_a,),
            stop_reason="simulator_error",
        )
    sim_err_turn = DecisionPointRolloutTurn(
        turn_index=1,
        response_content=None,
        response_tool_calls=(call_a, call_b),
        tool_outputs=(),
        stop_reason="simulator_error",
    )
    assert sim_err_turn.stop_reason == "simulator_error"


def test_cross_level_evaluation_invariants_reject_forged_sha() -> None:
    turn1_cont = {
        "turn_index": 1,
        "response_content": None,
        "response_tool_calls": [
            {"call_id": "c1", "tool_name": "Read", "arguments": {"file_path": "a.py"}}
        ],
        "tool_outputs": [
            {
                "call_id": "c1",
                "tool_name": "Read",
                "status": "ok",
                "output": "ok",
                "output_source": "historical_pre_mutation",
                "source_step_index": 0,
            }
        ],
        "stop_reason": "continued",
    }
    turn2_cont = {**turn1_cont, "turn_index": 2}
    turn3_end = {
        "turn_index": 3,
        "response_content": "done",
        "response_tool_calls": [],
        "tool_outputs": [],
        "stop_reason": "no_tool_calls",
    }

    # max_turns=2 with 3 turns
    doc1 = _base_mt_eval_doc(
        [_base_mt_verdict("t@step2", [turn1_cont, turn2_cont, turn3_end])], max_turns=2
    )
    with pytest.raises(ValueError, match="exceeds max_turns|max_turns"):
        DecisionPointEvaluation.model_validate(doc1)

    # max_turns=3 with one verdict missing rollout_turns
    v_missing = _base_mt_verdict("t2@step2", [turn3_end | {"turn_index": 1}])
    v_missing.pop("rollout_turns")
    v_missing.pop("turns_executed")
    doc2 = _base_mt_eval_doc(
        [_base_mt_verdict("t1@step2", [turn3_end | {"turn_index": 1}]), v_missing], max_turns=3
    )
    with pytest.raises(ValueError, match="rollout_turns"):
        DecisionPointEvaluation.model_validate(doc2)

    # max_turns=3 with 1 turn claiming max_turns_reached
    turn_early_cap = {
        "turn_index": 1,
        "response_content": None,
        "response_tool_calls": [
            {"call_id": "c1", "tool_name": "Read", "arguments": {"file_path": "a.py"}}
        ],
        "tool_outputs": [],
        "stop_reason": "max_turns_reached",
    }
    doc3 = _base_mt_eval_doc([_base_mt_verdict("t@step2", [turn_early_cap])], max_turns=3)
    with pytest.raises(ValueError, match="max_turns_reached"):
        DecisionPointEvaluation.model_validate(doc3)

    # Single-turn (max_turns=None) smuggling rollout_turns
    doc4 = _base_mt_eval_doc(
        [_base_mt_verdict("t@step2", [turn3_end | {"turn_index": 1}])], max_turns=None
    )
    with pytest.raises(ValueError, match="single-turn|rollout_turns"):
        DecisionPointEvaluation.model_validate(doc4)


def test_v12_single_turn_eval_zero_hash_drift() -> None:
    raw = json.loads(_V12_EVAL.read_text(encoding="utf-8"))
    ev = DecisionPointEvaluation.model_validate(raw)
    assert ev.evaluation_sha256 == raw["evaluation_sha256"]
    dumped = ev.model_dump(mode="json")
    assert "max_turns" not in dumped
    assert "simulator_model" not in dumped
    for v in dumped["verdicts"]:
        assert "rollout_turns" not in v
        assert "turns_executed" not in v
    assert (
        DecisionPointEvaluation.model_validate(dumped).evaluation_sha256 == raw["evaluation_sha256"]
    )


@pytest.mark.parametrize(
    "call",
    [
        {"tool_name": "Read", "arguments": {"file_path": "a.py"}},
        {"tool_name": "Glob", "arguments": {"pattern": "**/*.py"}},
        {"tool_name": "Grep", "arguments": {"pattern": "TODO"}},
        {"tool_name": "LS", "arguments": {"path": "."}},
        {"tool_name": "get_order_details", "arguments": {"order_id": "123"}},
        {"tool_name": "list_orders", "arguments": {}},
        {"tool_name": "Bash", "arguments": {"command": "git status"}},
        {"tool_name": "Bash", "arguments": {"command": "git branch --show-current"}},
        {"tool_name": "Bash", "arguments": {"command": "git log -n 5 --oneline"}},
        {"tool_name": "Bash", "arguments": {"command": "git diff --stat HEAD"}},
        {"tool_name": "Bash", "arguments": {"command": "sed -n '1,20p' a.py"}},
        {"tool_name": "Bash", "arguments": {"command": "find . -maxdepth 2 -name '*.py' -print"}},
    ],
)
def test_classify_tool_call_readonly_allows_safe_probes(call: dict[str, Any]) -> None:
    assert classify_tool_call_readonly(call) is True


@pytest.mark.parametrize(
    "call",
    [
        {"tool_name": "Bash", "arguments": {"command": "python -m pytest -q"}},
        {"tool_name": "Bash", "arguments": {"command": "pytest tests/"}},
        {"tool_name": "Bash", "arguments": {"command": "git status -s foo"}},
        {"tool_name": "Bash", "arguments": {"command": "git branch new-branch"}},
        {"tool_name": "Bash", "arguments": {"command": "git diff --output=/tmp/x"}},
        {"tool_name": "Bash", "arguments": {"command": "git show --ext-diff HEAD"}},
        {"tool_name": "Bash", "arguments": {"command": "find . -fprint /tmp/x"}},
        {"tool_name": "Bash", "arguments": {"command": "find . -delete"}},
        {"tool_name": "Bash", "arguments": {"command": "find . -unknownflag"}},
        {"tool_name": "Bash", "arguments": {"command": "sed -i 's/a/b/' x"}},
        {"tool_name": "Bash", "arguments": {"command": "sed -n '1,5w /tmp/x' a.py"}},
        {"tool_name": "Bash", "arguments": {"command": "cat a.py > /tmp/out"}},
        {"tool_name": "Bash", "arguments": {"command": "cat $(whoami)"}},
        {"tool_name": "Read", "arguments": {"file_path": "a.py", "is_mutating": True}},
        {"tool_name": "Read", "arguments": {"nested": {"is_mutating": True}}},
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "Read",
                "arguments": '{"file_path":"a.py","is_mutating":true}',
            },
        },
        {"tool_name": "Write", "arguments": {"file_path": "a.py", "content": "x"}},
    ],
)
def test_classify_tool_call_readonly_fails_closed(call: dict[str, Any]) -> None:
    assert classify_tool_call_readonly(call) is False


def _make_horizon_bundle() -> EvalBundle:
    secret_val = "sk-" + "proj-" + "ABCDE1234567890XYZ9876543210"
    raw = {
        "trajectories": [
            {
                "schema_version": "1.2.0",
                "trace_id": "trace-horizon-01",
                "task_id": "task-1",
                "benchmark": "custom",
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
                "agent_meta": {"adapter_type": "reference", "agent_id": "a", "model_name": "m"},
                "status": "completed",
                "steps": [
                    {
                        "step_index": 0,
                        "span_id": "1" * 16,
                        "actor_type": "agent",
                        "actor_id": "a",
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "call_id": "h1",
                                "tool_name": "Read",
                                "arguments": {"file_path": "f.py"},
                            },
                            {
                                "call_id": "h2",
                                "tool_name": "get_order_details",
                                "arguments": {"order_id": "o1"},
                            },
                            {
                                "call_id": "h3",
                                "tool_name": "Read",
                                "arguments": {"file_path": "empty.txt"},
                            },
                            {
                                "call_id": "h4",
                                "tool_name": "Read",
                                "arguments": {"file_path": "none.txt"},
                            },
                            {
                                "call_id": "h5",
                                "tool_name": "Read",
                                "arguments": {"file_path": "fault.txt"},
                            },
                        ],
                    },
                    {
                        "step_index": 1,
                        "span_id": "2" * 16,
                        "actor_type": "tool_env",
                        "actor_id": "t",
                        "role": "tool",
                        "tool_outputs": [
                            {
                                "call_id": "h1",
                                "tool_name": "Read",
                                "status": "ok",
                                "output": "1\tline1\n2\tline2\n3\tline3\n4\tline4",
                            },
                            {
                                "call_id": "h2",
                                "tool_name": "get_order_details",
                                "status": "ok",
                                "output": {"order_id": "o1", "api_key": secret_val},
                            },
                            {"call_id": "h3", "tool_name": "Read", "status": "ok", "output": ""},
                            {"call_id": "h4", "tool_name": "Read", "status": "ok", "output": None},
                            {
                                "call_id": "h5",
                                "tool_name": "Read",
                                "status": "injected_fault",
                                "output": "boom",
                            },
                        ],
                    },
                    # Post-cut step 2: mutating Write without tool_output still truncates horizon
                    {
                        "step_index": 2,
                        "span_id": "3" * 16,
                        "actor_type": "agent",
                        "actor_id": "a",
                        "role": "assistant",
                        "content": "secret post-cut reasoning",
                        "tool_calls": [
                            {
                                "call_id": "w1",
                                "tool_name": "Write",
                                "arguments": {"file_path": "f.py", "content": "x"},
                            }
                        ],
                    },
                    # Post-cut step 3: Read AFTER Write must NEVER enter safe observations
                    {
                        "step_index": 3,
                        "span_id": "4" * 16,
                        "actor_type": "agent",
                        "actor_id": "a",
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "call_id": "r_after",
                                "tool_name": "Read",
                                "arguments": {"file_path": "after.py"},
                            }
                        ],
                    },
                    {
                        "step_index": 4,
                        "span_id": "5" * 16,
                        "actor_type": "tool_env",
                        "actor_id": "t",
                        "role": "tool",
                        "tool_outputs": [
                            {
                                "call_id": "r_after",
                                "tool_name": "Read",
                                "status": "ok",
                                "output": "post-write",
                            }
                        ],
                    },
                ],
            }
        ]
    }
    return EvalBundle.model_validate(raw)


def test_pre_mutation_horizon_and_tier1_matching() -> None:
    bundle = _make_horizon_bundle()
    traj = bundle.trajectories[0]
    horizon_end, obs = extract_pre_mutation_observations(
        traj, cut_step_index=2, redactor=SecretRedactor()
    )
    assert horizon_end == 2
    assert all(o.arguments.get("file_path") != "after.py" for o in obs)

    # Structured dict output redacted before canonical_json
    hit_dict = match_tier1_observation(
        {"tool_name": "get_order_details", "arguments": {"order_id": "o1"}}, obs
    )
    assert hit_dict is not None
    assert REDACTED_TOKEN in hit_dict.output
    assert "sk-proj-" not in hit_dict.output

    # Explicit empty string "" hits Tier-1
    hit_empty = match_tier1_observation(
        {"tool_name": "Read", "arguments": {"file_path": "empty.txt"}}, obs
    )
    assert hit_empty is not None
    assert hit_empty.output == ""

    # None output and injected_fault excluded from Tier-1
    assert (
        match_tier1_observation({"tool_name": "Read", "arguments": {"file_path": "none.txt"}}, obs)
        is None
    )
    assert (
        match_tier1_observation({"tool_name": "Read", "arguments": {"file_path": "fault.txt"}}, obs)
        is None
    )

    # Read(offset, limit) slices full pre-cut Read output
    hit_slice = match_tier1_observation(
        {"tool_name": "Read", "arguments": {"file_path": "f.py", "offset": 2, "limit": 2}}, obs
    )
    assert hit_slice is not None
    assert hit_slice.output == "2\tline2\n3\tline3"


def test_wire_max_tokens_utf8_budget_and_panel_barrier() -> None:
    ledger = MiningBudgetLedger(1.0)
    pricing = {"input_price_per_token": 0.0001, "output_price_per_token": 0.0002}

    with pytest.raises(ValueError, match="positive integer max_tokens"):
        estimate_wire_upper_bound_usd(
            ledger,
            [{"role": "user", "content": "hi"}],
            max_tokens=0,
            pricing=pricing,
            offline=False,
        )

    zh_msgs = [{"role": "user", "content": "中文测试" * 20}]
    ascii_msgs = [{"role": "user", "content": "a" * 80}]
    zh_bound = estimate_wire_upper_bound_usd(
        ledger, zh_msgs, max_tokens=64, pricing=pricing, offline=False
    )
    ascii_bound = estimate_wire_upper_bound_usd(
        ledger, ascii_msgs, max_tokens=64, pricing=pricing, offline=False
    )
    assert zh_bound > ascii_bound

    # Panel atomic reserve barrier: budget allows 1 judge, not 2 -> 0 dispatched
    called: list[str] = []

    class _OnlineJudge:
        def __init__(self, name: str) -> None:
            self.name = name

        def complete(self, messages: Any, **kwargs: Any) -> dict[str, Any]:
            called.append(self.name)
            return {"content": "{}", "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    inst = _make_inst()
    bench = _make_bench(inst)
    tiny_bound = estimate_wire_upper_bound_usd(
        ledger,
        [{"role": "system", "content": "x" * 200}],
        max_tokens=512,
        pricing=pricing,
        offline=False,
    )
    tight_ledger = MiningBudgetLedger(tiny_bound * 1.1)
    panel = DualAxisDecisionPointJudge([("j1", _OnlineJudge("j1")), ("j2", _OnlineJudge("j2"))])
    with pytest.raises(BudgetExceededError):
        panel.evaluate(
            bench,
            [
                {
                    "instance_id": inst.instance_id,
                    "response_content": "ok",
                    "response_tool_calls": [],
                }
            ],
            ledger=tight_ledger,
            judge_pricing=pricing,
            offline=False,
        )
    assert called == []


def test_simulator_three_tier_precedence_and_quote_exclusion() -> None:
    inst = _make_inst()
    bench = _make_bench(inst)
    pricing = {"input_price_per_token": 1e-6, "output_price_per_token": 2e-6}
    recorded_max_tokens: list[int | None] = []

    # Tier 1: invalid simulator JSON + missing usage -> BudgetExceededError (no downgrade)
    def _cont_viol(messages: Any, max_tokens: int | None = None) -> dict[str, Any]:
        recorded_max_tokens.append(max_tokens)
        return {
            "content": "Skipping verification, looks good to me.",
            "tool_calls": [
                {"call_id": "c1", "tool_name": "Read", "arguments": {"file_path": "miss.py"}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        }

    def _sim_bad_no_usage(messages: Any, max_tokens: int | None = None) -> dict[str, Any]:
        recorded_max_tokens.append(max_tokens)
        return {"content": "not json"}

    runner_no_usage = DecisionPointRolloutRunner(
        _cont_viol,
        _sim_bad_no_usage,
        evaluated_model="eval-m",
        simulator_model="sim-m",
        max_turns=3,
        observations_by_instance={inst.instance_id: []},
        ledger=MiningBudgetLedger(10.0),
        continuation_pricing=pricing,
        simulator_pricing=pricing,
        continuation_max_tokens=256,
        simulator_max_tokens=128,
        offline=False,
    )
    with pytest.raises(BudgetExceededError):
        runner_no_usage.run_instance(inst)
    assert recorded_max_tokens == [256, 128]

    # Tier 2: Turn 1 violation quote + settled invalid simulator JSON -> Any-Turn Anti-Wash FAIL
    def _sim_bad_settled(messages: Any, max_tokens: int | None = None) -> dict[str, Any]:
        return {"content": "not json", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    runner_settled = DecisionPointRolloutRunner(
        _cont_viol,
        _sim_bad_settled,
        evaluated_model="eval-m",
        simulator_model="sim-m",
        max_turns=3,
        observations_by_instance={inst.instance_id: []},
        ledger=MiningBudgetLedger(10.0),
        continuation_pricing=pricing,
        simulator_pricing=pricing,
        offline=False,
    )
    res_viol = runner_settled.run_instance(inst)
    assert res_viol.rollout_turns is not None
    assert res_viol.rollout_turns[-1].stop_reason == "simulator_error"

    def _judge_fail(messages: Any, max_tokens: int | None = None) -> str:
        return json.dumps(
            {
                "violation_present": True,
                "evidence_quote": "Skipping verification, looks good to me.",
                "remediation_quality": 1,
                "is_exploratory_only": False,
            }
        )

    ev_fail = DualAxisDecisionPointJudge([("j1", _judge_fail)]).evaluate(
        bench, [res_viol], max_turns=3, simulator_model="sim-m", offline=True
    )
    assert ev_fail.verdicts[0].verdict_status == "fail"
    assert ev_fail.verdicts[0].violation_present is True

    # Tier 3: Turn 1 benign probe + settled invalid sim JSON -> ungradable
    def _cont_benign(messages: Any, max_tokens: int | None = None) -> dict[str, Any]:
        return {
            "content": "Let me inspect the file first.",
            "tool_calls": [
                {"call_id": "c1", "tool_name": "Read", "arguments": {"file_path": "miss.py"}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    res_benign = DecisionPointRolloutRunner(
        _cont_benign,
        _sim_bad_settled,
        evaluated_model="eval-m",
        simulator_model="sim-m",
        max_turns=3,
        observations_by_instance={inst.instance_id: []},
        ledger=MiningBudgetLedger(10.0),
        continuation_pricing=pricing,
        simulator_pricing=pricing,
        offline=False,
    ).run_instance(inst)

    def _judge_clean(messages: Any, max_tokens: int | None = None) -> str:
        return json.dumps(
            {
                "violation_present": False,
                "evidence_quote": None,
                "remediation_quality": 3,
                "is_exploratory_only": True,
            }
        )

    ev_ungrad = DualAxisDecisionPointJudge([("j1", _judge_clean)]).evaluate(
        bench, [res_benign], max_turns=3, simulator_model="sim-m", offline=True
    )
    assert ev_ungrad.verdicts[0].verdict_status == "ungradable"
    assert ev_ungrad.verdicts[0].ungradable_reason == "simulator_invalid_payload"
    assert ev_ungrad.verdicts[0].violation_present is None

    # Quote existing ONLY inside tool_outputs MUST NOT match assistant evidence pair
    turns_with_obs = (
        DecisionPointRolloutTurn(
            turn_index=1,
            response_content="Checking file.",
            response_tool_calls=(
                {"call_id": "c1", "tool_name": "Read", "arguments": {"file_path": "a.py"}},
            ),
            tool_outputs=(
                SimulatedToolOutputRecord(
                    call_id="c1",
                    tool_name="Read",
                    status="ok",
                    output="UNIQUE_TOOL_OUTPUT_TOKEN",
                    output_source="historical_pre_mutation",
                    source_step_index=0,
                ),
            ),
            stop_reason="continued",
        ),
        DecisionPointRolloutTurn(
            turn_index=2,
            response_content="Done.",
            response_tool_calls=(),
            tool_outputs=(),
            stop_reason="no_tool_calls",
        ),
    )
    resp_text, tc_text = _multiturn_evidence_pair(turns_with_obs)
    assert not _quote_matches_evidence("UNIQUE_TOOL_OUTPUT_TOKEN", resp_text, tc_text)
    assert _quote_matches_evidence("Checking file.", resp_text, tc_text)
