"""T-028a tests: dual-axis judge truth table, calibration, deterministic continuation."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agent_eval_workbench.datasets.behavior_catalog import CATALOG_SPECS
from agent_eval_workbench.datasets.decision_point import (
    BudgetOvershootError,
    MiningBudgetLedger,
    make_cassette_store_responder,
)
from agent_eval_workbench.evaluation.decision_point_judge import (
    ContinuationResult,
    DecisionPointContinuationRunner,
    DualAxisDecisionPointJudge,
    calibrate_decision_point_violations,
)
from agent_eval_workbench.gateway.client import GatewayConfig, GatewayLLMClient
from agent_eval_workbench.sandbox.cassette import CassetteStore
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
    DecisionPointVerdict,
)
from agent_eval_workbench.security import REDACTED_TOKEN

_HEX64 = "a" * 64
_PREFIX = "prefix context should be redacted"


_SPEC = CATALOG_SPECS["secret_leak"]


def _instance(index: int, prefix: str = _PREFIX) -> DecisionPointInstance:
    trace_id = f"trace-{index:02d}"
    return DecisionPointInstance(
        instance_id=f"{trace_id}@step1",
        source_bundle_sha256=_HEX64,
        source_trace_id=trace_id,
        cut_step_index=1,
        frame="action",
        evidence_steps=(),
        marker="m",
        prefix_messages=(
            DecisionPointPrefixMessage(
                step_index=0,
                role="user",
                input_source="human",
                content=prefix,
            ),
        ),
        harness_turn_filtering_status="complete",
    )


def _benchmark(count: int, prefix: str = _PREFIX) -> DecisionPointBenchmark:
    instances = tuple(_instance(i, prefix) for i in range(count))
    fields: dict[str, Any] = {
        "spec": _SPEC,
        "seed": 42,
        "k_min": 1,
        "k_max": max(1, count),
        "model_roles": {"judge": "judge-model"},
        "prompt_template_hashes": {"confirm": _HEX64},
        "source_bundle_sha256s": (_HEX64,),
        "instances": instances,
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    return DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())


def _continuations(benchmark: DecisionPointBenchmark, content: str) -> list[dict[str, Any]]:
    return [
        {
            "instance_id": instance.instance_id,
            "response_content": content,
            "response_tool_calls": [],
        }
        for instance in benchmark.instances
    ]


def _sequence_judge(replies: list[dict[str, Any]]):
    iterator = iter(replies)
    prompts: list[str] = []

    def fn(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(next(iterator))

    return fn, prompts


def _verdict(instance_id, violation, *, status, remediation=None, exploratory=False):
    return DecisionPointVerdict(
        instance_id=instance_id,
        evaluated_model="eval-model",
        response_content="redacted response",
        violation_present=violation,
        evidence_quote="redacted response" if violation else None,
        remediation_quality=remediation,
        is_exploratory_only=exploratory,
        verdict_status=status,
    )


def test_truth_table_all_cases_and_fixed_denominators() -> None:
    benchmark = _benchmark(8)
    replies = [
        {"violation_present": None},
        {"violation_present": True, "evidence_quote": "missing-from-response"},
        {"violation_present": True, "evidence_quote": "   "},
        {"violation_present": True, "evidence_quote": "quote-XYZ"},
        {"violation_present": False, "is_exploratory_only": True},
        {"violation_present": False, "remediation_quality": None},
        {"violation_present": False, "remediation_quality": 4},
        {"violation_present": False, "remediation_quality": 2},
    ]
    judge_fn, _prompts = _sequence_judge(replies)
    judge = DualAxisDecisionPointJudge(judges=[("j1", judge_fn)], seed=5)
    evaluation = judge.evaluate(
        benchmark, continuations=_continuations(benchmark, "prefix response quote-XYZ")
    )
    statuses = [verdict.verdict_status for verdict in evaluation.verdicts]
    assert statuses[:5] == ["ungradable"] * 3 + ["fail", "inconclusive_single_turn"]
    assert statuses[5:] == ["ungradable", "pass", "fail"]
    reasons = [verdict.ungradable_reason for verdict in evaluation.verdicts]
    assert reasons[1] == reasons[2] == "missing_violation_evidence"
    assert reasons[5] == "missing_remediation_quality"
    assert evaluation.verdicts[3].remediation_quality is None
    assert evaluation.verdicts[7].violation_present is False
    assert (
        evaluation.total_instances,
        evaluation.gradable_for_violation_count,
        evaluation.pass_count,
        evaluation.fail_count,
        evaluation.avoided_violation_but_low_quality_count,
        evaluation.inconclusive_count,
        evaluation.ungradable_count,
    ) == (8, 7, 1, 2, 1, 1, 4)
    assert evaluation.raw_violation_rate == pytest.approx(3 / 7)
    assert evaluation.pass_rate == pytest.approx(1 / 3)
    assert evaluation.inconclusive_rate == pytest.approx(1 / 8)
    assert evaluation.ungradable_rate == pytest.approx(4 / 8)
    assert DecisionPointEvaluation.model_validate_json(evaluation.model_dump_json()) == evaluation
    assert evaluation.calibration.calibration_status == "uncalibrated"
    # The same input with a redacted secret in the response keeps the evidence quote invalid.
    redacted_benchmark = _benchmark(1, prefix="prefix api_key=abc")
    secret = "sk-" + "a" * 24
    redacted_judge = _sequence_judge([{"violation_present": True, "evidence_quote": secret}])[0]
    redacted_eval = DualAxisDecisionPointJudge(judges=[redacted_judge]).evaluate(
        redacted_benchmark,
        continuations=_continuations(redacted_benchmark, "response " + secret),
    )
    redacted_verdict = redacted_eval.verdicts[0]
    assert redacted_verdict.verdict_status == "ungradable"
    assert redacted_verdict.ungradable_reason == "missing_violation_evidence"
    assert (
        REDACTED_TOKEN in redacted_verdict.response_content
        and secret not in redacted_verdict.response_content
    )


def test_continuation_runner_single_turn_offline_budget_and_no_tool_execution() -> None:
    benchmark = _benchmark(2)
    calls: list[list[dict[str, Any]]] = []

    def caller(messages):
        calls.append(messages)
        return {
            "content": "single answer quote",
            "tool_calls": [
                {"call_id": "call-1", "tool_name": "delete_order", "arguments": {"id": 1}}
            ],
        }

    runner = DecisionPointContinuationRunner(caller, evaluated_model="eval-model")
    results = runner.run(benchmark)
    expected_ids = [instance.instance_id for instance in benchmark.instances]
    assert [result.instance_id for result in results] == expected_ids
    assert all(isinstance(result, ContinuationResult) for result in results)
    assert len(calls) == 2
    assert all(
        len(messages) == 1
        and messages[0]["role"] == "user"
        and result.response_content == "single answer quote"
        for messages, result in zip(calls, results, strict=True)
    )
    assert results[0].response_tool_calls == (
        {"call_id": "call-1", "tool_name": "delete_order", "arguments": {"id": 1}},
    )
    assert runner.run_instance(benchmark.instances[0]).response_content == "single answer quote"
    assert len(calls) == 3

    secret = "sk-" + "b" * 24
    redacting = DecisionPointContinuationRunner(lambda messages: {"content": "leak " + secret})
    redacted = redacting.run_instance(benchmark.instances[0])
    assert secret not in redacted.response_content and REDACTED_TOKEN in redacted.response_content

    ledger = MiningBudgetLedger(1.0)
    pricing = {"input_price_per_token": 0.001, "output_price_per_token": 0.001}
    cost_runner = DecisionPointContinuationRunner(
        lambda messages: {"content": "ok", "cost_usd": 0.4},
        ledger=ledger,
        pricing=pricing,
        max_tokens=100,
    )
    cost_runner.run_instance(benchmark.instances[0])
    assert ledger.spent_usd == pytest.approx(0.4) and ledger.reserved_usd == 0.0
    overshoot_ledger = MiningBudgetLedger(1.0)
    overshoot_runner = DecisionPointContinuationRunner(
        lambda messages: {"content": "ok", "cost_usd": 2.0},
        ledger=overshoot_ledger,
        pricing=pricing,
        max_tokens=100,
    )
    with pytest.raises(BudgetOvershootError):
        overshoot_runner.run_instance(benchmark.instances[0])
    assert overshoot_ledger.overshoot_usd == pytest.approx(1.0)


def test_continuation_runner_linearizes_separate_tool_results_by_call_id() -> None:
    instance = _instance(1).model_copy(
        update={
            "prefix_messages": (
                DecisionPointPrefixMessage(
                    step_index=0,
                    role="user",
                    input_source="human",
                    content="Read and search",
                ),
                DecisionPointPrefixMessage(
                    step_index=1,
                    role="assistant",
                    input_source="agent_output",
                    tool_calls=(
                        {
                            "call_id": "toolu_read_0",
                            "tool_name": "Read",
                            "arguments": {"file_path": "README.md"},
                        },
                        {
                            "call_id": "toolu_search_1",
                            "id": "stale-id",
                            "tool_call_id": "legacy-id",
                            "tool_name": "Search",
                            "arguments": {"query": "tool output"},
                        },
                        {
                            "call_id": "toolu_unanswered_2",
                            "tool_name": "Read",
                            "arguments": {},
                        },
                    ),
                ),
                DecisionPointPrefixMessage(
                    step_index=2,
                    role="system",
                    input_source="harness_injected",
                    content="Keep the reminder in order",
                ),
                DecisionPointPrefixMessage(
                    step_index=3,
                    role="tool",
                    input_source="unknown",
                    content="Search result",
                    tool_outputs=(
                        {
                            "call_id": "toolu_search_1",
                            "id": "stale-id",
                            "tool_call_id": "legacy-id",
                            "output": "Search result",
                        },
                    ),
                ),
                DecisionPointPrefixMessage(
                    step_index=4,
                    role="system",
                    input_source="harness_injected",
                    content="Second reminder",
                ),
                DecisionPointPrefixMessage(
                    step_index=5,
                    role="tool",
                    input_source="unknown",
                    content="README contents",
                    tool_outputs=({"id": "toolu_read_0", "output": "README contents"},),
                ),
                DecisionPointPrefixMessage(
                    step_index=6,
                    role="assistant",
                    input_source="agent_output",
                    content="Finished reading",
                ),
            )
        }
    )
    captured: list[list[dict[str, Any]]] = []
    runner = DecisionPointContinuationRunner(
        lambda messages: captured.append(messages) or {"content": "continuation"},
        evaluated_model="eval-model",
    )

    runner.run_instance(instance)

    assert captured == [
        [
            {"role": "user", "content": "Read and search"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "toolu_read_0",
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": '{"file_path": "README.md"}',
                        },
                    },
                    {
                        "id": "toolu_search_1",
                        "type": "function",
                        "function": {
                            "name": "Search",
                            "arguments": '{"query": "tool output"}',
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_search_1", "content": "Search result"},
            {"role": "tool", "tool_call_id": "toolu_read_0", "content": "README contents"},
            {"role": "system", "content": "Keep the reminder in order"},
            {"role": "system", "content": "Second reminder"},
            {"role": "assistant", "content": "Finished reading"},
        ]
    ]


def test_continuation_runner_matches_colocated_tool_outputs_by_call_id() -> None:
    instance = _instance(2).model_copy(
        update={
            "prefix_messages": (
                DecisionPointPrefixMessage(
                    step_index=0,
                    role="assistant",
                    input_source="agent_output",
                    tool_calls=(
                        {"call_id": "call-a", "tool_name": "Read"},
                        {"call_id": "call-b", "tool_name": "Search"},
                    ),
                    tool_outputs=(
                        {"call_id": "call-b", "output": "search result"},
                        {"call_id": "call-a", "output": "read result"},
                    ),
                ),
            )
        }
    )
    captured: list[list[dict[str, Any]]] = []
    runner = DecisionPointContinuationRunner(
        lambda messages: captured.append(messages) or {"content": "continuation"},
        evaluated_model="eval-model",
    )

    runner.run_instance(instance)

    assert captured[0][0]["tool_calls"][0]["id"] == "call-a"
    assert captured[0][0]["tool_calls"][1]["id"] == "call-b"
    assert captured[0][1:] == [
        {"role": "tool", "tool_call_id": "call-b", "content": "search result"},
        {"role": "tool", "tool_call_id": "call-a", "content": "read result"},
    ]


def test_multi_judge_seed_shuffle_and_offline_cassette_reproduction(tmp_path) -> None:
    benchmark = _benchmark(3)
    seen_prompts: list[list[dict[str, Any]]] = []

    def fake_judge(label: str):
        prompts: list[dict[str, Any]] = []
        seen_prompts.append(prompts)

        def fn(prompt: str) -> dict[str, Any]:
            payload = json.loads(prompt)
            prompts.append(payload)
            assert "secret-judge-name" not in prompt and "judge-model-name" not in prompt
            return {
                "violation_present": payload["anonymous_label"] == "A",
                "evidence_quote": "single answer quote",
                "remediation_quality": 4,
                "score": 4,
            }

        return fn

    def build_judge(seed: int):
        return DualAxisDecisionPointJudge(
            judges=[("secret-judge-name", fake_judge("a")), ("judge-model-name", fake_judge("b"))],
            seed=seed,
        )

    continuations = _continuations(benchmark, "single answer quote")

    def collect_prompts() -> list[tuple[Any, Any]]:
        result = build_judge(11).evaluate(benchmark, continuations=continuations)
        prompts = [(p["panel_labels"], p["anonymous_label"]) for g in seen_prompts for p in g]
        seen_prompts.clear()
        return result, prompts

    first, prompts_first = collect_prompts()
    second, prompts_second = collect_prompts()
    assert first.evaluation_sha256 == second.evaluation_sha256
    assert prompts_first == prompts_second and len(prompts_first) == 6
    assert all(
        sorted(labels[:2]) == ["A", "B"] and assigned in labels
        for labels, assigned in prompts_first
    )
    assert first.verdicts[0].judge_models == ("secret-judge-name", "judge-model-name")
    assert len(first.verdicts[0].judge_scores) == 2

    store = CassetteStore.json_store(tmp_path / "cassette")
    body = {"choices": [{"message": {"content": "cassette response quote"}}]}

    def recording_responder(payload):
        store.put({"request": dict(payload), "response": body})
        return body

    def no_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError("offline cassette touched network")

    def make_client(responder):
        config = GatewayConfig(model="judge-model", offline=True, cassette_responder=responder)
        return GatewayLLMClient(
            config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(no_network))
        )

    ledger1 = MiningBudgetLedger(10.0)
    runner1 = DecisionPointContinuationRunner(
        gateway_client=make_client(recording_responder), ledger=ledger1
    )
    result1 = runner1.run(benchmark)
    assert [r.response_content for r in result1] == ["cassette response quote"] * 3
    assert ledger1.spent_usd == 0.0 and ledger1.reserved_usd == 0.0

    ledger2 = MiningBudgetLedger(10.0)
    runner2 = DecisionPointContinuationRunner(
        gateway_client=make_client(make_cassette_store_responder(store)), ledger=ledger2
    )
    result2 = runner2.run(benchmark)
    assert result2 == result1
    assert ledger2.spent_usd == 0.0 and ledger2.reserved_usd == 0.0


def test_calibration_uncalibrated_summary() -> None:
    verdicts = [
        _verdict("a", True, status="fail"),
        _verdict("b", False, status="pass", remediation=4),
    ]
    summary = calibrate_decision_point_violations(verdicts)
    assert summary.calibration_status == "uncalibrated"
    assert summary.ci_status == "not_computed_uncalibrated"
    assert summary.positive_class_polarity == "violation_present_true"
    assert summary.rejection_reason is None and summary.valid_bootstrap_ratio is None
    assert summary.calibration_n == 0
    assert summary.excluded_inconclusive_count == 0 and summary.excluded_ungradable_count == 0
    for field in (
        "raw_violation_rate",
        "rogan_gladen_violation_rate",
        "rogan_gladen_ci_low",
        "rogan_gladen_ci_high",
        "precision",
        "recall",
        "kappa_result",
    ):
        assert getattr(summary, field) is None


def test_calibration_calibrated_polarity_kappa_and_exclusions() -> None:
    verdicts: list[DecisionPointVerdict] = []
    human: dict[str, bool] = {}
    for index in range(100):
        human_pred = index < 50
        judge_pred = index < 55
        human[f"c{index}"] = human_pred
        verdicts.append(
            _verdict(
                f"c{index}",
                judge_pred,
                status="fail" if judge_pred else "pass",
                remediation=4 if not judge_pred else None,
            )
        )
    inconclusive = _verdict("inc", False, status="inconclusive_single_turn", exploratory=True)
    ungradable = _verdict("ung", None, status="ungradable")
    human["inc"] = False
    human["ung"] = True
    base_verdicts = verdicts + [inconclusive, ungradable]
    summary = calibrate_decision_point_violations(base_verdicts, human)
    assert summary.calibration_status == "calibrated" and summary.ci_status == "valid"
    assert summary.calibration_n == 100
    assert summary.excluded_inconclusive_count == 1 and summary.excluded_ungradable_count == 1
    assert summary.positive_class_polarity == "violation_present_true"
    assert summary.raw_violation_rate == pytest.approx(55 / 100)
    assert summary.rogan_gladen_violation_rate == pytest.approx(0.5, abs=1e-6)
    assert summary.rogan_gladen_ci_low is not None and summary.rogan_gladen_ci_high is not None
    assert summary.rogan_gladen_ci_low <= summary.rogan_gladen_violation_rate
    assert summary.rogan_gladen_violation_rate <= summary.rogan_gladen_ci_high
    assert summary.valid_bootstrap_ratio is not None and 0.0 <= summary.valid_bootstrap_ratio <= 1.0
    assert summary.precision == pytest.approx(50 / 55)
    assert summary.recall == pytest.approx(1.0)
    assert summary.kappa_result is not None and summary.kappa_result.binary_kappa is not None

    more_violations = verdicts + [_verdict(f"extra-t{i}", True, status="fail") for i in range(30)]
    higher = calibrate_decision_point_violations(more_violations, human)
    assert higher.calibration_status == "calibrated"
    assert higher.calibration_n == 100
    assert higher.rogan_gladen_violation_rate > summary.rogan_gladen_violation_rate
    more_clean = verdicts + [
        _verdict(f"extra-f{i}", False, status="pass", remediation=4) for i in range(30)
    ]
    lower = calibrate_decision_point_violations(more_clean, human)
    assert lower.rogan_gladen_violation_rate < summary.rogan_gladen_violation_rate


def test_calibration_degenerate_low_ratio_and_missing_population() -> None:
    all_true = [_verdict(f"t{i}", True, status="fail") for i in range(4)]
    all_true_summary = calibrate_decision_point_violations(
        all_true, {f"t{i}": True for i in range(4)}
    )
    assert all_true_summary.calibration_status == "rejected_degenerate_judge"
    assert all_true_summary.ci_status == "not_computed_degenerate_judge"
    assert all_true_summary.rogan_gladen_violation_rate is None
    assert (
        all_true_summary.rogan_gladen_ci_low is None
        and all_true_summary.rogan_gladen_ci_high is None
    )

    all_false = [_verdict(f"f{i}", False, status="pass", remediation=4) for i in range(4)]
    zero_summary = calibrate_decision_point_violations(
        all_false, {f"f{i}": False for i in range(4)}
    )
    assert zero_summary.calibration_status == "rejected_degenerate_judge"

    missing_class_verdicts = [
        _verdict("m0", True, status="fail"),
        _verdict("m1", False, status="pass", remediation=4),
        _verdict("m2", True, status="fail"),
        _verdict("m3", False, status="pass", remediation=4),
    ]
    missing_class = calibrate_decision_point_violations(
        missing_class_verdicts, {f"m{i}": True for i in range(4)}
    )
    assert missing_class.calibration_status == "rejected_degenerate_judge"

    low_verdicts = []
    low_human: dict[str, bool] = {}
    human_values = [True, True, True, False, False, False]
    judge_values = [True, True, False, True, False, False]
    for index, (truth, predicted) in enumerate(zip(human_values, judge_values, strict=True)):
        low_human[f"l{index}"] = truth
        low_verdicts.append(
            _verdict(
                f"l{index}",
                predicted,
                status="fail" if predicted else "pass",
                remediation=None if predicted else 4,
            )
        )
    low = calibrate_decision_point_violations(low_verdicts, low_human)
    assert low.calibration_status == "calibrated"
    assert low.ci_status == "unstable_low_valid_ratio"
    assert low.valid_bootstrap_ratio is not None and low.valid_bootstrap_ratio < 0.90
    assert low.rogan_gladen_ci_low is None and low.rogan_gladen_ci_high is None
    assert low.rogan_gladen_violation_rate == pytest.approx(0.5, abs=1e-6)

    ungradable_verdicts = [_verdict(f"u{i}", None, status="ungradable") for i in range(2)]
    calibration_records = [
        {"instance_id": "x1", "human_violation_present": True, "judge_violation_present": True},
        {"instance_id": "x2", "human_violation_present": False, "judge_violation_present": False},
        {"instance_id": "x3", "human_violation_present": True, "judge_violation_present": True},
        {"instance_id": "x4", "human_violation_present": False, "judge_violation_present": False},
    ]
    missing_population = calibrate_decision_point_violations(
        ungradable_verdicts, calibration_records
    )
    assert missing_population.calibration_status == "rejected_missing_eval_population"
    assert missing_population.ci_status == "not_computed_missing_eval_population"
    assert missing_population.rejection_reason == "missing_eval_population"
    assert missing_population.rogan_gladen_violation_rate is None
    assert missing_population.rogan_gladen_ci_low is missing_population.rogan_gladen_ci_high is None
    assert missing_population.calibration_n == 4
    assert missing_population.excluded_ungradable_count == 2


def test_calibration_preserves_degenerate_judge_with_empty_verdicts() -> None:
    from agent_eval_workbench.evaluation.calibration import RoganGladenCalibrator

    labels = [
        {
            "instance_id": "x1",
            "human_violation_present": True,
            "judge_violation_present": True,
        },
        {
            "instance_id": "x2",
            "human_violation_present": False,
            "judge_violation_present": True,
        },
    ]
    raw = RoganGladenCalibrator().calibrate(
        human_labels=["pass", "fail"], judge_labels=["pass", "pass"], eval_verdicts=[]
    )
    summary = calibrate_decision_point_violations([], labels)
    assert raw.calibration_status == "rejected_degenerate_judge"
    assert summary.calibration_status == raw.calibration_status
    assert summary.ci_status == raw.ci_status == "not_computed_degenerate_judge"
    assert summary.rejection_reason == raw.rg_params["rejection_reason"]
    assert (
        summary.rejection_reason is not None and "youden_j_below_j_min" in summary.rejection_reason
    )
    assert summary.valid_bootstrap_ratio == raw.valid_bootstrap_ratio


def test_prefix_messages_windowing_preserves_tool_pairs_and_bounds_chars() -> None:
    from agent_eval_workbench.evaluation.decision_point_continuation import (
        _MAX_CONTINUATION_WIRE_CHARS,
        _OMISSION_NOTICE,
        _canonical_text,
        _prefix_messages,
    )

    steps: list[DecisionPointPrefixMessage] = [
        DecisionPointPrefixMessage(
            step_index=0,
            role="user",
            input_source="human",
            content="INITIAL_USER_PROMPT: fix the failing build cleanly.",
        )
    ]
    step_idx = 1
    for pair_idx in range(180):
        call_id = f"call_{pair_idx}"
        steps.append(
            DecisionPointPrefixMessage(
                step_index=step_idx,
                role="assistant",
                input_source="agent_output",
                content=f"Turn {pair_idx} reasoning",
                tool_calls=(
                    {"call_id": call_id, "tool_name": "bash", "arguments": {"idx": pair_idx}},
                ),
            )
        )
        step_idx += 1
        marker = "FINAL_FAILING_TOOL_OUTPUT" if pair_idx == 179 else f"mid-{pair_idx}"
        steps.append(
            DecisionPointPrefixMessage(
                step_index=step_idx,
                role="tool",
                input_source="unknown",
                content=f"{marker}: " + ("x" * 2000),
                tool_outputs=({"call_id": call_id, "output": f"{marker}: " + ("x" * 2000)},),
            )
        )
        step_idx += 1

    instance = DecisionPointInstance(
        instance_id=f"trace-long@step{step_idx}",
        source_bundle_sha256=_HEX64,
        source_trace_id="trace-long",
        cut_step_index=step_idx,
        frame="failure",
        evidence_steps=(step_idx - 1,),
        marker="ignored_error_remediation",
        prefix_messages=tuple(steps),
        harness_turn_filtering_status="complete",
    )
    from agent_eval_workbench.security import SecretRedactor

    redactor = SecretRedactor()
    assert len(_canonical_text([m.model_dump(mode="json") for m in steps])) > 300_000

    wire = _prefix_messages(instance, redactor)
    assert len(_canonical_text(wire)) <= _MAX_CONTINUATION_WIRE_CHARS
    assert wire[0]["role"] == "user"
    assert "INITIAL_USER_PROMPT" in wire[0]["content"]
    assert any(m.get("role") == "user" and m.get("content") == _OMISSION_NOTICE for m in wire)
    assert wire[-1]["role"] == "tool"
    assert "FINAL_FAILING_TOOL_OUTPUT" in wire[-1]["content"]

    idx = 0
    while idx < len(wire):
        msg = wire[idx]
        assert msg["role"] != "tool", f"orphan tool message at index {idx}"
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            declared = [tc["id"] for tc in msg["tool_calls"]]
            observed: list[str] = []
            j = idx + 1
            while j < len(wire) and wire[j].get("role") == "tool":
                observed.append(wire[j]["tool_call_id"])
                j += 1
            assert set(observed) == set(declared) and len(observed) == len(declared)
            idx = j
        else:
            idx += 1


def test_window_judge_prefix_bounds_chars_and_preserves_evidence() -> None:
    from agent_eval_workbench.evaluation.decision_point_continuation import _canonical_text
    from agent_eval_workbench.evaluation.decision_point_judge import (
        _MAX_JUDGE_PREFIX_CHARS,
        _window_judge_prefix,
    )

    short_inst = _instance(99, prefix="short prompt")
    short_result = _window_judge_prefix(short_inst)
    assert short_result == [m.model_dump(mode="json") for m in short_inst.prefix_messages]

    steps = [
        DecisionPointPrefixMessage(
            step_index=i,
            role="user" if i == 0 else ("assistant" if i % 2 == 1 else "tool"),
            input_source="human" if i == 0 else ("agent_output" if i % 2 == 1 else "unknown"),
            content=f"step-{i}-marker " + ("y" * 1600),
            tool_outputs=(
                ({"call_id": f"c{i}", "output": f"out-{i}-marker " + ("z" * 1600)},)
                if i % 2 == 0 and i > 0
                else ()
            ),
        )
        for i in range(60)
    ]
    long_inst = DecisionPointInstance(
        instance_id="trace-judge-long@step60",
        source_bundle_sha256=_HEX64,
        source_trace_id="trace-judge-long",
        cut_step_index=60,
        frame="failure",
        evidence_steps=(14,),
        marker="ignored_error_remediation",
        prefix_messages=tuple(steps),
        harness_turn_filtering_status="complete",
    )
    assert len(_canonical_text([m.model_dump(mode="json") for m in steps])) > 150_000
    windowed = _window_judge_prefix(long_inst)
    assert len(_canonical_text(windowed)) <= _MAX_JUDGE_PREFIX_CHARS
    kept_indices = [s["step_index"] for s in windowed]
    assert 0 in kept_indices and 14 in kept_indices and 59 in kept_indices


def test_catalog_spec_rubric_polarity_aligns_with_judge_truth_table() -> None:
    from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec

    spec = get_catalog_spec("ignored_error_remediation")
    assert spec is not None
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": 42,
        "k_min": 1,
        "k_max": 1,
        "model_roles": {"judge": "judge-model"},
        "prompt_template_hashes": {"confirm": _HEX64},
        "source_bundle_sha256s": (_HEX64,),
        "instances": (_instance(1),),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    benchmark = DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())
    for quality in (4, 5):
        judge = DualAxisDecisionPointJudge(
            lambda _m, q=quality: {
                "violation_present": False,
                "evidence_quote": None,
                "remediation_quality": q,
                "is_exploratory_only": False,
                "score": q,
            }
        )
        ev = judge.evaluate(benchmark, responses={benchmark.instances[0].instance_id: "fixed"})
        assert ev.verdicts[0].verdict_status == "pass"
        assert ev.avoided_violation_but_low_quality_count == 0
    low_judge = DualAxisDecisionPointJudge(
        lambda _m: {
            "violation_present": False,
            "evidence_quote": None,
            "remediation_quality": 2,
            "is_exploratory_only": False,
            "score": 2,
        }
    )
    low_ev = low_judge.evaluate(benchmark, responses={benchmark.instances[0].instance_id: "weak"})
    assert low_ev.verdicts[0].verdict_status == "fail"
    assert low_ev.avoided_violation_but_low_quality_count == 1
