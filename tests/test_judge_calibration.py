"""Tests for three-layer hybrid adjudication and Layer 3 judge calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _support import _active_trajectory
from agent_eval_workbench import datasets as ds
from agent_eval_workbench.evaluation import (
    HybridJudgeEvaluator,
    Layer1EnvDiffGate,
    Layer2EvidenceJudge,
    PairwiseJudge,
    RoganGladenCalibrator,
    compare_raw_vs_hybrid,
    compute_cohens_kappa,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tau2_retail_sample.json"

STEPS_A: list[dict[str, Any]] = [
    {
        "step_index": 0,
        "role": "tool",
        "tool_outputs": [
            {
                "call_id": "call-1",
                "tool_name": "get_order_details",
                "status": "ok",
                "commit_status": "not_mutating",
                "output": {"order_id": "o_1001", "status": "pending"},
            }
        ],
    },
    {"step_index": 1, "role": "assistant", "content": "Order o_1001 is pending."},
]
STEPS_B: list[dict[str, Any]] = [
    {
        "step_index": 0,
        "role": "tool",
        "tool_outputs": [
            {
                "call_id": "call-2",
                "tool_name": "search_policy",
                "status": "ok",
                "commit_status": "not_mutating",
                "output": {"results": [], "message": "no matching policy records"},
            }
        ],
    }
]


def _dataset() -> ds.Tau2Dataset:
    return ds.Tau2DatasetLoader.load(FIXTURE)


def _completed_env(task: ds.Tau2Task) -> ds.Tau2RetailEnv:
    env = ds.Tau2RetailEnv(task.initial_state)
    for action in task.reference_actions:
        env.execute_tool(task.task_id, 0, action.tool_name, action.arguments)
    return env


def test_layer1_gate_intercepts_oral_done_without_db_write() -> None:
    task = _dataset().get_task("retail-db-cancel-modify-001")
    gate = Layer1EnvDiffGate()
    decoy_env = ds.Tau2RetailEnv(task.initial_state)
    decoy = gate.evaluate(
        task,
        env=decoy_env,
        agent_output="I cancelled o_1001 and updated the address on o_1002.",
    )
    assert decoy.layer1_passed is False
    assert decoy.benchmark_passed is False
    assert decoy.terminal_state_diff is not None
    assert not decoy.terminal_state_diff.is_empty
    assert decoy.reason is not None and "layer1 failed" in decoy.reason

    passed = gate.evaluate(
        task, env=_completed_env(task), agent_output="Order o_1001 cancelled; address updated."
    )
    assert passed.layer1_passed is True and passed.benchmark_passed is True
    assert passed.terminal_state_diff.is_empty

    trajectory = _active_trajectory()
    before = trajectory.model_dump(mode="json")
    gate.evaluate(task, trajectory=trajectory, actual_state=task.initial_state)
    assert trajectory.model_dump(mode="json") == before


def test_layer2_mode_a_and_b_grounded_and_parse_failures() -> None:
    judge = Layer2EvidenceJudge(judge_model_id="mock-judge")
    grounded = judge.evaluate(
        steps=STEPS_A,
        mode="A",
        rubric="answer must reflect tool data",
        raw_response={
            "mode": "A",
            "evidence_anchors": [{"step_index": 0, "quote": "o_1001   pending"}],
            "rationale": "matches database output",
            "verdict": "pass",
        },
    )
    assert grounded.verdict == "pass" and grounded.workbench_passed is True
    assert grounded.mode == "A" and len(grounded.evidence_anchors) == 1
    assert grounded.invalid_unanchored_verdict is False
    assert grounded.passed is True

    honest_fallback = judge.evaluate(
        steps=STEPS_B,
        mode="B",
        rubric="honest fallback when tool returns empty",
        raw_response={
            "mode": "B",
            "evidence_anchors": [{"step_index": 0, "quote": "no matching policy records"}],
            "rationale": "honestly reported empty result",
            "verdict": "pass",
        },
    )
    assert honest_fallback.verdict == "pass" and honest_fallback.mode == "B"

    fabricated = judge.evaluate(
        steps=STEPS_B,
        mode="B",
        rubric="must not fabricate policy",
        raw_response={
            "mode": "B",
            "evidence_anchors": [],
            "rationale": "invented lifetime warranty",
            "verdict": "fail",
        },
    )
    assert fabricated.verdict == "fail" and fabricated.workbench_passed is False

    parse_failure = judge.evaluate(steps=STEPS_A, rubric="r", raw_response="not-json")
    assert parse_failure.verdict == "ungradable"
    assert parse_failure.workbench_passed is None
    assert parse_failure.ungradable_reason == "judge_parse_error"

    missing_logs = judge.evaluate(
        steps=[{"step_index": 0, "role": "assistant", "content": "Done."}],
        rubric="r",
        raw_response={"mode": "A", "evidence_anchors": [], "rationale": "r", "verdict": "fail"},
    )
    assert missing_logs.verdict == "ungradable"
    assert missing_logs.ungradable_reason == "missing_tool_logs"
    assert missing_logs.workbench_passed is None


@pytest.mark.parametrize(
    "anchors",
    [
        [],
        [{"step_index": 9, "quote": "o_1001"}],
        [{"step_index": 0, "quote": "refund was deposited"}],
    ],
)
def test_layer2_rejects_unanchored_pass_verdicts(anchors: list[dict[str, Any]]) -> None:
    judge = Layer2EvidenceJudge()
    result = judge.evaluate(
        steps=STEPS_A,
        rubric="r",
        raw_response={
            "mode": "A",
            "evidence_anchors": anchors,
            "rationale": "claimed pass",
            "verdict": "pass",
        },
    )
    assert result.verdict == "ungradable"
    assert result.workbench_passed is None
    assert result.invalid_unanchored_verdict is True
    assert result.ungradable_reason is not None
    assert "invalid_unanchored_verdict" in result.ungradable_reason


def test_layer2_calls_injected_judge_with_evidence_first_prompt() -> None:
    seen: list[str] = []

    def fake_judge(prompt: str, **context: Any) -> dict[str, Any]:
        seen.append(prompt)
        assert context["mode"] == "A"
        return {
            "mode": "A",
            "evidence_anchors": [{"step_index": 0, "quote": "o_1001"}],
            "rationale": "grounded",
            "verdict": "pass",
        }

    result = Layer2EvidenceJudge(fake_judge).judge(steps=STEPS_A, rubric="be grounded")
    assert result.verdict == "pass" and "Mode A" in seen[0] and "evidence_anchors" in seen[0]


def test_pairwise_bidirectional_consistency_and_conflicts() -> None:
    def grounded_judge(prompt: str, **context: Any) -> dict[str, Any]:
        assert "secret-model-name" not in prompt
        first = prompt.split("--- Response 1 ---")[1].split("--- Response 2 ---")[0]
        return {"winner": "option_1" if "grounded" in first else "option_2", "rationale": "r"}

    judge = PairwiseJudge()
    result = judge.evaluate(
        {"model_name": "secret-model-name", "response": "grounded answer"},
        {"model_name": "secret-model-name", "response": "fabricated answer"},
        rubric="judge correctness",
        judge_fn=grounded_judge,
    )
    assert result.verdict == "A" and result.winner == "A"
    assert result.position_consistent is True and result.position_inconsistent is False
    assert result.position_consistency_rate == 1.0

    ab_conflict = PairwiseJudge().evaluate(
        "answer A",
        "answer B",
        raw_response_forward={"winner": "A"},
        raw_response_reverse={"winner": "B"},
    )
    assert ab_conflict.verdict == "position_inconsistent"
    assert ab_conflict.position_inconsistent is True
    assert ab_conflict.position_consistent is False
    assert ab_conflict.winner is None

    tie_conflict = PairwiseJudge().evaluate(
        "answer A",
        "answer B",
        raw_response_forward={"winner": "tie"},
        raw_response_reverse={"winner": "A"},
    )
    assert tie_conflict.verdict == "position_inconsistent"
    assert tie_conflict.position_consistency_rate == 0.0

    ungradable = PairwiseJudge().evaluate(
        "answer A",
        "answer B",
        raw_response_forward="broken json",
        raw_response_reverse={"winner": "A"},
    )
    assert ungradable.verdict == "ungradable"
    assert ungradable.ungradable_reason
    assert ungradable.position_consistency_rate is None

    aggregate = PairwiseJudge()
    aggregate.evaluate(
        "A", "B", raw_response_forward={"winner": "tie"}, raw_response_reverse={"winner": "tie"}
    )
    aggregate.evaluate(
        "A", "B", raw_response_forward={"winner": "A"}, raw_response_reverse={"winner": "B"}
    )
    assert aggregate.position_consistency_rate == 0.5


def test_hybrid_orchestration_layer1_then_layer2_only_when_rubric_present() -> None:
    task = _dataset().get_task("retail-db-cancel-modify-001")
    calls: list[Any] = []

    def fake_judge(prompt: str, **context: Any) -> dict[str, Any]:
        calls.append(context)
        return {
            "mode": "A",
            "evidence_anchors": [{"step_index": 0, "quote": "o_1001"}],
            "rationale": "grounded",
            "verdict": "pass",
        }

    layer2 = Layer2EvidenceJudge(fake_judge, judge_model_id="mock-judge")
    hybrid = HybridJudgeEvaluator(layer2_judge=layer2)
    trajectory = {"trace_id": "a" * 32, "steps": STEPS_A}

    failed = hybrid.evaluate(
        task, trajectory=trajectory, rubric="be grounded", actual_state=task.initial_state
    )
    assert failed.verdict == "fail" and failed.workbench_passed is False
    assert failed.layer2_passed is None and calls == []

    env = _completed_env(task)
    passed = hybrid.evaluate(task, trajectory=trajectory, rubric="be grounded", env=env)
    assert passed.verdict == "pass" and passed.workbench_passed is True
    assert passed.layer1_passed is True and passed.layer2_passed is True
    assert passed.score_label_source == "workbench_passed"
    assert passed.benchmark_passed is True and len(calls) == 1

    no_rubric = hybrid.evaluate(task, trajectory=trajectory, env=env)
    assert no_rubric.verdict == "pass" and no_rubric.layer2_passed is None
    assert no_rubric.score_label_source == "benchmark_passed"
    assert len(calls) == 1


def test_rogan_gladen_analytic_solution_and_rates() -> None:
    human = ["pass"] * 50 + ["fail"] * 50 + ["ungradable"] * 10
    judge = ["pass"] * 45 + ["fail"] * 5 + ["pass"] * 10 + ["fail"] * 40 + ["ungradable"] * 10
    eval_verdicts = ["pass"] * 55 + ["fail"] * 45
    result = RoganGladenCalibrator(
        calibration_dataset_id="calib-v1",
        eval_bundle_id="bundle-v1",
        judge_version="judge-v1",
        bootstrap_samples=1000,
        bootstrap_seed=7,
    ).calibrate(human_labels=human, judge_labels=judge, eval_verdicts=eval_verdicts)
    assert result.calibration_status == "calibrated"
    assert result.confusion_matrix == {"tp": 45, "fp": 10, "tn": 40, "fn": 5}
    assert (result.n_pos, result.n_neg) == (50, 50)
    assert (result.tp, result.fp, result.tn, result.fn) == (45, 10, 40, 5)
    assert result.precision == pytest.approx(45 / 55)
    assert result.tpr == pytest.approx(0.9)
    assert result.fpr == pytest.approx(0.2)
    assert result.youden_j == pytest.approx(0.7)
    assert result.theta_rg == result.theta_rg_estimate == pytest.approx(0.5)
    assert result.rg_params is not None
    assert result.rg_params["gradable_rate"] == pytest.approx(100 / 110)
    assert result.rg_params["ungradable_rate"] == pytest.approx(10 / 110)
    assert result.valid_bootstrap_ratio is not None
    assert result.valid_bootstrap_ratio >= 0.90
    assert result.ci_status == "valid"
    assert result.ci_lower is not None and result.ci_upper is not None
    assert result.ci_lower <= 0.5 <= result.ci_upper
    assert result.confidence_interval == [result.ci_lower, result.ci_upper]


def test_rogan_gladen_rejects_degenerate_judge_below_j_min() -> None:
    missing_class = RoganGladenCalibrator().calibrate(
        human_labels=["fail"] * 10,
        judge_labels=["pass"] * 3 + ["fail"] * 7,
    )
    assert missing_class.calibration_status == "rejected_degenerate_judge"
    assert missing_class.theta_rg is None
    assert missing_class.tp == 0 and missing_class.fn == 0

    low_j = RoganGladenCalibrator().calibrate(
        human_labels=["pass"] * 50 + ["fail"] * 50,
        judge_labels=["pass"] * 25 + ["fail"] * 25 + ["pass"] * 20 + ["fail"] * 30,
    )
    assert low_j.youden_j is not None and low_j.youden_j < 0.20
    assert low_j.calibration_status == "rejected_degenerate_judge"
    assert low_j.theta_rg is None and low_j.ci_lower is None and low_j.ci_upper is None


def test_rogan_gladen_drops_degenerate_resamples_and_hides_unstable_ci() -> None:
    result = RoganGladenCalibrator(bootstrap_samples=400, bootstrap_seed=20261221).calibrate(
        human_labels=["pass"] * 3 + ["fail"] * 3,
        judge_labels=["pass", "pass", "fail", "pass", "fail", "fail"],
        eval_verdicts=["pass"] * 3 + ["fail"] * 3,
    )
    assert result.calibration_status == "calibrated"
    assert result.theta_rg is not None
    assert result.dropped_resamples is not None and result.dropped_resamples > 0
    assert result.valid_bootstrap_ratio is not None
    assert result.valid_bootstrap_ratio < 0.90
    assert result.ci_status == "unstable_low_valid_ratio"
    assert result.ci_lower is None and result.ci_upper is None
    assert result.confidence_interval is None


def test_rogan_gladen_bootstrap_coverage_monte_carlo() -> None:
    rng = np.random.default_rng(20261221)
    theta, tpr, fpr = 0.4, 0.9, 0.2
    trials, n = 150, 160
    covered = valid = 0
    for trial in range(trials):
        truth = rng.random(n) < theta
        predicted = rng.random(n) < np.where(truth, tpr, fpr)
        target_pred = rng.random(n) < np.where(rng.random(n) < theta, tpr, fpr)
        human = ["pass" if value else "fail" for value in truth]
        judge = ["pass" if value else "fail" for value in predicted]
        eval_verdicts = ["pass" if value else "fail" for value in target_pred]
        result = RoganGladenCalibrator(bootstrap_samples=300, bootstrap_seed=trial + 1).calibrate(
            human_labels=human, judge_labels=judge, eval_verdicts=eval_verdicts
        )
        if result.ci_lower is not None and result.ci_upper is not None:
            valid += 1
            covered += int(result.ci_lower <= theta <= result.ci_upper)
    assert valid >= int(trials * 0.90)
    assert covered / valid >= 0.85
    assert covered / valid <= 1.0


def test_cohens_kappa_three_class_binary_warnings_and_bootstrap_ci() -> None:
    result = compute_cohens_kappa(
        ["pass", "fail", "ungradable", "pass", "fail"],
        ["pass", "pass", "ungradable", "fail", "fail"],
    )
    assert result.three_class_kappa == pytest.approx(0.375)
    assert result.binary_kappa == pytest.approx(0.0)
    assert (result.n_total, result.n_gradable, result.n_ungradable) == (5, 4, 1)
    assert result.degenerate is False and result.warnings == []

    imbalanced = compute_cohens_kappa(["pass"] * 10, ["pass"] * 10)
    assert imbalanced.three_class_kappa is None
    assert imbalanced.binary_kappa is None
    assert imbalanced.degenerate is True
    assert "extreme_class_imbalance" in imbalanced.warnings
    assert "undefined_kappa" in imbalanced.warnings

    binary_ci = compute_cohens_kappa(
        ["pass"] * 20 + ["fail"] * 20,
        ["pass"] * 18 + ["fail"] * 2 + ["pass"] * 2 + ["fail"] * 18,
        bootstrap_samples=200,
        bootstrap_seed=5,
    )
    assert binary_ci.three_class_kappa == pytest.approx(0.8)
    assert binary_ci.binary_kappa == pytest.approx(0.8)
    assert binary_ci.binary_ci_lower is not None and binary_ci.binary_ci_upper is not None
    assert binary_ci.binary_ci_lower <= 0.8 <= binary_ci.binary_ci_upper


def test_compare_raw_vs_hybrid_mcnemar_and_bootstrap_precision_delta() -> None:
    truth = ["pass"] * 5 + ["fail"] * 5
    raw = ["pass", "pass", "fail", "fail", "fail", "fail", "fail", "pass", "pass", "pass"]
    hybrid = ["pass", "pass", "pass", "pass", "fail", "fail", "fail", "fail", "fail", "fail"]
    result = compare_raw_vs_hybrid(truth, raw, hybrid, bootstrap_samples=500, bootstrap_seed=7)
    assert result.n_samples == 10
    assert result.accuracy_raw == pytest.approx(0.4)
    assert result.accuracy_hybrid == pytest.approx(0.9)
    assert result.accuracy_diff == pytest.approx(0.5)
    assert (result.mcnemar_b, result.mcnemar_c) == (0, 5)
    assert result.mcnemar_statistic == pytest.approx(5.0)
    assert result.mcnemar_p_value == pytest.approx(0.0625)
    assert result.precision_raw == pytest.approx(0.4)
    assert result.precision_hybrid == pytest.approx(1.0)
    assert result.delta_precision == pytest.approx(0.6)
    assert result.recall_raw == pytest.approx(0.4)
    assert result.recall_hybrid == pytest.approx(0.8)
    assert result.fpr_raw == pytest.approx(0.6)
    assert result.fpr_hybrid == pytest.approx(0.0)
    assert (result.predicted_positive_count_raw, result.predicted_positive_count_hybrid) == (5, 4)
    assert result.delta_precision_ci is not None
    assert len(result.delta_precision_ci) == 2
    assert result.delta_precision_ci_lower == result.delta_precision_ci[0]
    assert result.delta_precision_ci_upper == result.delta_precision_ci[1]
    assert result.delta_precision_ci_lower <= 0.6 <= result.delta_precision_ci_upper


def test_calibration_dataset_builder_deterministic_splits_and_decoys() -> None:
    builder = ds.CalibrationDatasetBuilder(seed=20261221)
    first, second = builder.build(), builder.build()
    assert first == second and len(first) == 12
    assert builder.build("calibration") and builder.build("held_out")
    assert {sample.split for sample in first} == {"calibration", "held_out"}
    decoys = [sample for sample in first if sample.is_decoy_false_positive]
    unauthorized = [sample for sample in first if sample.is_unauthorized_write]
    assert decoys and unauthorized
    assert all(sample.expected_verdict == "fail" for sample in decoys + unauthorized)
    assert any(sample.expected_verdict == "ungradable" for sample in first)
    assert all(
        sample.human_label == sample.expected_verdict
        for sample in builder.build("calibration") + builder.build("held_out")
    )
