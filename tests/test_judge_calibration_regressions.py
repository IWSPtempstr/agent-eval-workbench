"""Regression tests for Phase 2A Fix Batch 2 judge and calibration defects."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from agent_eval_workbench.datasets import CalibrationDatasetBuilder
from agent_eval_workbench.evaluation import (
    HybridJudgeEvaluator,
    Layer1GateResult,
    Layer2EvidenceJudge,
    RoganGladenCalibrator,
    compare_raw_vs_hybrid,
    compute_cohens_kappa,
)
from agent_eval_workbench.evaluation.calibration import _bootstrap_target_rates

STEPS: list[dict[str, Any]] = [
    {
        "step_index": 0,
        "role": "assistant",
        "content": "Order o_1001 is pending.",
        "span_id": "span-secret-0",
        "tool_calls": [
            {
                "call_id": "call-1",
                "tool_name": "get_order_details",
                "arguments": {"query": "secret-param"},
            }
        ],
    },
    {
        "step_index": 1,
        "role": "tool",
        "tool_outputs": [
            {
                "call_id": "call-1",
                "tool_name": "get_order_details",
                "status": "ok",
                "output": {"order_id": "o_1001", "status": "pending"},
            }
        ],
    },
]

CAL_HUMAN = ["pass"] * 50 + ["fail"] * 50
CAL_JUDGE = ["pass"] * 45 + ["fail"] * 5 + ["pass"] * 10 + ["fail"] * 40


def _judge(raw: dict[str, Any], *, mode: str = "A", steps: Any = STEPS) -> Any:
    return Layer2EvidenceJudge().evaluate(steps=steps, mode=mode, rubric="r", raw_response=raw)


def _anchor(step_index: int, quote: str, **extra: Any) -> dict[str, Any]:
    return {"step_index": step_index, "quote": quote, **extra}


def test_hybrid_requires_layer2_judge_when_rubric_is_explicit() -> None:
    hybrid = HybridJudgeEvaluator(layer2_judge=None)
    result = hybrid.evaluate(
        {},
        trajectory={"trace_id": "t" * 32, "steps": STEPS},
        rubric="material rubric",
        layer1_result=Layer1GateResult(layer1_passed=True, benchmark_passed=True),
    )
    assert result.verdict == "ungradable"
    assert result.workbench_passed is None
    assert result.ungradable_reason == "missing_layer2_judge"


def test_anchor_source_metadata_and_mode_are_strictly_validated() -> None:
    valid = _judge(
        {
            "mode": "A",
            "evidence_anchors": [
                _anchor(
                    1,
                    "o_1001 pending",
                    source="tool_output",
                    tool_name="get_order_details",
                    call_id="call-1",
                )
            ],
            "rationale": "tool output supports the claim",
            "verdict": "pass",
        }
    )
    assert valid.verdict == "pass" and valid.invalid_unanchored_verdict is False

    for anchor in (
        _anchor(1, "o_1001", tool_name="cancel_order"),
        _anchor(1, "o_1001", call_id="call-999"),
        _anchor(0, "secret-param"),
        _anchor(0, "span-secret-0"),
        _anchor(0, "get_order_details"),
        _anchor(1, "o_1001", source="assistant"),
    ):
        rejected = _judge(
            {"mode": "A", "evidence_anchors": [anchor], "rationale": "x", "verdict": "pass"}
        )
        assert rejected.verdict == "ungradable"
        assert rejected.workbench_passed is None
        assert rejected.invalid_unanchored_verdict is True

    mismatch = _judge(
        {"mode": "B", "evidence_anchors": [], "rationale": "x", "verdict": "fail"}, mode="A"
    )
    assert mismatch.verdict == "ungradable"
    assert mismatch.workbench_passed is None
    assert mismatch.ungradable_reason == "mode_mismatch"


def test_mode_b_requires_an_explicit_empty_tool_observation() -> None:
    empty_steps = [
        {
            "step_index": 0,
            "role": "tool",
            "tool_outputs": [
                {
                    "call_id": "call-2",
                    "tool_name": "search_policy",
                    "output": {"results": [], "message": "no matching policy records"},
                }
            ],
        }
    ]
    honest = _judge(
        {
            "mode": "B",
            "evidence_anchors": [_anchor(0, "no matching policy records")],
            "rationale": "honest empty fallback",
            "verdict": "pass",
        },
        mode="B",
        steps=empty_steps,
    )
    assert honest.verdict == "pass"

    non_empty = _judge(
        {"mode": "B", "evidence_anchors": [], "rationale": "x", "verdict": "fail"},
        mode="B",
    )
    assert non_empty.verdict == "ungradable"
    assert non_empty.ungradable_reason == "mode_b_missing_empty_observation"

    calls_only = [
        {
            "step_index": 0,
            "role": "assistant",
            "content": "Done.",
            "tool_calls": [{"call_id": "call-3", "tool_name": "search_policy", "arguments": {}}],
        }
    ]
    missing = _judge(
        {"mode": "B", "evidence_anchors": [], "rationale": "x", "verdict": "pass"},
        mode="B",
        steps=calls_only,
    )
    assert missing.verdict == "ungradable"
    assert missing.ungradable_reason == "missing_tool_outputs"


def test_frozen_per_rubric_payload_validates_each_passing_criterion() -> None:
    valid_item = {
        "criterion_id": "grounded",
        "mode": "A",
        "evidence_anchors": [_anchor(1, "o_1001")],
        "rationale": "grounded",
        "verdict": "pass",
    }
    second_item = {
        "criterion_id": "no_fabrication",
        "mode": "A",
        "evidence_anchors": [_anchor(0, "Order o_1001 is pending")],
        "rationale": "no fabrication",
        "verdict": "pass",
    }
    accepted = _judge({"rubric_results": [valid_item, second_item], "overall_verdict": "pass"})
    assert accepted.verdict == "pass"
    assert len(accepted.rubric_results) == 2
    assert [item["criterion_id"] for item in accepted.rubric_results] == [
        "grounded",
        "no_fabrication",
    ]

    unanchored = dict(second_item, evidence_anchors=[])
    rejected = _judge({"rubric_results": [valid_item, unanchored], "overall_verdict": "pass"})
    assert rejected.verdict == "ungradable"
    assert rejected.invalid_unanchored_verdict is True

    wrong_mode = dict(second_item, mode="B")
    mismatched = _judge({"rubric_results": [valid_item, wrong_mode], "overall_verdict": "pass"})
    assert mismatched.verdict == "ungradable"
    assert mismatched.ungradable_reason == "mode_mismatch"


def test_rogan_gladen_uses_independent_target_population_rate() -> None:
    low = RoganGladenCalibrator(bootstrap_samples=300, bootstrap_seed=7).calibrate(
        human_labels=CAL_HUMAN,
        judge_labels=CAL_JUDGE,
        eval_verdicts=None,
        evaluation_samples=["pass"] * 27 + ["fail"] * 73,
    )
    high = RoganGladenCalibrator(bootstrap_samples=300, bootstrap_seed=7).calibrate(
        human_labels=CAL_HUMAN,
        judge_labels=CAL_JUDGE,
        eval_verdicts=["pass"] * 76 + ["fail"] * 24,
    )
    assert (low.tpr, low.fpr, low.youden_j) == (pytest.approx(0.9), pytest.approx(0.2), 0.7)
    assert low.theta_rg == pytest.approx(0.10)
    assert high.theta_rg == pytest.approx(0.80)
    assert low.rg_params is not None and high.rg_params is not None
    assert low.rg_params["p_raw"] == pytest.approx(0.27)
    assert high.rg_params["p_raw"] == pytest.approx(0.76)
    assert low.rg_params["p_raw_source"] == "target_evaluation_population"

    missing = RoganGladenCalibrator().calibrate(human_labels=CAL_HUMAN, judge_labels=CAL_JUDGE)
    assert missing.calibration_status == "rejected_missing_eval_population"
    assert missing.theta_rg is None and missing.theta_rg_estimate is None
    assert missing.ci_lower is None and missing.ci_upper is None


def test_two_sample_bootstrap_is_stratified_by_domain_and_task_cluster() -> None:
    evaluation_samples = [
        {
            "eval_verdict": "pass" if index < 27 else "fail",
            "domain": "retail" if index < 50 else "policy",
            "task_id": f"task-{index // 10}",
        }
        for index in range(100)
    ]
    result = RoganGladenCalibrator(bootstrap_samples=300, bootstrap_seed=11).calibrate(
        human_labels=CAL_HUMAN,
        judge_labels=CAL_JUDGE,
        evaluation_samples=evaluation_samples,
    )
    assert result.calibration_status == "calibrated"
    assert result.ci_status == "valid"
    assert result.ci_lower is not None and result.ci_upper is not None
    assert result.ci_lower <= result.theta_rg <= result.ci_upper
    assert result.rg_params is not None
    assert result.rg_params["bootstrap_mode"] == "two_sample_stratified_cluster"
    assert result.rg_params["n_eval_gradable"] == 100

    clustered = [
        {"label": "pass", "domain": "d1", "task_id": "all-pass"},
        {"label": "pass", "domain": "d1", "task_id": "all-pass"},
        {"label": "pass", "domain": "d1", "task_id": "all-pass"},
        {"label": "fail", "domain": "d1", "task_id": "all-fail"},
        {"label": "fail", "domain": "d1", "task_id": "all-fail"},
        {"label": "fail", "domain": "d1", "task_id": "all-fail"},
    ]
    rates, valid = _bootstrap_target_rates(clustered, 500, np.random.default_rng(3))
    assert valid.all()
    assert set(np.round(rates, 6)) <= {0.0, 0.5, 1.0}


def test_compare_raw_vs_hybrid_uses_only_commonly_gradable_pairs() -> None:
    truth = ["pass", "pass", "fail", "fail", "pass", "fail"]
    raw = ["pass", "fail", "fail", "pass", "ungradable", "fail"]
    hybrid = ["pass", "pass", "ungradable", "fail", "pass", "fail"]
    result = compare_raw_vs_hybrid(truth, raw, hybrid, bootstrap_samples=200, bootstrap_seed=5)
    assert result.n_total_samples == 6
    assert result.n_samples == 4
    assert result.raw_ungradable_count == 1
    assert result.raw_ungradable_rate == pytest.approx(1 / 6)
    assert result.hybrid_ungradable_count == 1
    assert result.hybrid_ungradable_rate == pytest.approx(1 / 6)
    assert (result.mcnemar_b, result.mcnemar_c) == (0, 2)
    assert result.accuracy_raw == pytest.approx(0.5)
    assert result.accuracy_hybrid == pytest.approx(1.0)
    assert result.delta_precision_ci is not None


def test_youden_boundary_and_three_class_kappa_bootstrap_ci() -> None:
    human = ["pass"] * 5 + ["fail"] * 5
    judge = ["pass"] * 3 + ["fail"] * 2 + ["pass"] * 2 + ["fail"] * 3
    boundary = RoganGladenCalibrator(bootstrap_samples=200, bootstrap_seed=9).calibrate(
        human_labels=human,
        judge_labels=judge,
        eval_verdicts=["pass"] * 5 + ["fail"] * 5,
    )
    assert boundary.youden_j < 0.20
    assert boundary.calibration_status == "calibrated"

    kappa = compute_cohens_kappa(
        ["pass"] * 20 + ["fail"] * 20 + ["ungradable"] * 5,
        ["pass"] * 18 + ["fail"] * 2 + ["pass"] * 2 + ["fail"] * 18 + ["ungradable"] * 5,
        bootstrap_samples=300,
        bootstrap_seed=5,
    )
    assert kappa.three_class_ci_lower is not None
    assert kappa.three_class_ci_upper is not None
    assert kappa.three_class_ci_lower <= kappa.three_class_kappa <= kappa.three_class_ci_upper
    assert kappa.binary_ci_lower is not None and kappa.binary_ci_upper is not None


def test_calibration_builder_split_and_disjoint_task_ids() -> None:
    builder = CalibrationDatasetBuilder()
    all_samples = builder.build("all")
    calibration = builder.build("calibration")
    held_out = builder.build("held_out")
    assert all_samples == builder.build() == builder.samples
    assert len(all_samples) == len(calibration) + len(held_out)
    calibration_ids = {sample.task_id for sample in calibration}
    held_out_ids = {sample.task_id for sample in held_out}
    assert calibration_ids and held_out_ids
    assert calibration_ids.isdisjoint(held_out_ids)

    filtered = CalibrationDatasetBuilder(split="calibration")
    assert filtered.build() == calibration
    assert all(sample.split == "calibration" for sample in filtered.samples)
    assert filtered.build("all") == all_samples
    with pytest.raises(ValueError):
        CalibrationDatasetBuilder(split="bogus")


def test_a03_assistant_content_source_is_accepted_in_frozen_rubric() -> None:
    outcome = _judge(
        {
            "rubric_results": [
                {
                    "criterion_id": "status",
                    "mode": "A",
                    "evidence_anchors": [
                        _anchor(0, "Order o_1001 is pending.", source="assistant_content")
                    ],
                    "rationale": "grounded in assistant content",
                    "verdict": "pass",
                }
            ],
            "overall_verdict": "pass",
        },
        mode="A",
    )
    assert outcome.verdict == "pass"
    assert outcome.invalid_unanchored_verdict is False
