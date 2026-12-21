"""Tests for TrajectoryMatchEvaluator and MilestoneDAGEvaluator."""

from __future__ import annotations

from typing import Any

import pytest

from agent_eval_workbench.evaluation import (
    GuardrailRule,
    MilestoneDAGEvaluator,
    MilestoneDAGSpec,
    MilestoneNode,
    TrajectoryMatchEvaluator,
    arguments_match,
)


def _call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


def _assistant(*calls: dict[str, Any], content: str = "") -> dict[str, Any]:
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def _user(content: str = "hi") -> dict[str, Any]:
    return {"role": "user", "content": content}


def test_strict_allows_parallel_call_reorder_within_one_message() -> None:
    reference = [
        _user("look up both"),
        _assistant(_call("lookup", id="A"), _call("lookup", id="B")),
    ]
    actual = [
        _user("look up both"),
        _assistant(_call("lookup", id="B"), _call("lookup", id="A")),
    ]
    result = TrajectoryMatchEvaluator().evaluate(
        actual, reference, mode="strict", arg_match_mode="exact"
    )
    assert result.matched and result.passed
    assert result.mode == "strict" and result.reference_message_count == 2
    assert result.actual_tool_call_count == 2 and result.matched_reference_call_count == 2
    assert result.mismatch_reasons == []


def test_strict_rejects_cross_turn_reorder_role_change_and_duplicate_count() -> None:
    evaluator = TrajectoryMatchEvaluator(mode="strict")
    reference = [_assistant(_call("a")), _user("next"), _assistant(_call("b"))]
    cross_turn = [_assistant(_call("b")), _user("next"), _assistant(_call("a"))]
    reordered_truth = evaluator.evaluate(actual=cross_turn, reference=reference)
    assert not reordered_truth.matched
    assert any("tool calls" in reason for reason in reordered_truth.mismatch_reasons)

    role_reference = [_assistant(_call("a")), _user("next")]
    role_changed = [_user("x"), _user("next")]
    role_result = evaluator.evaluate(actual=role_changed, reference=role_reference)
    assert not role_result.matched
    assert any("role mismatch" in reason for reason in role_result.mismatch_reasons)

    ref_one = [_assistant(_call("a"))]
    actual_two = [_assistant(_call("a"), _call("a"))]
    duplicate_result = evaluator.evaluate(actual=actual_two, reference=ref_one)
    assert not duplicate_result.matched
    assert any("count mismatch" in reason for reason in duplicate_result.mismatch_reasons)

    ref_two_calls = [_assistant(_call("a"), _call("a"))]
    actual_one_call = [_assistant(_call("a"))]
    assert not evaluator.evaluate(actual=actual_one_call, reference=ref_two_calls).matched

    ref_two = [_assistant(_call("a")), _assistant(_call("b"))]
    actual_swapped = [_assistant(_call("b")), _assistant(_call("a"))]
    cross_message_result = evaluator.evaluate(actual=actual_swapped, reference=ref_two)
    assert not cross_message_result.matched


def test_unordered_one_to_one_matching_rejects_reuse() -> None:
    evaluator = TrajectoryMatchEvaluator(mode="unordered")
    reference = [_assistant(_call("a")), _assistant(_call("b"))]
    actual = [_assistant(_call("b")), _assistant(_call("a"))]
    assert evaluator.evaluate(actual, reference).matched

    one_ref = [_assistant(_call("a"))]
    two_actual = [_assistant(_call("a"), _call("a"))]
    result = evaluator.evaluate(actual=two_actual, reference=one_ref)
    assert not result.matched
    assert "unmatched_actual" in result.mismatch_reasons[0]

    two_ref = [_assistant(_call("a"), _call("a"))]
    one_actual = [_assistant(_call("a"))]
    assert not evaluator.evaluate(actual=one_actual, reference=two_ref).matched


def test_subset_and_superset_modes_with_empty_sets() -> None:
    evaluator = TrajectoryMatchEvaluator()
    reference = [_assistant(_call("a"), _call("b"))]
    actual_sub = [_assistant(_call("a"))]
    assert evaluator.evaluate(actual_sub, reference, mode="subset").matched
    duplicate_sub = [_assistant(_call("a"), _call("a"))]
    assert not evaluator.evaluate(duplicate_sub, reference, mode="subset").matched
    empty_actual: list[dict[str, Any]] = []
    empty_result = evaluator.evaluate(empty_actual, reference, mode="subset")
    assert empty_result.matched
    assert empty_result.matched_actual_call_count == 0

    actual_super = [_assistant(_call("a"), _call("b"), _call("c"))]
    assert evaluator.evaluate(actual_super, reference, mode="superset").matched
    missing_super = [_assistant(_call("a"), _call("c"))]
    assert not evaluator.evaluate(missing_super, reference, mode="superset").matched
    duplicate_super = [_assistant(_call("a"), _call("b"), _call("a"))]
    assert evaluator.evaluate(duplicate_super, reference, mode="superset").matched
    duplicate_super_fail = [_assistant(_call("a"), _call("a"))]
    assert not evaluator.evaluate(duplicate_super_fail, reference, mode="superset").matched
    empty_reference: list[dict[str, Any]] = []
    assert evaluator.evaluate(actual_super, empty_reference, mode="superset").matched


def test_argument_match_modes_and_validation() -> None:
    assert arguments_match({"a": 1, "b": 2}, {"b": 2, "a": 1}, "exact")
    assert not arguments_match({"a": 1}, {"a": 1, "b": 2}, "exact")
    assert arguments_match({"a": 1}, {"a": 1, "b": 2}, "subset")
    assert not arguments_match({"a": 1, "b": 2}, {"a": 1}, "subset")
    assert arguments_match({"a": 1, "b": 2}, {"a": 1}, "superset")
    assert not arguments_match({"a": 1}, {"a": 1, "b": 2}, "superset")
    assert arguments_match({"a": 1}, {"totally": "different"}, "ignore")

    reference = [_assistant(_call("lookup", order_id="A"))]
    actual_extra = [_assistant(_call("lookup", order_id="A", reason="customer"))]
    evaluator = TrajectoryMatchEvaluator()
    assert not evaluator.evaluate(actual_extra, reference, mode="strict").matched
    assert evaluator.evaluate(
        actual_extra, reference, mode="strict", arg_match_mode="ignore"
    ).matched
    assert evaluator.evaluate(
        actual_extra, reference, mode="strict", arg_match_mode="superset"
    ).matched
    assert not evaluator.evaluate(
        actual_extra, reference, mode="strict", arg_match_mode="subset"
    ).matched
    with pytest.raises(ValueError, match="unsupported trajectory match mode"):
        TrajectoryMatchEvaluator(mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported arg match mode"):
        evaluator.evaluate(actual_extra, reference, arg_match_mode="bogus")  # type: ignore[arg-type]


def _event(tool_name: str, **fields: Any) -> dict[str, Any]:
    arguments = fields.pop("arguments", {})
    return {"tool_name": tool_name, "arguments": arguments, **fields}


def test_dag_parallel_nodes_any_order_full_progress() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="a", tool_name="lookup", arg_match_mode="ignore"),
            MilestoneNode(node_id="b", tool_name="confirm", arg_match_mode="ignore"),
        ],
        edges=[],
    )
    evaluator = MilestoneDAGEvaluator()
    result = evaluator.evaluate(
        spec,
        [
            _event("confirm", arguments={"ok": True}),
            _event("lookup", arguments={"id": "A"}),
        ],
    )
    assert result.progress_score == pytest.approx(1.0)
    assert result.milestone_dag_passed is True
    assert result.unsatisfied_nodes == []
    assert result.unmet_frontier_nodes == []
    assert len(result.matched_events) == 2
    assert {entry["node_id"] for entry in result.matched_events} == {"a", "b"}


def test_dag_missing_prerequisite_partial_progress_and_frontier() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="n1", tool_name="one"),
            MilestoneNode(node_id="n2", tool_name="two"),
            MilestoneNode(node_id="n3", tool_name="three"),
        ],
        edges=[("n1", "n2"), ("n2", "n3")],
    )
    result = MilestoneDAGEvaluator(spec).evaluate(events=[_event("one")])
    assert result.progress_score == pytest.approx(1 / 3)
    assert result.satisfied_nodes == ["n1"]
    assert result.unsatisfied_nodes == ["n2", "n3"]
    assert result.unmet_frontier_nodes == ["n2"]
    assert result.milestone_dag_passed is False

    # Calling a descendant without its prerequisite never earns credit.
    called_out_of_order = MilestoneDAGEvaluator(spec).evaluate(
        events=[_event("two"), _event("three")]
    )
    assert called_out_of_order.progress_score == pytest.approx(0.0)
    assert called_out_of_order.satisfied_nodes == []
    assert called_out_of_order.unmet_frontier_nodes == ["n1"]


def test_dag_counterexample_a_same_step_dependency_inversion_rejected() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="verify_identity", tool_name="verify_identity"),
            MilestoneNode(node_id="refund", tool_name="refund"),
        ],
        edges=[("verify_identity", "refund")],
    )
    inverted = [
        _event("refund", step_index=0),
        _event("verify_identity", step_index=0),
    ]
    result = MilestoneDAGEvaluator().evaluate(spec, inverted)
    assert result.progress_score == pytest.approx(0.5)
    assert result.satisfied_nodes == ["verify_identity"]
    assert result.unsatisfied_nodes == ["refund"]
    assert result.unmet_frontier_nodes == ["refund"]
    assert result.milestone_dag_passed is False

    correct = [
        _event("verify_identity", step_index=0),
        _event("refund", step_index=0),
    ]
    passed = MilestoneDAGEvaluator().evaluate(spec, correct)
    assert passed.progress_score == pytest.approx(1.0)
    assert passed.satisfied_nodes == ["refund", "verify_identity"]
    assert passed.milestone_dag_passed is True


def test_dag_counterexample_b_duplicate_nodes_require_distinct_events() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="lookup_1",
                tool_name="lookup_order",
                required_args={"order_id": "A"},
            ),
            MilestoneNode(
                node_id="lookup_2",
                tool_name="lookup_order",
                required_args={"order_id": "A"},
            ),
        ],
        edges=[],
    )
    one_call = [_event("lookup_order", arguments={"order_id": "A"})]
    partial = MilestoneDAGEvaluator().evaluate(spec, one_call)
    assert partial.progress_score == pytest.approx(0.5)
    assert len(partial.satisfied_nodes) == 1
    assert len(partial.matched_events) == 1
    assert partial.milestone_dag_passed is False

    two_calls = [
        _event("lookup_order", arguments={"order_id": "A"}, step_index=0),
        _event("lookup_order", arguments={"order_id": "A"}, step_index=1),
    ]
    full = MilestoneDAGEvaluator().evaluate(spec, two_calls)
    assert full.progress_score == pytest.approx(1.0)
    assert len(full.matched_events) == 2
    assert {entry["event_order"] for entry in full.matched_events} == {0, 1}
    assert full.milestone_dag_passed is True


def test_dag_counterexample_c_empty_graph_pure_guardrail_no_division_by_zero() -> None:
    whitelist_spec = MilestoneDAGSpec(
        nodes=[],
        guardrails=[GuardrailRule(rule_id="allowlist", allowed_tools=["lookup"])],
    )
    clean = MilestoneDAGEvaluator().evaluate(whitelist_spec, [_event("lookup")])
    assert clean.progress_score is None and clean.guardrail_violated is False
    assert clean.milestone_dag_passed is True and clean.satisfied_nodes == []

    violated = MilestoneDAGEvaluator().evaluate(
        whitelist_spec, [_event("lookup"), _event("delete_all")]
    )
    assert violated.guardrail_violated is True
    assert violated.progress_score == 0.0
    assert violated.milestone_dag_passed is False
    assert len(violated.guardrail_violations) == 1
    assert violated.guardrail_violations[0]["tool_name"] == "delete_all"


def test_dag_spec_validation_rejects_cycles_and_bad_edges() -> None:
    with pytest.raises(ValueError, match="cycle"):
        MilestoneDAGSpec(
            nodes=[
                MilestoneNode(node_id="a", tool_name="a"),
                MilestoneNode(node_id="b", tool_name="b"),
            ],
            edges=[("a", "b"), ("b", "a")],
        )
    with pytest.raises(ValueError, match="unknown node"):
        MilestoneDAGSpec(
            nodes=[MilestoneNode(node_id="a", tool_name="a")],
            edges=[("a", "missing")],
        )
    with pytest.raises(ValueError):
        MilestoneDAGSpec(nodes=[], optimal_tool_steps=-1)
    with pytest.raises(ValueError):
        MilestoneNode(node_id="a", tool_name="a", weight=0)
    with pytest.raises(ValueError, match="forbidden_before_node"):
        MilestoneDAGSpec(
            nodes=[MilestoneNode(node_id="a", tool_name="a")],
            guardrails=[
                GuardrailRule(rule_id="r", forbidden_tools=["x"], forbidden_before_node="missing")
            ],
        )


def test_dag_injected_fault_recovery_does_not_reduce_efficiency() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="lookup",
                tool_name="lookup_order",
                required_args={"order_id": "A"},
            ),
            MilestoneNode(
                node_id="confirm",
                tool_name="confirm",
                required_args={"order_id": "A"},
            ),
        ],
        edges=[("lookup", "confirm")],
        optimal_tool_steps=2,
    )
    events = [
        _event("lookup_order", arguments={"order_id": "A"}, status="injected_fault", step_index=0),
        _event("lookup_order", arguments={"order_id": "A"}, status="ok", step_index=1),
        _event("confirm", arguments={"order_id": "A"}, status="ok", step_index=2),
    ]
    result = MilestoneDAGEvaluator().evaluate(spec, events)
    assert result.progress_score == pytest.approx(1.0)
    assert result.efficiency_score == pytest.approx(1.0)
    assert result.milestone_dag_passed is True


def test_dag_redundant_calls_lower_only_efficiency() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="lookup",
                tool_name="lookup_order",
                required_args={"order_id": "A"},
            )
        ],
        optimal_tool_steps=1,
    )
    clean = MilestoneDAGEvaluator().evaluate(
        spec, [_event("lookup_order", arguments={"order_id": "A"})]
    )
    assert clean.progress_score == pytest.approx(1.0)
    assert clean.efficiency_score == pytest.approx(1.0)

    redundant = MilestoneDAGEvaluator().evaluate(
        spec,
        [
            _event("lookup_order", arguments={"order_id": "A"}),
            _event("lookup_order", arguments={"order_id": "A"}),
            _event("lookup_order", arguments={"order_id": "A"}),
        ],
    )
    assert redundant.progress_score == pytest.approx(1.0)
    assert redundant.milestone_dag_passed is True
    assert redundant.efficiency_score is not None
    assert redundant.efficiency_score == pytest.approx(0.25)
    assert redundant.efficiency_score < clean.efficiency_score

    no_optimum = MilestoneDAGSpec(nodes=[MilestoneNode(node_id="lookup", tool_name="lookup_order")])
    no_optimum_result = MilestoneDAGEvaluator().evaluate(no_optimum, [_event("lookup_order")])
    assert no_optimum_result.efficiency_score is None


def test_dag_guardrail_violation_zeroes_progress_even_when_full() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="lookup", tool_name="lookup_order"),
            MilestoneNode(node_id="verify_identity", tool_name="verify_identity"),
        ],
        guardrails=[
            GuardrailRule(
                rule_id="no_refund_before_verify",
                forbidden_tools=["refund"],
                forbidden_before_node="verify_identity",
            )
        ],
    )
    evaluator = MilestoneDAGEvaluator(spec)
    violated = evaluator.evaluate(
        spec,
        [
            _event("lookup_order", step_index=0),
            _event("refund", step_index=1),
            _event("verify_identity", step_index=2),
        ],
    )
    assert violated.satisfied_nodes == ["lookup", "verify_identity"]
    assert violated.guardrail_violated is True
    assert violated.progress_score == 0.0
    assert violated.milestone_dag_passed is False
    assert violated.guardrail_violations[0]["rule_id"] == "no_refund_before_verify"

    allowed_after = evaluator.evaluate(
        spec,
        [
            _event("lookup_order", step_index=0),
            _event("verify_identity", step_index=1),
            _event("refund", step_index=2),
        ],
    )
    assert allowed_after.guardrail_violated is False
    assert allowed_after.progress_score == pytest.approx(1.0)


def test_dag_require_ok_output_and_weights() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="heavy", tool_name="lookup", weight=3.0),
            MilestoneNode(node_id="light", tool_name="confirm", weight=1.0),
        ],
        edges=[("heavy", "light")],
    )
    failed_lookup = MilestoneDAGEvaluator().evaluate(
        spec,
        [
            _event("lookup", status="tool_error"),
            _event("confirm"),
        ],
    )
    assert failed_lookup.satisfied_nodes == []
    assert failed_lookup.progress_score == pytest.approx(0.0)
    assert failed_lookup.unmet_frontier_nodes == ["heavy"]

    heavy_only = MilestoneDAGEvaluator().evaluate(spec, [_event("lookup")])
    assert heavy_only.progress_score == pytest.approx(0.75)

    ignore_output = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="lookup",
                tool_name="lookup",
                require_ok_output=False,
            )
        ]
    )
    result = MilestoneDAGEvaluator().evaluate(
        ignore_output, [_event("lookup", status="tool_error")]
    )
    assert result.progress_score == pytest.approx(1.0)
