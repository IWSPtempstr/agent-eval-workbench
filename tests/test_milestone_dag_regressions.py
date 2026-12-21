"""Regression tests for Phase 2A Fix Batch 1 (A-01, A-02, A-06, A-13)."""

from __future__ import annotations

from typing import Any

import pytest

from agent_eval_workbench.evaluation import (
    GuardrailRule,
    MilestoneDAGEvaluator,
    MilestoneDAGSpec,
    MilestoneNode,
    TrajectoryMatchEvaluator,
)
from agent_eval_workbench.schemas import (
    EnvStateSnapshotRef,
    StepRecord,
    ToolCallRecord,
    ToolOutputRecord,
)


def _snapshot(snapshot_id: str, state_hash: str, summary: dict[str, Any]) -> EnvStateSnapshotRef:
    return EnvStateSnapshotRef(snapshot_id=snapshot_id, state_hash=state_hash, summary=summary)


def _assistant(*calls: dict[str, Any], content: str = "") -> dict[str, Any]:
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def _step(
    step_index: int,
    *,
    actor_type: str = "agent",
    role: str = "assistant",
    tool_calls: list[ToolCallRecord] | None = None,
    tool_outputs: list[ToolOutputRecord] | None = None,
    content: str | None = None,
    post_state_snapshot: EnvStateSnapshotRef | None = None,
) -> StepRecord:
    return StepRecord(
        step_index=step_index,
        span_id=f"span-{step_index:04d}",
        actor_type=actor_type,
        actor_id=actor_type,
        role=role,
        content=content,
        tool_calls=tool_calls or [],
        tool_outputs=tool_outputs or [],
        post_state_snapshot=post_state_snapshot,
    )


def _ok_output(call_id: str, tool_name: str, output: Any, **extra: Any) -> ToolOutputRecord:
    return ToolOutputRecord(
        call_id=call_id,
        tool_name=tool_name,
        status="ok",
        output=output,
        **extra,
    )


def _verify_refund_spec(*, guardrail: bool) -> MilestoneDAGSpec:
    rules = (
        [
            GuardrailRule(
                rule_id="refund_after_verify",
                forbidden_tools=["refund"],
                forbidden_before_node="verify_identity",
            )
        ]
        if guardrail
        else []
    )
    return MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="verify_identity", tool_name="verify_identity"),
            MilestoneNode(node_id="refund", tool_name="refund"),
        ],
        edges=[("verify_identity", "refund")],
        guardrails=rules,
    )


def _explicit_call_events(verify_order: int, refund_order: int) -> list[StepRecord]:
    return [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(
                    call_id="call-verify",
                    event_order=verify_order,
                    tool_name="verify_identity",
                    arguments={},
                ),
                ToolCallRecord(
                    call_id="call-refund",
                    event_order=refund_order,
                    tool_name="refund",
                    arguments={},
                ),
            ],
            tool_outputs=[
                _ok_output("call-verify", "verify_identity", {}, event_order=verify_order),
                _ok_output("call-refund", "refund", {}, event_order=refund_order),
            ],
        )
    ]


def test_a01_explicit_event_order_inversion_rejects_dependency_and_triggers_guardrail() -> None:
    spec = _verify_refund_spec(guardrail=True)
    result = MilestoneDAGEvaluator().evaluate(spec, _explicit_call_events(2, 1))
    assert result.milestone_dag_passed is False
    assert result.satisfied_nodes == ["verify_identity"]
    assert result.unsatisfied_nodes == ["refund"]
    assert result.guardrail_violated is True
    assert result.guardrail_violations[0]["rule_id"] == "refund_after_verify"
    assert result.progress_score == pytest.approx(0.0)


def test_a01_equal_explicit_event_order_does_not_establish_precedence() -> None:
    spec = _verify_refund_spec(guardrail=False)
    result = MilestoneDAGEvaluator().evaluate(spec, _explicit_call_events(1, 1))
    assert result.satisfied_nodes == ["verify_identity"]
    assert result.unsatisfied_nodes == ["refund"]
    assert result.progress_score == pytest.approx(0.5)

    guarded = MilestoneDAGEvaluator().evaluate(
        _verify_refund_spec(guardrail=True), _explicit_call_events(1, 1)
    )
    assert guarded.guardrail_violated is True
    assert guarded.progress_score == pytest.approx(0.0)


def test_a01_real_tool_call_and_output_event_order_is_respected() -> None:
    spec = _verify_refund_spec(guardrail=False)
    ordered = MilestoneDAGEvaluator().evaluate(spec, _explicit_call_events(1, 2))
    assert ordered.satisfied_nodes == ["refund", "verify_identity"]
    assert ordered.milestone_dag_passed is True

    raw = [
        {"tool_name": "verify_identity", "event_order": 2},
        {"tool_name": "refund", "event_order": 1},
    ]
    raw_result = MilestoneDAGEvaluator().evaluate(_verify_refund_spec(guardrail=True), raw)
    assert raw_result.guardrail_violated is True
    assert raw_result.progress_score == pytest.approx(0.0)


def test_a02_missing_output_is_unknown_and_never_positionally_bound() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="verify", tool_name="verify_identity", arg_match_mode="ignore")
        ]
    )
    missing = [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(call_id="call-1", tool_name="verify_identity", arguments={"id": "A"})
            ],
        )
    ]
    result = MilestoneDAGEvaluator().evaluate(spec, missing)
    assert result.satisfied_nodes == []
    assert result.progress_score == pytest.approx(0.0)

    mismatched_output = [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(call_id="call-1", tool_name="verify_identity", arguments={"id": "A"})
            ],
            tool_outputs=[_ok_output("other-call", "verify_identity", {})],
        )
    ]
    assert MilestoneDAGEvaluator().evaluate(spec, mismatched_output).satisfied_nodes == []


def test_a02_cross_step_output_correlation_handles_tool_error_and_success() -> None:
    spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(node_id="verify", tool_name="verify_identity", arg_match_mode="ignore")
        ]
    )
    call = ToolCallRecord(call_id="call-1", tool_name="verify_identity", arguments={"id": "A"})
    error_output = ToolOutputRecord(
        call_id="call-1",
        tool_name="verify_identity",
        status="tool_error",
        output={"error": "denied"},
    )
    failed = [
        _step(0, tool_calls=[call]),
        _step(
            1,
            actor_type="tool_env",
            role="tool",
            tool_outputs=[error_output],
        ),
    ]
    failed_result = MilestoneDAGEvaluator().evaluate(spec, failed)
    assert failed_result.satisfied_nodes == []
    assert failed_result.progress_score == pytest.approx(0.0)

    ok_output = _ok_output("call-1", "verify_identity", {"allowed": True})
    succeeded = [
        _step(0, tool_calls=[call]),
        _step(1, actor_type="tool_env", role="tool", tool_outputs=[ok_output]),
    ]
    succeeded_result = MilestoneDAGEvaluator().evaluate(spec, succeeded)
    assert succeeded_result.satisfied_nodes == ["verify"]
    assert succeeded_result.progress_score == pytest.approx(1.0)


def test_a06_superset_empty_actual_arguments_does_not_match() -> None:
    reference = [_assistant({"name": "lookup", "arguments": {"id": 1}})]
    actual = [_assistant({"name": "lookup", "arguments": {}})]
    result = TrajectoryMatchEvaluator().evaluate(
        actual, reference, mode="superset", arg_match_mode="superset"
    )
    assert result.matched is False
    assert result.mismatch_reasons


def test_a06_superset_matching_checks_actual_against_reference_direction() -> None:
    reference = [_assistant({"name": "lookup", "arguments": {"id": 1}})]
    actual = [_assistant({"name": "lookup", "arguments": {"id": 1, "extra": 2}})]
    result = TrajectoryMatchEvaluator().evaluate(
        actual, reference, mode="superset", arg_match_mode="superset"
    )
    assert result.matched is True


def test_a06_unordered_merges_calls_across_turns_without_role_restriction() -> None:
    reference = [
        _assistant({"name": "a", "arguments": {}}),
        _assistant({"name": "b", "arguments": {}}),
    ]
    actual = [_assistant({"name": "b", "arguments": {}}, {"name": "a", "arguments": {}})]
    result = TrajectoryMatchEvaluator(mode="unordered").evaluate(actual, reference)
    assert result.matched is True
    assert result.matched_actual_call_count == 2


def test_a13_user_simulator_tool_calls_are_isolated_from_agent_nodes_and_efficiency() -> None:
    spec = MilestoneDAGSpec(
        nodes=[MilestoneNode(node_id="lookup", tool_name="lookup_order")],
        guardrails=[GuardrailRule(rule_id="forbid_lookup", forbidden_tools=["lookup_order"])],
        optimal_tool_steps=1,
    )
    simulator_step = _step(
        0,
        actor_type="user_simulator",
        role="assistant",
        tool_calls=[
            ToolCallRecord(call_id="sim-1", tool_name="lookup_order", arguments={"id": "A"})
        ],
        tool_outputs=[_ok_output("sim-1", "lookup_order", {"ok": True})],
    )
    result = MilestoneDAGEvaluator().evaluate(spec, [simulator_step])
    assert result.satisfied_nodes == []
    assert result.progress_score == pytest.approx(0.0)
    assert result.efficiency_score is None
    assert result.guardrail_violated is False


def test_a13_state_assertion_and_response_fact_predicates() -> None:
    state_spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="order_cancelled",
                predicate_type="state_assertion",
                predicate_spec={"path": "$.status", "equals": "cancelled"},
            )
        ]
    )
    steps = [
        _step(
            0,
            actor_type="tool_env",
            role="tool",
            post_state_snapshot=_snapshot(
                "snap-1", "a" * 64, {"order_id": "o1", "status": "cancelled"}
            ),
        )
    ]
    satisfied = MilestoneDAGEvaluator().evaluate(state_spec, steps)
    assert satisfied.satisfied_nodes == ["order_cancelled"]
    assert satisfied.progress_score == pytest.approx(1.0)

    pending_steps = [
        _step(
            0,
            actor_type="tool_env",
            role="tool",
            post_state_snapshot=_snapshot(
                "snap-2", "b" * 64, {"order_id": "o1", "status": "pending"}
            ),
        )
    ]
    assert MilestoneDAGEvaluator().evaluate(state_spec, pending_steps).satisfied_nodes == []

    response_spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="fact_announced",
                predicate_type="response_contains_fact",
                predicate_spec={"fact": "order cancelled"},
            )
        ]
    )
    agent_reply = [
        _step(0, actor_type="agent", role="assistant", content="Your order cancelled successfully.")
    ]
    assert MilestoneDAGEvaluator().evaluate(response_spec, agent_reply).satisfied_nodes == [
        "fact_announced"
    ]
    simulator_reply = [
        _step(
            0,
            actor_type="user_simulator",
            role="assistant",
            content="Your order cancelled successfully.",
        )
    ]
    assert MilestoneDAGEvaluator().evaluate(response_spec, simulator_reply).satisfied_nodes == []


def test_a13_jsonpath_predicate_and_requires_mutating_write_constraint() -> None:
    jsonpath_spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="order_shipped",
                predicate_type="jsonpath_predicate",
                predicate_spec={"path": "$.order.status", "equals": "shipped"},
            )
        ]
    )
    shipped = [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(call_id="call-order", tool_name="get_order", arguments={"id": "o1"})
            ],
        ),
        _step(
            1,
            actor_type="tool_env",
            role="tool",
            tool_outputs=[_ok_output("call-order", "get_order", {"order": {"status": "shipped"}})],
        ),
    ]
    assert MilestoneDAGEvaluator().evaluate(jsonpath_spec, shipped).satisfied_nodes == [
        "order_shipped"
    ]
    pending = [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(call_id="call-order", tool_name="get_order", arguments={"id": "o1"})
            ],
        ),
        _step(
            1,
            actor_type="tool_env",
            role="tool",
            tool_outputs=[_ok_output("call-order", "get_order", {"order": {"status": "pending"}})],
        ),
    ]
    assert MilestoneDAGEvaluator().evaluate(jsonpath_spec, pending).satisfied_nodes == []

    write_spec = MilestoneDAGSpec(
        nodes=[
            MilestoneNode(
                node_id="write_refund",
                tool_name="refund",
                requires_mutating_write=True,
            )
        ]
    )
    read_only = [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(
                    call_id="call-refund",
                    tool_name="refund",
                    arguments={},
                    is_mutating=False,
                )
            ],
            tool_outputs=[_ok_output("call-refund", "refund", {"ok": True})],
        )
    ]
    assert MilestoneDAGEvaluator().evaluate(write_spec, read_only).satisfied_nodes == []

    mutating = [
        _step(
            0,
            tool_calls=[
                ToolCallRecord(
                    call_id="call-refund",
                    tool_name="refund",
                    arguments={},
                    is_mutating=True,
                )
            ],
            tool_outputs=[_ok_output("call-refund", "refund", {"ok": True})],
        )
    ]
    assert MilestoneDAGEvaluator().evaluate(write_spec, mutating).satisfied_nodes == [
        "write_refund"
    ]
