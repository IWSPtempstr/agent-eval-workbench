"""Regression tests for OTel bridge consistency invariants (F-02 and F-05)."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from _support import _active_trajectory, _base_active_trace
from agent_eval_workbench.otel import (
    ATTR_STEP_JSON,
    OTEL_INPUT_TOKENS,
    messages_to_trajectory,
    otel_jsonl_to_trajectory,
    trajectory_to_otel_jsonl,
)
from agent_eval_workbench.schemas import TrajectoryIR


def _two_step_trajectory() -> TrajectoryIR:
    raw = copy.deepcopy(_base_active_trace())
    first = raw["steps"][0]
    second = copy.deepcopy(first)
    second["step_index"] = 1
    second["span_id"] = "4" * 16
    second["checkpoint_ref"] = "ckpt://retail-002/1"
    second["tool_calls"][0]["call_id"] = "call_2"
    second["tool_outputs"][0]["call_id"] = "call_2"
    second["tokens"]["input_tokens"] = 80
    second["tokens"]["output_tokens"] = 20
    second["tokens"]["cached_input_tokens"] = 40
    second["tokens"]["reasoning_tokens"] = 5
    raw["steps"] = [first, second]
    raw["usage_ledgers"]["agent"].update(
        {
            "input_tokens": 200,
            "output_tokens": 65,
            "cached_input_tokens": 100,
            "reasoning_tokens": 15,
        }
    )
    return TrajectoryIR.model_validate(raw)


def test_f02_counterexample_a_rejects_span_usage_conflict_with_embedded_ledger() -> None:
    exported = trajectory_to_otel_jsonl(_active_trajectory())
    spans = [json.loads(line) for line in exported.splitlines() if line.strip()]
    assert len(spans) == 1
    spans[0]["attributes"][OTEL_INPUT_TOKENS] = 999
    tampered = json.dumps(spans[0]) + "\n"

    with pytest.raises(ValueError, match="token|usage|step"):
        otel_jsonl_to_trajectory(tampered)


def test_f02_counterexample_b_rejects_truncated_trace_restoring_full_ledger() -> None:
    exported = trajectory_to_otel_jsonl(_two_step_trajectory())
    lines = [line for line in exported.splitlines() if line.strip()]
    assert len(lines) == 2

    with pytest.raises(ValueError, match="step"):
        otel_jsonl_to_trajectory(lines[0] + "\n")


def test_f05_counterexample_a_official_agent_ids_enable_actor_attribution() -> None:
    spans = [
        {
            "trace_id": "f" * 32,
            "span_id": "a" * 16,
            "name": "chat",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.agent.id": "alpha",
            },
        },
        {
            "trace_id": "f" * 32,
            "span_id": "b" * 16,
            "name": "chat",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.agent.id": "beta",
            },
        },
    ]
    payload = "\n".join(json.dumps(span) for span in spans) + "\n"
    trajectory = otel_jsonl_to_trajectory(payload)

    assert trajectory.capabilities.supports_actor_attribution is True
    assert [step.actor_id for step in trajectory.steps] == ["alpha", "beta"]


def test_f05_counterexample_b_tool_name_does_not_fabricate_actor_attribution() -> None:
    trajectory = messages_to_trajectory(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Check order ORD-1"},
            {"role": "assistant", "content": "Calling tool."},
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "name": "get_order",
                "content": '{"status": "ok"}',
            },
        ],
        trace_id="g" * 32,
    )

    assert trajectory.capabilities.supports_actor_attribution is False
    tool_step = trajectory.steps[3]
    assert tool_step.role == "tool"
    assert tool_step.actor_id == "get_order"


def test_f05_counterexample_c_messages_tool_status_preserves_failure_semantics() -> None:
    for raw_status, expected in (("failed", "tool_error"), ("error", "tool_error")):
        trajectory = messages_to_trajectory(
            [
                {"role": "user", "content": "Check order"},
                {
                    "role": "tool",
                    "tool_call_id": "call_abc",
                    "name": "get_order",
                    "status": raw_status,
                    "content": "upstream failure",
                },
            ],
            trace_id="h" * 32,
        )
        assert trajectory.steps[1].tool_outputs[0].status == expected

    with pytest.raises(ValueError, match="Unsupported tool output status"):
        messages_to_trajectory(
            [
                {
                    "role": "tool",
                    "tool_call_id": "call_abc",
                    "name": "get_order",
                    "status": "mystery",
                }
            ],
            trace_id="h" * 32,
        )


def test_f05_counterexample_c_otel_step_tool_status_preserves_failure_semantics() -> None:
    span: dict[str, Any] = {
        "trace_id": "i" * 32,
        "span_id": "5" * 16,
        "name": "chat",
        "attributes": {
            "gen_ai.operation.name": "chat",
            ATTR_STEP_JSON: json.dumps(
                {
                    "role": "assistant",
                    "tool_outputs": [
                        {
                            "call_id": "call_abc",
                            "event_order": 0,
                            "tool_name": "get_order",
                            "status": "failed",
                            "output": "upstream failure",
                        }
                    ],
                }
            ),
        },
    }
    trajectory = otel_jsonl_to_trajectory(json.dumps(span) + "\n")
    assert trajectory.steps[0].tool_outputs[0].status == "tool_error"
