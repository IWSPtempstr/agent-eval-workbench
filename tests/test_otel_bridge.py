"""T-004 contract tests: OTel GenAI bridge, redaction, and usage isolation."""

from __future__ import annotations

import json
from typing import Any

import pytest

from _support import (
    _active_trajectory,
    _base_active_trace,
    _base_passive_trace,
    _fake_sk,
)
from agent_eval_workbench.otel import (
    ATTR_STEP_JSON,
    ATTR_TRACE_JSON,
    OTEL_CACHE_READ_INPUT_TOKENS,
    OTEL_CACHE_READ_INPUT_TOKENS_LEGACY,
    OTEL_INPUT_TOKENS,
    OTEL_OUTPUT_TOKENS,
    OTEL_REASONING_OUTPUT_TOKENS,
    OTEL_REASONING_OUTPUT_TOKENS_LEGACY,
    messages_to_trajectory,
    otel_jsonl_to_trajectory,
    trajectory_to_otel_jsonl,
)
from agent_eval_workbench.schemas import TrajectoryIR
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor


def test_p0_03_otel_official_attribute_names_exported_without_legacy() -> None:
    assert OTEL_CACHE_READ_INPUT_TOKENS == "gen_ai.usage.cache_read.input_tokens"
    assert OTEL_REASONING_OUTPUT_TOKENS == "gen_ai.usage.reasoning.output_tokens"
    assert OTEL_CACHE_READ_INPUT_TOKENS_LEGACY == "gen_ai.usage.cache_read_input_tokens"
    assert OTEL_REASONING_OUTPUT_TOKENS_LEGACY == "gen_ai.usage.reasoning_tokens"

    trajectory = _active_trajectory()
    payload = trajectory_to_otel_jsonl(trajectory)
    spans = [json.loads(line) for line in payload.splitlines() if line.strip()]
    assert len(spans) == 1
    attrs = spans[0]["attributes"]
    assert attrs[OTEL_INPUT_TOKENS] == 120
    assert attrs[OTEL_OUTPUT_TOKENS] == 45
    assert attrs[OTEL_CACHE_READ_INPUT_TOKENS] == 60
    assert attrs[OTEL_REASONING_OUTPUT_TOKENS] == 10
    assert OTEL_CACHE_READ_INPUT_TOKENS_LEGACY not in attrs
    assert OTEL_REASONING_OUTPUT_TOKENS_LEGACY not in attrs
    assert OTEL_CACHE_READ_INPUT_TOKENS_LEGACY not in payload
    assert OTEL_REASONING_OUTPUT_TOKENS_LEGACY not in payload


@pytest.mark.parametrize("raw_factory", [_base_active_trace, _base_passive_trace])
def test_otel_jsonl_roundtrip_is_lossless(raw_factory: Any) -> None:
    raw = raw_factory()
    trajectory = TrajectoryIR.model_validate(raw)
    exported = trajectory_to_otel_jsonl(trajectory)
    restored = otel_jsonl_to_trajectory(exported)
    assert restored.model_dump(mode="json") == trajectory.model_dump(mode="json")


def test_otel_import_accepts_legacy_aliases_only() -> None:
    span = {
        "trace_id": "d" * 32,
        "span_id": "1" * 16,
        "name": "chat",
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.agent.id": "legacy-agent",
            "gen_ai.request.model": "legacy-model",
            "agenteval.task_id": "legacy-task",
            "gen_ai.usage.input_tokens": 50,
            "gen_ai.usage.output_tokens": 12,
            OTEL_CACHE_READ_INPUT_TOKENS_LEGACY: 20,
            OTEL_REASONING_OUTPUT_TOKENS_LEGACY: 4,
        },
    }
    trajectory = otel_jsonl_to_trajectory(json.dumps(span) + "\n")
    tokens = trajectory.steps[0].tokens
    assert tokens is not None
    assert tokens.input_tokens == 50
    assert tokens.output_tokens == 12
    assert tokens.cached_input_tokens == 20
    assert tokens.reasoning_tokens == 4
    assert trajectory.capabilities.has_token_usage is True
    assert trajectory.usage_ledgers is not None
    assert trajectory.usage_ledgers.agent.input_tokens == 50

    # Re-export canonicalizes to official names only.
    exported = trajectory_to_otel_jsonl(trajectory)
    assert OTEL_CACHE_READ_INPUT_TOKENS_LEGACY not in exported
    assert OTEL_REASONING_OUTPUT_TOKENS_LEGACY not in exported
    assert OTEL_CACHE_READ_INPUT_TOKENS in exported
    assert OTEL_REASONING_OUTPUT_TOKENS in exported


def test_otel_import_supports_otlp_wrapped_attributes_and_exact_capabilities() -> None:
    payload = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "e" * 32,
                                "spanId": "2" * 16,
                                "name": "chat",
                                "attributes": [
                                    {
                                        "key": "gen_ai.operation.name",
                                        "value": {"stringValue": "chat"},
                                    },
                                    {
                                        "key": "gen_ai.agent.id",
                                        "value": {"stringValue": "raw-agent"},
                                    },
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "raw-model"},
                                    },
                                    {
                                        "key": "gen_ai.usage.input_tokens",
                                        "value": {"intValue": "33"},
                                    },
                                    {
                                        "key": "gen_ai.usage.output_tokens",
                                        "value": {"intValue": "7"},
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    trajectory = otel_jsonl_to_trajectory(json.dumps(payload))
    caps = trajectory.capabilities
    assert caps.has_token_usage is True
    assert caps.has_environment_state is False
    assert caps.has_step_checkpoints is False
    assert caps.has_cost_ledger is False
    assert caps.supports_replay is False
    assert caps.supports_actor_attribution is False
    tokens = trajectory.steps[0].tokens
    assert tokens is not None
    assert tokens.input_tokens == 33
    assert tokens.output_tokens == 7
    assert tokens.cached_input_tokens is None
    assert tokens.reasoning_tokens is None
    assert trajectory.runtime_cost_snapshot is None


def test_otel_import_missing_usage_stays_none_without_fabrication() -> None:
    span = {
        "trace_id": "d" * 32,
        "span_id": "1" * 16,
        "name": "chat",
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.agent.id": "plain-agent",
            "gen_ai.request.model": "plain-model",
            "gen_ai.usage.input_tokens": 9,
        },
    }
    trajectory = otel_jsonl_to_trajectory(json.dumps(span) + "\n")
    assert trajectory.capabilities.has_token_usage is False
    assert trajectory.usage_ledgers is None
    tokens = trajectory.steps[0].tokens
    assert tokens is not None
    assert tokens.input_tokens == 9
    assert tokens.output_tokens is None
    assert tokens.cached_input_tokens is None
    assert tokens.reasoning_tokens is None


def test_messages_to_trajectory_preserves_tools_and_missing_values() -> None:
    trajectory = messages_to_trajectory(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Check order ORD-1"},
            {
                "role": "assistant",
                "content": "Calling tool.",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": '{"order_id": "ORD-1"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "name": "get_order",
                "content": '{"status": "ok"}',
            },
        ],
        trace_id="m" * 32,
        task_id="task-messages",
        benchmark="custom",
        domain="local",
    )
    assert len(trajectory.steps) == 4
    assistant = trajectory.steps[2]
    assert len(assistant.tool_calls) == 1
    assert assistant.tool_calls[0].call_id == "call_abc"
    assert assistant.tool_calls[0].tool_name == "get_order"
    assert assistant.tool_calls[0].arguments == {"order_id": "ORD-1"}
    assert assistant.tokens is None
    tool_step = trajectory.steps[3]
    assert tool_step.tool_outputs[0].call_id == "call_abc"
    assert tool_step.tool_outputs[0].status == "ok"

    caps = trajectory.capabilities
    assert caps.has_token_usage is False
    assert caps.has_environment_state is False
    assert caps.has_step_checkpoints is False
    assert caps.has_cost_ledger is False
    assert trajectory.usage_ledgers is None
    assert trajectory.runtime_cost_snapshot is None
    assert "m" * 32 == trajectory.trace_id


def test_messages_to_trajectory_uses_official_usage_names() -> None:
    trajectory = messages_to_trajectory(
        [
            {
                "role": "assistant",
                "content": "answer",
                "model": "msg-model",
                "usage": {
                    "input_tokens": 18,
                    "output_tokens": 6,
                    "cache_read_input_tokens": 12,
                    "reasoning_tokens": 3,
                },
            }
        ],
        trace_id="n" * 32,
    )
    tokens = trajectory.steps[0].tokens
    assert tokens is not None
    assert tokens.input_tokens == 18
    assert tokens.output_tokens == 6
    assert tokens.cached_input_tokens == 12
    assert tokens.reasoning_tokens == 3
    assert trajectory.capabilities.has_token_usage is True
    assert trajectory.usage_ledgers is not None
    assert trajectory.usage_ledgers.agent.output_tokens == 6
    assert trajectory.agent_meta.model_name == "msg-model"


def test_otel_export_redacts_secrets_before_emission() -> None:
    raw = _base_passive_trace()
    secret = _fake_sk()
    raw["steps"][0]["content"] = "Use credential " + secret + " to continue."
    trajectory = TrajectoryIR.model_validate(raw)
    exported = trajectory_to_otel_jsonl(trajectory, extra_literals=["literal-secret-" + "xyz123"])
    assert secret not in exported
    assert REDACTED_TOKEN in exported
    restored = otel_jsonl_to_trajectory(exported)
    assert secret not in restored.steps[0].content  # type: ignore[operator]
    assert REDACTED_TOKEN in restored.steps[0].content  # type: ignore[operator]
    # The embedded trace JSON must still be parseable after redaction.
    spans = [json.loads(line) for line in exported.splitlines() if line.strip()]
    assert ATTR_STEP_JSON in spans[0]["attributes"]


def test_otel_export_trace_metadata_redaction_keeps_valid_json() -> None:
    raw = _base_active_trace()
    secret = _fake_sk()
    raw["steps"][0]["content"] = "leaked " + secret
    trajectory = TrajectoryIR.model_validate(raw)
    exported = trajectory_to_otel_jsonl(trajectory)
    spans = [json.loads(line) for line in exported.splitlines() if line.strip()]
    trace_json = json.loads(spans[0]["attributes"][ATTR_TRACE_JSON])
    assert trace_json["steps"][0]["content"] == "leaked " + REDACTED_TOKEN
    restored = otel_jsonl_to_trajectory(exported)
    assert restored.steps[0].content == "leaked " + REDACTED_TOKEN


def test_p0_03_otel_export_redacts_nested_structures_before_serialization() -> None:
    raw = _base_active_trace()
    secret = _fake_sk()
    literal = "literal-secret-" + "xyz123"
    step = raw["steps"][0]
    step["content"] = "content " + secret + " and " + literal
    step["reasoning_summary"] = "reasoning " + secret
    step["tool_calls"][0]["arguments"]["order_id"] = "arg-" + secret
    step["tool_outputs"][0]["output"]["status"] = "out-" + literal
    step["pre_state_snapshot"] = {
        "snapshot_id": "snap-1",
        "state_hash": "a" * 64,
        "summary": {"nested": {"state": "pre " + secret}},
    }
    step["post_state_snapshot"] = {
        "snapshot_id": "snap-2",
        "state_hash": "b" * 64,
        "summary": {"nested": {"state": "post " + literal}},
    }
    trajectory = TrajectoryIR.model_validate(raw)
    exported = trajectory_to_otel_jsonl(trajectory, extra_literals=[literal])

    assert secret not in exported
    assert literal not in exported
    SecretRedactor(extra_literals=[literal]).assert_no_secrets(exported, context="otel-test")
    spans = [json.loads(line) for line in exported.splitlines() if line.strip()]
    attrs = spans[0]["attributes"]
    step_json = json.loads(attrs[ATTR_STEP_JSON])
    assert step_json["content"] == "content " + REDACTED_TOKEN + " and " + REDACTED_TOKEN
    assert step_json["reasoning_summary"] == "reasoning " + REDACTED_TOKEN
    assert step_json["tool_calls"][0]["arguments"]["order_id"] == "arg-" + REDACTED_TOKEN
    assert step_json["tool_outputs"][0]["output"]["status"] == "out-" + REDACTED_TOKEN
    assert step_json["pre_state_snapshot"]["summary"]["nested"]["state"] == (
        "pre " + REDACTED_TOKEN
    )
    assert step_json["post_state_snapshot"]["summary"]["nested"]["state"] == (
        "post " + REDACTED_TOKEN
    )
    trace_json = json.loads(attrs[ATTR_TRACE_JSON])
    assert trace_json["steps"][0] == step_json
    assert attrs["agenteval.step.content"] == "content " + REDACTED_TOKEN + " and " + REDACTED_TOKEN
    assert attrs["agenteval.step.reasoning_summary"] == "reasoning " + REDACTED_TOKEN


def test_p0_04_otel_import_isolates_usage_per_trace_payload() -> None:
    first = {
        "trace_id": "a" * 32,
        "span_id": "1" * 16,
        "name": "chat",
        "attributes": {
            "gen_ai.operation.name": "chat",
            "agenteval.step.actor_type": "agent",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 4,
        },
    }
    second = {
        "trace_id": "b" * 32,
        "span_id": "2" * 16,
        "name": "chat",
        "attributes": {
            "gen_ai.operation.name": "chat",
            "agenteval.step.actor_type": "user_simulator",
            "gen_ai.usage.input_tokens": 30,
            "gen_ai.usage.output_tokens": 8,
        },
    }
    first_trace = otel_jsonl_to_trajectory(json.dumps(first) + "\n")
    second_trace = otel_jsonl_to_trajectory(json.dumps(second) + "\n")
    assert first_trace.trace_id == "a" * 32
    assert second_trace.trace_id == "b" * 32
    assert first_trace.usage_ledgers is not None
    assert second_trace.usage_ledgers is not None
    assert first_trace.usage_ledgers.agent.input_tokens == 10
    assert first_trace.usage_ledgers.agent.output_tokens == 4
    assert first_trace.usage_ledgers.simulator.input_tokens is None
    assert second_trace.usage_ledgers.agent.input_tokens is None
    assert second_trace.usage_ledgers.simulator.input_tokens == 30
    assert second_trace.usage_ledgers.simulator.output_tokens == 8


def test_p0_04_otel_import_aggregates_same_trace_usage_per_actor_only() -> None:
    spans = [
        {
            "trace_id": "c" * 32,
            "span_id": "1" * 16,
            "name": "chat",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "agenteval.step.actor_type": "agent",
                "gen_ai.usage.input_tokens": 12,
                "gen_ai.usage.output_tokens": 5,
            },
        },
        {
            "trace_id": "c" * 32,
            "span_id": "2" * 16,
            "name": "chat",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "agenteval.step.actor_type": "user_simulator",
                "gen_ai.usage.input_tokens": 21,
                "gen_ai.usage.output_tokens": 9,
            },
        },
    ]
    payload = "\n".join(json.dumps(span) for span in spans) + "\n"
    trajectory = otel_jsonl_to_trajectory(payload)
    assert len(trajectory.steps) == 2
    assert trajectory.usage_ledgers is not None
    assert trajectory.usage_ledgers.agent.input_tokens == 12
    assert trajectory.usage_ledgers.agent.output_tokens == 5
    assert trajectory.usage_ledgers.simulator.input_tokens == 21
    assert trajectory.usage_ledgers.simulator.output_tokens == 9


def test_p0_04_otel_import_rejects_multiple_trace_ids_without_merging() -> None:
    spans = [
        {
            "trace_id": "a" * 32,
            "span_id": "1" * 16,
            "attributes": {"gen_ai.usage.input_tokens": 5, "gen_ai.usage.output_tokens": 2},
        },
        {
            "trace_id": "b" * 32,
            "span_id": "2" * 16,
            "attributes": {"gen_ai.usage.input_tokens": 7, "gen_ai.usage.output_tokens": 3},
        },
    ]
    payload = "\n".join(json.dumps(span) for span in spans) + "\n"
    with pytest.raises(ValueError, match="multiple trace IDs") as exc_info:
        otel_jsonl_to_trajectory(payload)
    assert "a" * 32 in str(exc_info.value)
    assert "b" * 32 in str(exc_info.value)
