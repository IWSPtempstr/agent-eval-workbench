"""Contract tests validating the TrajectoryIR v1.2.0 JSON Schema and Phase 0.6 invariants."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "docs" / "specs" / "agent-eval-workbench"


def _load_trajectory_ir_schema() -> dict[str, Any]:
    design_text = (SPEC_DIR / "design.md").read_text(encoding="utf-8")
    match = re.search(
        r"```json\s*(\{\s*\"\$schema\":\s*\"https://json-schema\.org/draft/2020-12/schema\".*?\})\s*```",
        design_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not locate Draft 2020-12 TrajectoryIR JSON Schema in design.md"
    schema = json.loads(match.group(1))
    assert schema["title"] == "TrajectoryIR"
    return schema


def _base_passive_trace() -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": "0" * 32,
        "task_id": "ww-hc-001",
        "benchmark": "who-and-when",
        "domain": "web",
        "trial_index": 0,
        "seed": 0,
        "capabilities": {
            "has_environment_state": False,
            "has_step_checkpoints": False,
            "has_token_usage": False,
            "has_cost_ledger": False,
            "supports_replay": False,
            "supports_actor_attribution": True,
        },
        "agent_meta": {
            "adapter_type": "passive_messages",
            "agent_id": "magentic-one-team",
            "model_name": "unknown",
        },
        "steps": [
            {
                "step_index": 0,
                "source_step_index": "1",
                "span_id": "1" * 16,
                "actor_type": "agent",
                "actor_id": "Orchestrator",
                "role": "assistant",
                "content": "Delegating web lookup to WebSurfer.",
            },
            {
                "step_index": 1,
                "source_step_index": "2",
                "span_id": "2" * 16,
                "actor_type": "agent",
                "actor_id": "WebSurfer",
                "role": "assistant",
                "content": "Retrieved partial snippet.",
            },
        ],
        "status": "completed",
    }


def _base_active_trace(status: str = "completed") -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": "b" * 32,
        "task_id": "retail-002",
        "benchmark": "tau2-bench",
        "domain": "retail",
        "trial_index": 0,
        "seed": 7,
        "capabilities": {
            "has_environment_state": True,
            "has_step_checkpoints": True,
            "has_token_usage": True,
            "has_cost_ledger": True,
            "supports_replay": True,
            "supports_actor_attribution": True,
        },
        "agent_meta": {
            "adapter_type": "harness",
            "agent_id": "reference-harness",
            "model_name": "mock-model",
            "harness_name": "full_entity_compact",
            "harness_spec_sha256": "c" * 64,
        },
        "steps": [
            {
                "step_index": 0,
                "span_id": "3" * 16,
                "actor_type": "agent",
                "actor_id": "agent_main",
                "role": "assistant",
                "checkpoint_ref": "ckpt://retail-002/0",
                "tool_calls": [
                    {
                        "call_id": "call_1",
                        "event_order": 0,
                        "tool_name": "get_order_details",
                        "arguments": {"order_id": "ORD-1"},
                        "is_mutating": False,
                        "idempotency_key": None,
                    }
                ],
                "tool_outputs": [
                    {
                        "call_id": "call_1",
                        "event_order": 1,
                        "tool_name": "get_order_details",
                        "status": "ok",
                        "commit_status": "not_mutating",
                        "output": {"status": "delivered"},
                    }
                ],
                "tokens": {
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "cached_input_tokens": 60,
                    "reasoning_tokens": 10,
                    "cached_included_in_input": True,
                    "reasoning_included_in_output": True,
                },
            }
        ],
        "initial_state_hash": "d" * 64,
        "terminal_state_hash": "e" * 64,
        "usage_ledgers": {
            "agent": {
                "input_tokens": 120,
                "output_tokens": 45,
                "cached_input_tokens": 60,
                "reasoning_tokens": 10,
                "cached_included_in_input": True,
                "reasoning_included_in_output": True,
            },
            "simulator": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "reasoning_tokens": 0,
                "cached_included_in_input": True,
                "reasoning_included_in_output": True,
            },
        },
        "runtime_cost_snapshot": {
            "pricing_version": "v1",
            "currency": "USD",
            "agent_cost_usd": 0.001,
            "simulator_cost_usd": 0.0,
            "infra_retry_cost_usd": 0.0,
        },
        "status": status,
    }


def test_trajectory_ir_v1_2_schema_is_valid_draft_2020_12() -> None:
    schema = _load_trajectory_ir_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["properties"]["schema_version"]["const"] == "1.2.0"
    # Derived evaluation/judge fields must NOT live on raw TrajectoryIR.
    for forbidden in ("terminal_state_diff", "cost_ledgers", "token_ledgers"):
        assert forbidden not in schema["properties"]


def test_passive_who_and_when_trajectory_passes_without_fake_defaults() -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    validator.validate(_base_passive_trace())


def test_p0_01_counterexample_omitted_backing_fields_rejected() -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    bad = _base_passive_trace()
    bad["capabilities"] = {
        "has_environment_state": True,
        "has_step_checkpoints": True,
        "has_token_usage": True,
        "has_cost_ledger": True,
        "supports_replay": True,
        "supports_actor_attribution": True,
    }
    errors = list(validator.iter_errors(bad))
    messages = " | ".join(e.message for e in errors)
    assert "initial_state_hash" in messages
    assert "terminal_state_hash" in messages
    assert "usage_ledgers" in messages
    assert "runtime_cost_snapshot" in messages
    assert "checkpoint_ref" in messages


def test_p0_01_counterexample_empty_state_hash_rejected() -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    bad = _base_active_trace()
    bad["initial_state_hash"] = ""
    errors = list(validator.iter_errors(bad))
    assert any(list(e.path) == ["initial_state_hash"] for e in errors)


def test_p0_01_counterexample_null_cost_rejected() -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    bad = _base_active_trace()
    bad["runtime_cost_snapshot"]["agent_cost_usd"] = None
    errors = list(validator.iter_errors(bad))
    assert any(list(e.path) == ["runtime_cost_snapshot", "agent_cost_usd"] for e in errors)


def test_p0_01_counterexample_replay_without_checkpoints_rejected() -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    bad = _base_active_trace()
    bad["capabilities"]["has_step_checkpoints"] = False
    bad["capabilities"]["supports_replay"] = True
    errors = list(validator.iter_errors(bad))
    assert any(list(e.path) == ["capabilities", "has_step_checkpoints"] for e in errors)


def test_p0_01_counterexample_missing_checkpoint_ref_on_step_rejected() -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    bad = _base_active_trace()
    del bad["steps"][0]["checkpoint_ref"]
    errors = list(validator.iter_errors(bad))
    assert any("checkpoint_ref" in e.message for e in errors)


@pytest.mark.parametrize(
    "status",
    ["max_steps_exceeded", "wall_time_exceeded", "cost_budget_exceeded", "loop_stall_halted"],
)
def test_active_trajectory_supports_all_circuit_breaker_statuses(status: str) -> None:
    validator = jsonschema.Draft202012Validator(_load_trajectory_ir_schema())
    validator.validate(_base_active_trace(status=status))


def test_spec_structural_consistency_and_otel_names() -> None:
    proposal = (SPEC_DIR / "proposal.md").read_text(encoding="utf-8")
    design = (SPEC_DIR / "design.md").read_text(encoding="utf-8")
    tasks = (SPEC_DIR / "tasks.md").read_text(encoding="utf-8")

    # C-01: Unified HTTP endpoint
    assert "POST /v1/agent/step" in proposal
    assert "POST /v1/agent/step" in design
    assert "POST /step`" not in proposal

    # C-05: Offline --agent-eval separated from --agent-eval-live
    assert "--agent-eval-live" in proposal
    assert "--agent-eval-live" in design
    assert "--agent-eval-live" in tasks

    # C-07: Structural check that T-004's file list explicitly owns tests/test_security.py
    t004_block = re.search(r"### T-004.*?(?=\n---|\n### T-005)", tasks, flags=re.DOTALL)
    assert t004_block is not None
    assert "tests/test_security.py" in t004_block.group(0)

    # P0-03: Official OpenTelemetry GenAI attribute names present
    assert "gen_ai.usage.cache_read.input_tokens" in design
    assert "gen_ai.usage.reasoning.output_tokens" in design

    # Stale field name removed from Stage 1 guard
    assert "step_k.actor in" not in design
    assert "step_k.actor_type in" in design
