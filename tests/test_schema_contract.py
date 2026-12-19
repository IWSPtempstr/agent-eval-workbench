"""Contract tests validating the TrajectoryIR v1.1.0 JSON Schema embedded in design.md."""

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


def test_trajectory_ir_schema_is_valid_draft_2020_12() -> None:
    schema = _load_trajectory_ir_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["properties"]["schema_version"]["const"] == "1.1.0"


def test_passive_who_and_when_trajectory_passes_without_fake_defaults() -> None:
    schema = _load_trajectory_ir_schema()
    validator = jsonschema.Draft202012Validator(schema)

    passive_trace = {
        "schema_version": "1.1.0",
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
        "initial_state_hash": None,
        "terminal_state_hash": None,
        "terminal_state_diff": None,
        "token_ledgers": None,
        "cost_ledgers": None,
        "status": "completed",
    }
    validator.validate(passive_trace)


def test_capability_claims_reject_missing_backing_fields() -> None:
    schema = _load_trajectory_ir_schema()
    validator = jsonschema.Draft202012Validator(schema)

    bad_trace = {
        "schema_version": "1.1.0",
        "trace_id": "a" * 32,
        "task_id": "retail-001",
        "benchmark": "tau2-bench",
        "domain": "retail",
        "trial_index": 0,
        "seed": 42,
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
        },
        "steps": [],
        "initial_state_hash": None,
        "terminal_state_hash": None,
        "cost_ledgers": None,
        "status": "completed",
    }
    errors = list(validator.iter_errors(bad_trace))
    assert len(errors) >= 3


@pytest.mark.parametrize(
    "status",
    ["max_steps_exceeded", "wall_time_exceeded", "cost_budget_exceeded", "loop_stall_halted"],
)
def test_active_trajectory_supports_all_circuit_breaker_statuses(status: str) -> None:
    schema = _load_trajectory_ir_schema()
    validator = jsonschema.Draft202012Validator(schema)

    active_trace = {
        "schema_version": "1.1.0",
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
                "tokens": {
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "cached_input_tokens": 60,
                    "reasoning_tokens": 10,
                    "reasoning_included_in_output": True,
                },
            }
        ],
        "initial_state_hash": "d" * 64,
        "terminal_state_hash": "e" * 64,
        "terminal_state_diff": {"missing_mutations": []},
        "token_ledgers": {
            "agent": {
                "input_tokens": 120,
                "output_tokens": 45,
                "cached_input_tokens": 60,
                "reasoning_tokens": 10,
                "reasoning_included_in_output": True,
            },
            "simulator": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "reasoning_tokens": 0,
                "reasoning_included_in_output": False,
            },
            "judge": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "reasoning_tokens": 0,
                "reasoning_included_in_output": False,
            },
        },
        "cost_ledgers": {
            "pricing_version": "v1",
            "currency": "USD",
            "agent_cost": 0.001,
            "simulator_cost": 0.0,
            "judge_cost": 0.0,
            "infra_retry_cost": 0.0,
        },
        "status": status,
    }
    validator.validate(active_trace)


def test_resolved_spec_conflicts_stay_consistent() -> None:
    proposal = (SPEC_DIR / "proposal.md").read_text(encoding="utf-8")
    design = (SPEC_DIR / "design.md").read_text(encoding="utf-8")
    tasks = (SPEC_DIR / "tasks.md").read_text(encoding="utf-8")

    # C-01: Unified HTTP endpoint path
    assert "POST /v1/agent/step" in proposal
    assert "POST /v1/agent/step" in design
    assert "POST /step`" not in proposal

    # C-05: Offline --agent-eval separated from --agent-eval-live
    assert "--agent-eval-live" in proposal
    assert "--agent-eval-live" in design
    assert "--agent-eval-live" in tasks

    # C-07: Security test creation explicitly planned in T-004
    assert "tests/test_security.py" in tasks
