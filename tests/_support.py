"""Shared helpers for the T-004 contract test modules."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_eval_workbench.schemas import ExecutionSpec, TrajectoryIR

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from test_schema_contract import _base_active_trace, _base_passive_trace  # noqa: E402


def _fake_sk() -> str:
    return "s" + "k-" + "a1b2c3d4e5f6g7h8"


def _active_trajectory(**overrides: Any) -> TrajectoryIR:
    raw = _base_active_trace()
    raw.update(overrides)
    return TrajectoryIR.model_validate(raw)


def _passive_trajectory() -> TrajectoryIR:
    return TrajectoryIR.model_validate(_base_passive_trace())


def _expect_invalid(raw: dict[str, Any], needle: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        TrajectoryIR.model_validate(raw)
    assert needle in str(exc_info.value)


def _full_execution_spec() -> ExecutionSpec:
    return ExecutionSpec(
        dataset_commit_sha="a" * 40,
        benchmark="tau2-bench",
        domain="retail",
        task_id_set_sha256="b" * 64,
        model_name="mock-model",
        sampling_params_json={"temperature": 0.0, "top_p": 1.0},
        system_prompt_sha256="c" * 64,
        adapter_type="harness",
        adapter_version="1.0.0",
        agent_code_version="deadbeef",
        harness_spec_sha256="d" * 64,
        fault_policy_sha256="e" * 64,
        simulator_model="sim-model",
        simulator_prompt_version="sim-v1",
        tool_schema_sha256="f" * 64,
        env_version="env-1",
        external_kb_version="kb-1",
        seed=7,
    )


def _simple_payload() -> dict[str, Any]:
    return {
        "task_id": "retail-002",
        "schema_version": "1.2.0",
        "steps": [{"role": "assistant", "content": "hello"}],
        "tool_outputs": {"get_order": {"status": "ok"}},
    }
