"""T-004 contract tests: TrajectoryIR v1.2.0 raw-provenance boundary and capabilities."""

from __future__ import annotations

import copy
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from _support import (
    _active_trajectory,
    _base_active_trace,
    _base_passive_trace,
    _expect_invalid,
    _passive_trajectory,
)
from agent_eval_workbench.schemas import (
    SCHEMA_VERSION,
    EvalBundle,
    HarnessTelemetry,
    TrajectoryIR,
    canonical_json,
    export_trajectory_ir_json_schema,
)


def test_schema_version_and_draft_2020_12_schema_export() -> None:
    assert SCHEMA_VERSION == "1.2.0"
    schema = export_trajectory_ir_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["title"] == "TrajectoryIR"
    assert schema["properties"]["schema_version"]["const"] == "1.2.0"
    telemetry_schema = schema["properties"]["harness_telemetry"]["properties"]
    assert telemetry_schema["compaction_events"]["type"] == ["integer", "null"]
    assert telemetry_schema["offloaded_artifacts"]["type"] == ["integer", "null"]
    for forbidden in (
        "terminal_state_diff",
        "cost_ledgers",
        "judge_cost",
        "pricing_version",
        "token_ledgers",
    ):
        assert forbidden not in schema["properties"]

    # Exported schema is defensive: mutating the copy must not poison future calls.
    schema["properties"].clear()
    assert "task_id" in export_trajectory_ir_json_schema()["properties"]


def test_active_and_passive_trajectories_roundtrip_through_model_validation() -> None:
    active = _active_trajectory()
    passive = _passive_trajectory()
    assert TrajectoryIR.model_validate(active.model_dump(mode="json")) == active
    assert TrajectoryIR.model_validate(passive.model_dump(mode="json")) == passive
    assert canonical_json(
        TrajectoryIR.model_validate(active.model_dump(mode="json")).model_dump(mode="json")
    ) == canonical_json(active.model_dump(mode="json"))


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (
            lambda raw: raw.update({"initial_state_hash": None}),
            "initial_state_hash is required",
        ),
        (
            lambda raw: raw.update({"terminal_state_hash": None}),
            "terminal_state_hash is required",
        ),
        (
            lambda raw: raw.update({"initial_state_hash": "not-a-hex-state-hash"}),
            "16-128 character hexadecimal",
        ),
        (
            lambda raw: raw.update({"terminal_state_hash": "e" * 129}),
            "16-128 character hexadecimal",
        ),
        (
            lambda raw: raw.pop("initial_state_hash"),
            "initial_state_hash is required",
        ),
        (
            lambda raw: raw.update({"usage_ledgers": None}),
            "usage_ledgers is required",
        ),
        (
            lambda raw: raw["usage_ledgers"]["agent"].update({"input_tokens": None}),
            "usage_ledgers.agent.input_tokens is required",
        ),
        (
            lambda raw: raw["usage_ledgers"]["agent"].update({"output_tokens": None}),
            "usage_ledgers.agent.output_tokens is required",
        ),
        (
            lambda raw: raw.update({"runtime_cost_snapshot": None}),
            "runtime_cost_snapshot is required",
        ),
        (
            lambda raw: raw["runtime_cost_snapshot"].update({"agent_cost_usd": None}),
            "runtime_cost_snapshot",
        ),
        (
            lambda raw: raw["capabilities"].update({"has_step_checkpoints": False}),
            "supports_replay",
        ),
        (
            lambda raw: raw.update({"steps": []}),
            "non-empty steps with checkpoint_ref are required",
        ),
        (
            lambda raw: raw["steps"][0].pop("checkpoint_ref"),
            "checkpoint_ref must be non-empty",
        ),
        (
            lambda raw: raw["steps"][0].update({"checkpoint_ref": ""}),
            "checkpoint_ref must be non-empty",
        ),
        (
            lambda raw: raw["steps"][0].update({"tool_calls": raw["steps"][0]["tool_calls"] * 2}),
            "call_id values must be unique",
        ),
    ],
)
def test_p0_01_capability_gate_counterexamples_rejected(mutate: Any, needle: str) -> None:
    raw = _base_active_trace()
    mutate(raw)
    _expect_invalid(raw, needle)


def test_p0_01_passive_trace_cannot_claim_backed_capabilities() -> None:
    raw = _base_passive_trace()
    raw["capabilities"] = {
        "has_environment_state": True,
        "has_step_checkpoints": True,
        "has_token_usage": True,
        "has_cost_ledger": True,
        "supports_replay": True,
        "supports_actor_attribution": True,
    }
    with pytest.raises(ValidationError) as exc_info:
        TrajectoryIR.model_validate(raw)
    message = str(exc_info.value)
    for needle in (
        "initial_state_hash",
        "terminal_state_hash",
        "usage_ledgers",
        "runtime_cost_snapshot",
        "checkpoint_ref",
    ):
        assert needle in message


def test_p0_01_checkpoint_ref_whitespace_is_rejected() -> None:
    raw = _base_active_trace()
    raw["steps"][0]["checkpoint_ref"] = "   "
    _expect_invalid(
        raw,
        "checkpoint_ref must be non-empty when capabilities.has_step_checkpoints is true",
    )

    passive = _base_passive_trace()
    passive["steps"][0]["checkpoint_ref"] = "   "
    _expect_invalid(passive, "checkpoint_ref must be non-empty when present")


def test_p0_01_steps_must_be_unique_and_increasing_across_multiple_steps() -> None:
    raw = _base_active_trace()
    second = copy.deepcopy(raw["steps"][0])
    second["span_id"] = "4" * 16
    second["checkpoint_ref"] = "ckpt://retail-002/1"
    second["tool_calls"][0]["call_id"] = "call_2"
    second["tool_outputs"][0]["call_id"] = "call_2"
    raw["steps"].append(second)

    raw["steps"][1]["step_index"] = 1
    trajectory = TrajectoryIR.model_validate(raw)
    assert [step.step_index for step in trajectory.steps] == [0, 1]

    raw["steps"][0]["step_index"] = 2
    raw["steps"][1]["step_index"] = 1
    _expect_invalid(raw, "strictly increasing")

    raw["steps"][0]["step_index"] = 0
    raw["steps"][1]["step_index"] = 0
    _expect_invalid(raw, "unique")

    raw["steps"][1]["step_index"] = 1
    raw["steps"][1]["tool_calls"][0]["call_id"] = "call_1"
    _expect_invalid(raw, "tool_calls[*].call_id values must be unique")


def test_p0_01_duplicate_call_id_within_one_step_rejected() -> None:
    raw = _base_active_trace()
    raw["steps"][0]["tool_calls"] = raw["steps"][0]["tool_calls"] * 2
    _expect_invalid(raw, "unique")


def test_checkpoint_ref_lookup_and_missing_detection() -> None:
    trajectory = _active_trajectory()
    assert trajectory.checkpoint_refs == ("ckpt://retail-002/0",)
    assert trajectory.check_checkpoint_refs({"ckpt://retail-002/0"}) is True
    assert trajectory.missing_checkpoint_refs({"ckpt://retail-002/0"}) == []
    assert trajectory.missing_checkpoint_refs([]) == ["ckpt://retail-002/0"]
    with pytest.raises(ValueError, match="ckpt://retail-002/0"):
        trajectory.verify_checkpoint_refs([])
    trajectory.validate_checkpoint_refs(["ckpt://retail-002/0"])

    class _Index:
        def has(self, ref: str) -> bool:
            return ref == "ckpt://retail-002/0"

    assert trajectory.check_checkpoint_refs(_Index())
    assert trajectory.missing_checkpoint_refs({"ckpt://retail-002/0": {"step": 0}}) == []
    assert trajectory.check_checkpoint_refs({"ckpt://retail-002/0": None}) is False
    assert trajectory.missing_checkpoint_refs({"ckpt://retail-002/0": None}) == [
        "ckpt://retail-002/0"
    ]
    with pytest.raises(ValueError, match="Missing checkpoint_ref entries"):
        trajectory.verify_checkpoint_refs({"ckpt://retail-002/0": None})


def test_eval_bundle_rejects_none_snapshot_entities() -> None:
    ref = _active_trajectory().checkpoint_refs[0]
    with pytest.raises(ValidationError, match="snapshots entries must be non-None"):
        EvalBundle(trajectories=[_active_trajectory()], snapshots={ref: None})
    bundle = EvalBundle(trajectories=[_active_trajectory()], snapshots={ref: {"step": 0}})
    assert bundle.snapshots == {ref: {"step": 0}}
    assert bundle.bundle_id is not None


def test_harness_telemetry_counters_default_to_none() -> None:
    telemetry = HarnessTelemetry()
    assert telemetry.compaction_events is None
    assert telemetry.offloaded_artifacts is None
    explicit = HarnessTelemetry(compaction_events=0, offloaded_artifacts=2)
    assert explicit.compaction_events == 0
    assert explicit.offloaded_artifacts == 2
    with pytest.raises(ValidationError):
        HarnessTelemetry(compaction_events=-1)


def test_p0_02_derived_fields_are_forbidden_on_raw_trajectory() -> None:
    for field in (
        "terminal_state_diff",
        "cost_ledgers",
        "judge_cost",
        "pricing_version",
        "token_ledgers",
    ):
        raw = _base_passive_trace()
        raw[field] = {} if field != "judge_cost" else 0.01
        with pytest.raises(ValidationError) as exc_info:
            TrajectoryIR.model_validate(raw)
        assert "Derived fields are forbidden" in str(exc_info.value)


def test_extra_fields_and_non_strict_coercion_rejected() -> None:
    raw = _base_passive_trace()
    raw["unexpected_extra"] = True
    with pytest.raises(ValidationError):
        TrajectoryIR.model_validate(raw)

    raw = _base_passive_trace()
    raw["seed"] = "0"
    with pytest.raises(ValidationError):
        TrajectoryIR.model_validate(raw)

    raw = _base_active_trace()
    raw["steps"][0]["pre_state_snapshot"] = {
        "snapshot_id": "snap-1",
        "state_hash": "not-hex",
        "summary": {},
    }
    with pytest.raises(ValidationError):
        TrajectoryIR.model_validate(raw)


def test_trajectory_is_frozen_including_nested_step_lists() -> None:
    trajectory = _active_trajectory()
    with pytest.raises(ValidationError):
        trajectory.status = "infra_error"  # type: ignore[misc]
    with pytest.raises(TypeError):
        trajectory.steps.append(trajectory.steps[0])  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        trajectory.steps[0].tool_calls.append(trajectory.steps[0].tool_calls[0])  # type: ignore[attr-defined]


def test_p0_02_trajectory_nested_structures_are_deeply_immutable() -> None:
    raw = _base_active_trace()
    raw["steps"][0]["pre_state_snapshot"] = {
        "snapshot_id": "snap-1",
        "state_hash": "a" * 64,
        "summary": {"nested": {"state": "initial"}},
    }
    trajectory = TrajectoryIR.model_validate(raw)
    step = trajectory.steps[0]
    with pytest.raises(TypeError, match="immutable"):
        step.tool_calls[0].arguments["order_id"] = "ORD-2"  # type: ignore[index]
    with pytest.raises(TypeError, match="immutable"):
        step.tool_outputs[0].output["status"] = "lost"  # type: ignore[index]
    with pytest.raises(TypeError, match="immutable"):
        step.pre_state_snapshot.summary["nested"]["state"] = "tampered"  # type: ignore[index,union-attr]
    with pytest.raises(ValidationError):
        step.tokens.input_tokens = 0  # type: ignore[union-attr,misc]
