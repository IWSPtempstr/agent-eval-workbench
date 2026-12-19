"""T-004 contract tests: TrajectoryIR v1.2.0, derived results, OTel bridge, cassettes."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from agent_eval_workbench.otel import (
    ATTR_STEP_JSON,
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
from agent_eval_workbench.sandbox import (
    CassetteImmutableError,
    CassetteIntegrityError,
    CassetteNotFoundError,
    CassetteReadOnlyError,
    CassetteStore,
    compute_cassette_id,
)
from agent_eval_workbench.schemas import (
    SCHEMA_VERSION,
    AttributionResult,
    CalibrationResult,
    CostResult,
    EvalBundle,
    EvaluationResult,
    ExecutionSpec,
    ExperimentSpec,
    MetricsResult,
    ReplayRun,
    TrajectoryIR,
    TrialKey,
    canonical_json,
    compute_execution_fingerprint,
    export_trajectory_ir_json_schema,
)
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from test_schema_contract import _base_active_trace, _base_passive_trace  # noqa: E402


def _fake_sk() -> str:
    return "s" + "k-" + "a1b2c3d4e5f6g7h8"


def _active_trajectory(**overrides: Any) -> Any:
    raw = _base_active_trace()
    raw.update(overrides)
    return TrajectoryIR.model_validate(raw)


def _passive_trajectory() -> Any:
    return TrajectoryIR.model_validate(_base_passive_trace())


def _expect_invalid(raw: dict[str, Any], needle: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        TrajectoryIR.model_validate(raw)
    assert needle in str(exc_info.value)


# ---------------------------------------------------------------------------
# TrajectoryIR v1.2.0 raw-provenance boundary and capability gating
# ---------------------------------------------------------------------------


def test_schema_version_and_draft_2020_12_schema_export() -> None:
    assert SCHEMA_VERSION == "1.2.0"
    schema = export_trajectory_ir_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["title"] == "TrajectoryIR"
    assert schema["properties"]["schema_version"]["const"] == "1.2.0"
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


# ---------------------------------------------------------------------------
# ExecutionSpec fingerprint, TrialKey, EvalBundle
# ---------------------------------------------------------------------------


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


def test_execution_fingerprint_is_deterministic_and_field_sensitive() -> None:
    spec = _full_execution_spec()
    fingerprint = spec.compute_execution_fingerprint()
    assert len(fingerprint) == 64
    assert fingerprint == compute_execution_fingerprint(spec)
    assert spec.execution_fingerprint == fingerprint
    assert ExperimentSpec is ExecutionSpec
    assert (
        ExecutionSpec.model_validate(spec.model_dump(mode="json")).compute_execution_fingerprint()
        == fingerprint
    )

    changed_every = {
        "dataset_commit_sha": "0" * 40,
        "benchmark": "who-and-when",
        "domain": "airline",
        "task_id_set_sha256": "1" * 64,
        "model_name": "other-model",
        "sampling_params_json": {"temperature": 0.2},
        "system_prompt_sha256": "2" * 64,
        "adapter_type": "callable",
        "adapter_version": "2.0.0",
        "agent_code_version": "cafebabe",
        "harness_spec_sha256": "3" * 64,
        "fault_policy_sha256": "4" * 64,
        "simulator_model": "sim-2",
        "simulator_prompt_version": "sim-v2",
        "tool_schema_sha256": "5" * 64,
        "env_version": "env-2",
        "external_kb_version": "kb-2",
        "seed": 8,
    }
    assert set(changed_every) == set(ExecutionSpec.model_fields)
    for field_name, value in changed_every.items():
        mutated = spec.model_copy(update={field_name: value})
        assert mutated.compute_execution_fingerprint() != fingerprint, field_name


def test_sampling_params_mapping_is_canonicalized_and_fingerprint_stable() -> None:
    from_dict = ExecutionSpec(model_name="m", sampling_params_json={"b": 2, "a": 1, "seed": 7})
    from_list = ExecutionSpec(model_name="m", sampling_params_json=[1, 2])
    assert json.loads(from_dict.sampling_params_json) == {"a": 1, "b": 2, "seed": 7}
    assert from_list.sampling_params_json == "[1,2]"
    reordered = _full_execution_spec().model_copy(
        update={"sampling_params_json": canonical_json({"top_p": 1.0, "temperature": 0.0})}
    )
    assert (
        reordered.compute_execution_fingerprint()
        == _full_execution_spec().compute_execution_fingerprint()
    )
    with pytest.raises(TypeError):
        compute_execution_fingerprint({"model_name": "m"})  # type: ignore[arg-type]


def test_trial_key_and_eval_bundle_content_addressing() -> None:
    key = TrialKey(task_id="retail-002", trial_index=2, benchmark="tau2-bench", seed=7)
    assert key.key == "retail-002:2"
    assert key.as_key() == "retail-002:2"

    bundle = EvalBundle(traces=[_active_trajectory()], execution_metadata={"frame": "grid"})
    expected = hashlib.sha256(
        canonical_json(bundle.model_dump(mode="json", exclude={"bundle_id"})).encode("utf-8")
    ).hexdigest()
    assert bundle.bundle_id == expected
    assert bundle.compute_bundle_id() == expected
    assert EvalBundle.model_validate(bundle.model_dump(mode="json")).bundle_id == expected

    tampered = bundle.model_dump(mode="json")
    tampered["bundle_id"] = "0" * 64
    with pytest.raises(ValidationError, match="bundle_id"):
        EvalBundle.model_validate(tampered)


# ---------------------------------------------------------------------------
# Independent derived result objects (multiple versions per trace)
# ---------------------------------------------------------------------------


def test_multiple_judges_and_repricing_coexist_on_same_trace() -> None:
    trajectory = _active_trajectory()
    trace_id = trajectory.trace_id

    judge_a = EvaluationResult(
        source_trace_id=trace_id,
        evaluator_version="eval-v1",
        judge_model_id="judge-alpha",
        benchmark_passed=True,
        judge_usage={"input_tokens": 100, "output_tokens": 20},
    )
    judge_b = EvaluationResult(
        source_trace_id=trace_id,
        evaluator_version="eval-v1",
        judge_model_id="judge-beta",
        benchmark_passed=False,
        judge_cost=0.002,
    )
    assert judge_a.judge_model_id != judge_b.judge_model_id
    assert judge_a.source_trace_id == judge_b.source_trace_id == trace_id
    assert judge_a.judge_usage.input_tokens == 100  # type: ignore[union-attr]

    pricing_v1 = CostResult(
        source_trace_id=trace_id,
        pricing_version="prices-2026-01",
        execution_cost_usd=0.01,
        total_billed_spend=0.011,
    )
    pricing_v2 = CostResult(
        source_trace_id=trace_id,
        pricing_version="prices-2026-02",
        execution_cost_usd=0.008,
        total_billed_spend=0.009,
        currency="usd",
    )
    assert {pricing_v1.pricing_version, pricing_v2.pricing_version} == {
        "prices-2026-01",
        "prices-2026-02",
    }
    assert pricing_v2.currency == "USD"

    # Raw trajectory remains untouched and carries no derived fields.
    dumped = trajectory.model_dump(mode="json")
    for derived_key in ("judge_cost", "pricing_version", "benchmark_passed", "cost_ledgers"):
        assert derived_key not in dumped
    with pytest.raises(ValidationError):
        CostResult(source_trace_id=trace_id)  # missing pricing_version


def test_attribution_allows_inconclusive_and_rejects_unknown_status() -> None:
    attribution = AttributionResult(
        source_trace_id="b" * 32,
        attributor_version="attr-v1",
        verification_status="inconclusive",
        first_faulty_step=1,
    )
    assert attribution.verification_status == "inconclusive"
    for status in ("rule_supported", "judge_supported", "replay_supported"):
        assert (
            AttributionResult(
                source_trace_id="b" * 32, verification_status=status
            ).verification_status
            == status
        )
    with pytest.raises(ValidationError):
        AttributionResult(source_trace_id="b" * 32, verification_status="guessed")


def test_calibration_metrics_and_replay_models() -> None:
    calibration = CalibrationResult(
        calibration_dataset_id="calib-set-v1",
        eval_bundle_id="f" * 64,
        judge_version="judge-v1",
        confusion_matrix={"tp": 8, "fp": 1, "tn": 9, "fn": 2},
    )
    assert calibration.judge_version == "judge-v1"

    fixed = MetricsResult(
        eval_bundle_id="f" * 64,
        cohort_id="cohort-1",
        cohort_mode="fixed_cohort",
        k=3,
        pass_hat_k=0.5,
        task_coverage_k=0.95,
    )
    available = MetricsResult(
        eval_bundle_id="f" * 64,
        cohort_id="cohort-2",
        cohort_mode="available_case",
        k=1,
    )
    assert fixed.pass_pow_k == fixed.pass_k == 0.5
    assert fixed.task_coverage_k == fixed.coverage == 0.95
    assert available.cohort_mode == "available_case"
    with pytest.raises(ValidationError):
        MetricsResult(eval_bundle_id="f" * 64, cohort_id="c", cohort_mode="best_effort")
    with pytest.raises(ValidationError):
        MetricsResult(eval_bundle_id="f" * 64, cohort_id="c", cohort_mode="fixed_cohort", k=0)

    replay = ReplayRun(
        parent_trace_id="b" * 32,
        replay_trace_id="c" * 32,
        mode="counterfactual_replay",
        replay_from_step=1,
        checkpoint_ref="ckpt://retail-002/1",
    )
    assert replay.source_trace_id == "b" * 32
    assert replay.replay_mode == "counterfactual_replay"
    with pytest.raises(ValidationError):
        ReplayRun(replay_mode="teleport")


# ---------------------------------------------------------------------------
# OTel GenAI bridge (P0-03)
# ---------------------------------------------------------------------------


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
    trace_json = json.loads(spans[0]["attributes"]["agenteval.trace.json"])
    assert trace_json["steps"][0]["content"] == "leaked " + REDACTED_TOKEN
    restored = otel_jsonl_to_trajectory(exported)
    assert restored.steps[0].content == "leaked " + REDACTED_TOKEN


# ---------------------------------------------------------------------------
# CassetteStore dual-backend immutable content-addressed storage
# ---------------------------------------------------------------------------


def _simple_payload() -> dict[str, Any]:
    return {
        "task_id": "retail-002",
        "schema_version": "1.2.0",
        "steps": [{"role": "assistant", "content": "hello"}],
        "tool_outputs": {"get_order": {"status": "ok"}},
    }


def test_json_cassette_put_get_list_and_immutability(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path, backend="json")
    payload = _simple_payload()
    expected_id = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    cassette_id = store.put(payload)
    assert cassette_id == expected_id
    assert compute_cassette_id(payload) == expected_id

    path = tmp_path / f"{expected_id}.eval.json"
    assert path.is_file()
    assert (path.stat().st_mode & 0o777) == 0o444
    assert store.exists(cassette_id)
    assert cassette_id in store
    assert store.list_ids() == [expected_id]
    assert len(store) == 1
    assert list(store) == [expected_id]
    assert store.get(cassette_id) == payload
    assert store.get(path) == payload
    assert store.get(f"sha256:{expected_id}") == payload

    # Re-writing identical immutable content is a no-op.
    assert store.put(payload) == cassette_id

    with pytest.raises(CassetteReadOnlyError):
        store.delete(cassette_id)
    different_id = store.put({"different": True})
    assert different_id != cassette_id
    assert store.get(different_id) == {"different": True}

    readonly = CassetteStore(tmp_path, backend="json", read_only=True)
    with pytest.raises(CassetteReadOnlyError):
        readonly.put({"new": "payload"})
    assert readonly.get(cassette_id) == payload


def test_cassette_write_bad_explicit_key_rejected(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path / "store", backend="json")
    with pytest.raises(CassetteIntegrityError):
        store.put(_simple_payload(), key="0" * 64)
    assert store.list_ids() == []


@pytest.mark.parametrize("backend", ["json", "sqlite"])
def test_cassette_existing_key_with_different_content_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    target: Path = tmp_path / ("cassette.sqlite3" if backend == "sqlite" else "cassettes")
    store = CassetteStore(target, backend=backend)
    cassette_id = store.put(_simple_payload())
    monkeypatch.setattr(store, "_sanitize", lambda payload: ({"different": True}, cassette_id))
    with pytest.raises(CassetteImmutableError):
        store.put({"different": True})


def test_cassette_redacts_before_persisting_and_scan_clean(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path, backend="json", extra_literals=["literal-secret-" + "xyz123"])
    secret = _fake_sk()
    payload = {
        "messages": [{"role": "assistant", "content": "authorization=" + secret}],
        "env": "literal-secret-xyz123",
    }
    cassette_id = store.put(payload)
    content = (tmp_path / f"{cassette_id}.eval.json").read_text(encoding="utf-8")
    assert secret not in content
    assert "literal-secret-xyz123" not in content
    assert REDACTED_TOKEN in content
    redactor = SecretRedactor(extra_literals=["literal-secret-" + "xyz123"])
    redactor.assert_no_secrets(content, context="cassette-test")
    stored = store.get(cassette_id)
    assert secret not in stored["messages"][0]["content"]
    assert REDACTED_TOKEN in stored["messages"][0]["content"]


def test_json_cassette_tamper_is_detected(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path, backend="json")
    payload = _simple_payload()
    cassette_id = store.put(payload)
    path = tmp_path / f"{cassette_id}.eval.json"
    os.chmod(path, 0o644)
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["task_id"] = "tampered-task"
    path.write_text(canonical_json(tampered), encoding="utf-8")

    assert store.verify(cassette_id) is False
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)
    with pytest.raises(CassetteIntegrityError):
        store.verify_all()


def test_sqlite_cassette_put_get_and_tamper_detection(tmp_path: Path) -> None:
    db_path = tmp_path / "cassettes.sqlite3"
    store = CassetteStore(db_path)  # backend inferred from suffix
    assert store.backend == "sqlite"
    payload = _simple_payload()
    cassette_id = store.put(payload)
    assert store.exists(cassette_id)
    assert store.list_ids() == [cassette_id]
    assert store.get(cassette_id) == payload
    assert store.get_model is not None

    # Immutable rewrite is idempotent; missing ids raise not-found.
    assert store.put(payload) == cassette_id
    with pytest.raises(CassetteNotFoundError):
        store.get("1" * 64)

    import sqlite3

    tampered = copy.deepcopy(payload)
    tampered["task_id"] = "evil"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE bundles SET payload = ? WHERE bundle_id = ?",
            (canonical_json(tampered), cassette_id),
        )
    assert store.verify(cassette_id) is False
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)


def test_sqlite_cassette_metadata_tamper_detected(tmp_path: Path) -> None:
    store = CassetteStore.sqlite_store(tmp_path / "c.sqlite")
    cassette_id = store.put(_simple_payload())
    import sqlite3

    with sqlite3.connect(tmp_path / "c.sqlite") as conn:
        conn.execute(
            "UPDATE bundles SET content_hash = ? WHERE bundle_id = ?",
            ("0" * 64, cassette_id),
        )
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)


def test_dual_backend_json_and_sqlite_stay_consistent(tmp_path: Path) -> None:
    store = CassetteStore.dual_store(tmp_path)
    cassette_id = store.put(_simple_payload())
    assert (tmp_path / f"{cassette_id}.eval.json").is_file()
    assert (tmp_path / "cassette.sqlite3").is_file()
    assert store.get(cassette_id) == _simple_payload()
    assert store.list_ids() == [cassette_id]

    # Tampering only the JSON copy is detected on read.
    json_path = tmp_path / f"{cassette_id}.eval.json"
    os.chmod(json_path, 0o644)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["task_id"] = "divergent"
    json_path.write_text(canonical_json(data), encoding="utf-8")
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)


def test_eval_bundle_roundtrip_and_offline_read_via_cassette(tmp_path: Path) -> None:
    bundle = EvalBundle(
        trajectories=[_active_trajectory(), _passive_trajectory()],
        execution_metadata={"fingerprint": "abc"},
        snapshots={"ckpt://retail-002/0": {"step": 0}},
    )
    store = CassetteStore.json_store(tmp_path)
    address = store.put(bundle)
    assert address == bundle.bundle_id
    assert (tmp_path / f"{address}.eval.json").is_file()
    restored = store.get_model(address)
    assert isinstance(restored, EvalBundle)
    assert restored.bundle_id == bundle.bundle_id
    assert len(restored.trajectories) == 2
    assert restored.execution_metadata == {"fingerprint": "abc"}

    # Offline reopen (no write permission) recomputes and verifies content address.
    offline = CassetteStore.json_store(tmp_path, read_only=True)
    assert offline.verify_all() == [address]
    assert offline.get_model(address).bundle_id == address
