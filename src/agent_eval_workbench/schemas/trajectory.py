"""Canonical TrajectoryIR v1.2.0 and supporting raw execution models."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, Literal

from pydantic import AliasChoices, Field, model_serializer, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, content_id
from agent_eval_workbench.schemas.primitives import canonical_json as canonical_json
from agent_eval_workbench.schemas.trajectory_schema import (
    TRAJECTORY_IR_JSON_SCHEMA,
    TRAJECTORY_IR_SCHEMA,
    export_trajectory_ir_json_schema,
)

SCHEMA_VERSION = "1.2.0"
_FORBIDDEN_DERIVED_FIELDS = frozenset(
    {
        "terminal_state_diff",
        "cost_ledgers",
        "judge_cost",
        "pricing_version",
        "token_ledgers",
    }
)
_STATE_HASH_RE = re.compile(r"^[0-9a-fA-F]{16,128}$")


class TraceCapabilities(StrictImmutableModel):
    has_environment_state: bool
    has_step_checkpoints: bool
    has_token_usage: bool
    has_cost_ledger: bool
    supports_replay: bool
    supports_actor_attribution: bool


class TokenBreakdown(StrictImmutableModel):
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)
    cached_input_tokens: int | None = Field(ge=0)
    reasoning_tokens: int | None = Field(ge=0)
    cached_included_in_input: bool
    reasoning_included_in_output: bool


class ToolCallRecord(StrictImmutableModel):
    call_id: str = Field(min_length=1)
    event_order: int | None = Field(default=None, ge=0)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]
    is_mutating: bool | None = None
    idempotency_key: str | None = None


class ToolOutputRecord(StrictImmutableModel):
    call_id: str = Field(min_length=1)
    event_order: int | None = Field(default=None, ge=0)
    tool_name: str = Field(min_length=1)
    status: Literal["ok", "tool_error", "injected_fault"]
    commit_status: Literal[None, "not_mutating", "committed", "commit_unknown", "not_committed"] = (
        None
    )
    output: Any
    injected_fault_type: Literal[
        None, "timeout", "http_503", "corrupted_payload", "rate_limit_429"
    ] = None


class EnvStateSnapshotRef(StrictImmutableModel):
    snapshot_id: str = Field(min_length=1)
    state_hash: str = Field(pattern=r"^[0-9a-fA-F]{16,128}$")
    summary: dict[str, Any]


class StepErrorInfo(StrictImmutableModel):
    _NON_NULLABLE_OPTIONAL_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"category", "code", "message", "retryable"}
    )
    _OMIT_NONE_FIELDS = _NON_NULLABLE_OPTIONAL_FIELDS

    category: (
        Literal[
            "infra_error",
            "tool_schema_error",
            "tool_execution_error",
            "injected_env_fault",
            "guardrail_violation",
            "simulator_or_env_fault",
        ]
        | None
    ) = None
    code: str | None = None
    message: str | None = None
    retryable: bool | None = None


class AgentMeta(StrictImmutableModel):
    adapter_type: Literal[
        "harness",
        "reference",
        "callable",
        "langgraph",
        "openai_agents",
        "subprocess_stdio",
        "subprocess_http",
        "passive_otel",
        "passive_messages",
    ]
    adapter_version: str | None = None
    agent_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    temperature: float | None = None
    system_prompt_sha256: str | None = None
    harness_name: str | None = None
    harness_spec_sha256: str | None = None


class HarnessTelemetry(StrictImmutableModel):
    _NON_NULLABLE_OPTIONAL_FIELDS: ClassVar[frozenset[str]] = frozenset({"memory_isolation_mode"})
    _OMIT_NONE_FIELDS = _NON_NULLABLE_OPTIONAL_FIELDS

    prefix_cache_hit_rate: float | None = Field(default=None, ge=0, le=1)
    static_prefix_hash_stable: bool | None = None
    compaction_events: int | None = Field(default=None, ge=0)
    offloaded_artifacts: int | None = Field(default=None, ge=0)
    memory_isolation_mode: Literal["clean_room", "continual_ablation"] | None = None
    circuit_breaker_triggered: str | None = None


class SimulatorMeta(StrictImmutableModel):
    _NON_NULLABLE_OPTIONAL_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"model_name", "temperature", "prompt_version"}
    )
    _OMIT_NONE_FIELDS = _NON_NULLABLE_OPTIONAL_FIELDS

    model_name: str | None = Field(default=None, min_length=1)
    temperature: float | None = None
    prompt_version: str | None = Field(default=None, min_length=1)


class UsageLedgers(StrictImmutableModel):
    agent: TokenBreakdown
    simulator: TokenBreakdown
    infra_retries: TokenBreakdown | None = None


class RuntimeCostSnapshot(StrictImmutableModel):
    pricing_version: str = Field(min_length=1)
    currency: Literal["USD"]
    agent_cost_usd: float = Field(ge=0)
    simulator_cost_usd: float | None = Field(default=None, ge=0)
    infra_retry_cost_usd: float | None = Field(default=None, ge=0)


class StepRecord(StrictImmutableModel):
    step_index: int = Field(ge=0)
    source_step_index: int | str | None = None
    span_id: str = Field(min_length=8)
    actor_type: Literal["system", "user_simulator", "human_user", "agent", "tool_env"]
    actor_id: str = Field(min_length=1)
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    reasoning_summary: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    tool_outputs: list[ToolOutputRecord] = Field(default_factory=list)
    pre_state_snapshot: EnvStateSnapshotRef | None = None
    post_state_snapshot: EnvStateSnapshotRef | None = None
    checkpoint_ref: str | None = None
    started_at_ms: float | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    tokens: TokenBreakdown | None = None
    error: StepErrorInfo | None = None


class TrajectoryIR(StrictImmutableModel):
    schema_version: Literal["1.2.0"]
    trace_id: str = Field(min_length=16)
    execution_fingerprint: str | None = Field(default=None, min_length=8)
    parent_trace_id: str | None = None
    replay_mode: Literal[None, "exact_replay", "stateful_resume", "counterfactual_replay"] = None
    replay_from_step: int | None = Field(default=None, ge=0)
    task_id: str = Field(min_length=1)
    benchmark: Literal["tau2-bench", "who-and-when", "custom"]
    domain: str = Field(min_length=1)
    trial_index: int = Field(ge=0)
    seed: int
    cache_bypassed: bool | None = None
    capabilities: TraceCapabilities
    agent_meta: AgentMeta
    harness_telemetry: HarnessTelemetry | None = None
    simulator_meta: SimulatorMeta | None = None
    steps: list[StepRecord]
    initial_state_hash: str | None = Field(default=None, min_length=1)
    terminal_state_hash: str | None = Field(default=None, min_length=1)
    usage_ledgers: UsageLedgers | None = None
    runtime_cost_snapshot: RuntimeCostSnapshot | None = None
    status: Literal[
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault",
    ]

    @model_validator(mode="before")
    @classmethod
    def _reject_derived_fields(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            forbidden = sorted(_FORBIDDEN_DERIVED_FIELDS.intersection(value.keys()))
            if forbidden:
                forbidden_list = ", ".join(forbidden)
                raise ValueError(
                    f"Derived fields are forbidden on raw TrajectoryIR: {forbidden_list}"
                )
        return value

    @model_validator(mode="after")
    def _validate_capability_gate_and_invariants(self) -> TrajectoryIR:
        caps = self.capabilities
        errors: list[str] = []

        if caps.has_environment_state:
            for name in ("initial_state_hash", "terminal_state_hash"):
                state_hash = getattr(self, name)
                if state_hash is None:
                    errors.append(
                        f"{name} is required when capabilities.has_environment_state is true"
                    )
                elif not _STATE_HASH_RE.fullmatch(state_hash):
                    errors.append(
                        f"{name} must be a 16-128 character hexadecimal state hash "
                        "when capabilities.has_environment_state is true"
                    )

        if caps.has_token_usage:
            if self.usage_ledgers is None:
                errors.append("usage_ledgers is required when capabilities.has_token_usage is true")
            else:
                agent = self.usage_ledgers.agent
                for name in ("input_tokens", "output_tokens"):
                    if getattr(agent, name) is None:
                        errors.append(
                            f"usage_ledgers.agent.{name} is required when "
                            "capabilities.has_token_usage is true"
                        )

        if caps.has_cost_ledger and self.runtime_cost_snapshot is None:
            errors.append(
                "runtime_cost_snapshot is required when capabilities.has_cost_ledger is true"
            )

        if caps.supports_replay and not caps.has_step_checkpoints:
            errors.append(
                "capabilities.has_step_checkpoints must be true when "
                "capabilities.supports_replay is true"
            )

        for index, step in enumerate(self.steps):
            ref = step.checkpoint_ref
            if ref is not None and not ref.strip():
                errors.append(f"steps[{index}].checkpoint_ref must be non-empty when present")

        if caps.has_step_checkpoints:
            if not self.steps:
                errors.append(
                    "non-empty steps with checkpoint_ref are required when "
                    "capabilities.has_step_checkpoints is true"
                )
            else:
                for index, step in enumerate(self.steps):
                    if step.checkpoint_ref is None or not step.checkpoint_ref.strip():
                        errors.append(
                            f"steps[{index}].checkpoint_ref must be non-empty when "
                            "capabilities.has_step_checkpoints is true"
                        )

        indices = [step.step_index for step in self.steps]
        if len(set(indices)) != len(indices):
            errors.append("steps[*].step_index values must be unique")
        if indices != sorted(indices):
            errors.append("steps[*].step_index values must be strictly increasing")

        call_ids = [call.call_id for step in self.steps for call in step.tool_calls]
        if len(set(call_ids)) != len(call_ids):
            errors.append("tool_calls[*].call_id values must be unique within a trace")

        if errors:
            raise ValueError("; ".join(errors))
        return self

    @property
    def checkpoint_refs(self) -> tuple[str, ...]:
        return tuple(step.checkpoint_ref for step in self.steps if step.checkpoint_ref is not None)

    def missing_checkpoint_refs(self, checkpoint_index: Any) -> list[str]:
        """Return referenced checkpoints absent from an index/store."""

        return [ref for ref in self.checkpoint_refs if not _index_contains(checkpoint_index, ref)]

    def check_checkpoint_refs(self, checkpoint_index: Any) -> bool:
        """Return whether every declared ``checkpoint_ref`` exists in the index."""

        return not self.missing_checkpoint_refs(checkpoint_index)

    def verify_checkpoint_refs(self, checkpoint_index: Any) -> None:
        """Raise if any declared ``checkpoint_ref`` is absent from ``checkpoint_index``."""

        missing = self.missing_checkpoint_refs(checkpoint_index)
        if missing:
            raise ValueError(
                "Missing checkpoint_ref entries in checkpoint store: " + ", ".join(missing)
            )

    validate_checkpoint_refs = verify_checkpoint_refs


class EvalBundle(StrictImmutableModel):
    trajectories: list[TrajectoryIR] = Field(
        validation_alias=AliasChoices("trajectories", "traces", "trajectory_irs")
    )
    snapshots: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("snapshots", "state_snapshots"),
    )
    cassette: Any = None
    artifacts: list[Any] | dict[str, Any] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    bundle_id: str | None = None

    @model_validator(mode="after")
    def _validate_bundle_id(self) -> EvalBundle:
        computed = self.compute_bundle_id()
        if self.bundle_id is None:
            object.__setattr__(self, "bundle_id", computed)
        elif self.bundle_id != computed:
            raise ValueError("bundle_id must equal the SHA-256 content address of the bundle")
        if "snapshots" in self.model_fields_set:
            if any(value is None for value in self.snapshots.values()):
                raise ValueError("snapshots entries must be non-None")
            for trajectory in self.trajectories:
                trajectory.verify_checkpoint_refs(self.snapshots)
        return self

    @model_serializer(mode="wrap")
    def _serialize_bundle(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and "snapshots" not in self.model_fields_set:
            data.pop("snapshots", None)
        return data

    def compute_bundle_id(self) -> str:
        content = self.model_dump(mode="json", exclude={"bundle_id"})
        return content_id(content)


def _index_contains(checkpoint_index: Any, ref: str) -> bool:
    if checkpoint_index is None:
        return False
    for method_name in ("has", "exists", "contains"):
        method = getattr(checkpoint_index, method_name, None)
        if callable(method):
            return bool(method(ref))
    if isinstance(checkpoint_index, Mapping):
        return checkpoint_index.get(ref) is not None
    if isinstance(checkpoint_index, Iterable) and not isinstance(checkpoint_index, (str, bytes)):
        return ref in checkpoint_index
    return False


__all__ = [
    "AgentMeta",
    "EvalBundle",
    "EnvStateSnapshotRef",
    "HarnessTelemetry",
    "RuntimeCostSnapshot",
    "SCHEMA_VERSION",
    "SimulatorMeta",
    "StepErrorInfo",
    "StepRecord",
    "TRAJECTORY_IR_JSON_SCHEMA",
    "TRAJECTORY_IR_SCHEMA",
    "TokenBreakdown",
    "ToolCallRecord",
    "ToolOutputRecord",
    "TraceCapabilities",
    "TrajectoryIR",
    "UsageLedgers",
    "export_trajectory_ir_json_schema",
]
