"""Canonical TrajectoryIR v1.2.0 and supporting raw execution models.

This module implements the frozen Phase 0.6 protocol.  ``TrajectoryIR`` stores
only immutable execution facts; all evaluation, pricing and attribution results
live in independent derived objects in :mod:`agent_eval_workbench.schemas.results`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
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


class _ImmutableList(list):
    """A list that compares like a list but rejects all mutation."""

    def _reject(self, *_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("This collection is immutable")

    append = extend = insert = pop = remove = clear = sort = reverse = _reject
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _reject

    def __reduce__(self) -> tuple[Any, tuple[list[Any]]]:
        return (self.__class__, (list(self),))

    def __deepcopy__(self, memo: dict[int, Any]) -> _ImmutableList:
        return self.__class__(copy.deepcopy(list(self), memo))


class _StrictRawModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class TraceCapabilities(_StrictRawModel):
    has_environment_state: bool
    has_step_checkpoints: bool
    has_token_usage: bool
    has_cost_ledger: bool
    supports_replay: bool
    supports_actor_attribution: bool


class TokenBreakdown(_StrictRawModel):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    cached_included_in_input: bool = True
    reasoning_included_in_output: bool = True


class ToolCallRecord(_StrictRawModel):
    call_id: str = Field(min_length=1)
    event_order: int | None = Field(default=None, ge=0)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]
    is_mutating: bool | None = None
    idempotency_key: str | None = None


class ToolOutputRecord(_StrictRawModel):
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


class EnvStateSnapshotRef(_StrictRawModel):
    snapshot_id: str = Field(min_length=1)
    state_hash: str = Field(pattern=r"^[0-9a-fA-F]{16,128}$")
    summary: dict[str, Any]


class StepErrorInfo(_StrictRawModel):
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


class AgentMeta(_StrictRawModel):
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


class HarnessTelemetry(_StrictRawModel):
    prefix_cache_hit_rate: float | None = Field(default=None, ge=0, le=1)
    static_prefix_hash_stable: bool | None = None
    compaction_events: int = Field(default=0, ge=0)
    offloaded_artifacts: int = Field(default=0, ge=0)
    memory_isolation_mode: Literal["clean_room", "continual_ablation"] | None = None
    circuit_breaker_triggered: str | None = None


class SimulatorMeta(_StrictRawModel):
    model_name: str | None = Field(default=None, min_length=1)
    temperature: float | None = None
    prompt_version: str | None = Field(default=None, min_length=1)


class UsageLedgers(_StrictRawModel):
    agent: TokenBreakdown
    simulator: TokenBreakdown
    infra_retries: TokenBreakdown | None = None


class RuntimeCostSnapshot(_StrictRawModel):
    pricing_version: str = Field(min_length=1)
    currency: Literal["USD"]
    agent_cost_usd: float = Field(ge=0)
    simulator_cost_usd: float | None = Field(default=None, ge=0)
    infra_retry_cost_usd: float | None = Field(default=None, ge=0)


class StepRecord(_StrictRawModel):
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

    @model_validator(mode="after")
    def _freeze_collections(self) -> StepRecord:
        object.__setattr__(self, "tool_calls", _ImmutableList(self.tool_calls))
        object.__setattr__(self, "tool_outputs", _ImmutableList(self.tool_outputs))
        return self


class TrajectoryIR(_StrictRawModel):
    schema_version: Literal["1.2.0"] = SCHEMA_VERSION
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
                joined = ", ".join(forbidden)
                raise ValueError(f"Derived fields are forbidden on raw TrajectoryIR: {joined}")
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
                if agent.input_tokens is None:
                    errors.append(
                        "usage_ledgers.agent.input_tokens is required when "
                        "capabilities.has_token_usage is true"
                    )
                if agent.output_tokens is None:
                    errors.append(
                        "usage_ledgers.agent.output_tokens is required when "
                        "capabilities.has_token_usage is true"
                    )

        if caps.has_cost_ledger:
            if self.runtime_cost_snapshot is None:
                errors.append(
                    "runtime_cost_snapshot is required when capabilities.has_cost_ledger is true"
                )

        if caps.supports_replay and not caps.has_step_checkpoints:
            errors.append(
                "capabilities.has_step_checkpoints must be true when "
                "capabilities.supports_replay is true"
            )

        if caps.has_step_checkpoints:
            if not self.steps:
                errors.append(
                    "non-empty steps with checkpoint_ref are required when "
                    "capabilities.has_step_checkpoints is true"
                )
            else:
                for index, step in enumerate(self.steps):
                    if not step.checkpoint_ref:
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

        object.__setattr__(self, "steps", _ImmutableList(self.steps))
        return self

    @property
    def checkpoint_refs(self) -> tuple[str, ...]:
        return tuple(step.checkpoint_ref for step in self.steps if step.checkpoint_ref is not None)

    def missing_checkpoint_refs(self, checkpoint_index: Any) -> list[str]:
        """Return referenced checkpoints absent from an index/store."""

        missing: list[str] = []
        for ref in self.checkpoint_refs:
            if not _index_contains(checkpoint_index, ref):
                missing.append(ref)
        return missing

    def verify_checkpoint_refs(self, checkpoint_index: Any) -> None:
        """Raise if any declared ``checkpoint_ref`` is absent from ``checkpoint_index``."""

        missing = self.missing_checkpoint_refs(checkpoint_index)
        if missing:
            raise ValueError(
                "Missing checkpoint_ref entries in checkpoint store: " + ", ".join(missing)
            )

    # Aliases used by callers that prefer validation-oriented naming.
    assert_checkpoint_refs = verify_checkpoint_refs
    validate_checkpoint_refs = verify_checkpoint_refs

    def check_checkpoint_refs(self, checkpoint_index: Any) -> bool:
        return not self.missing_checkpoint_refs(checkpoint_index)


def _index_contains(checkpoint_index: Any, ref: str) -> bool:
    if checkpoint_index is None:
        return False
    for method_name in ("has", "exists", "contains", "__contains__"):
        method = getattr(checkpoint_index, method_name, None)
        if callable(method):
            try:
                return bool(method(ref))
            except TypeError:
                continue
    if isinstance(checkpoint_index, Iterable) and not isinstance(checkpoint_index, (str, bytes)):
        return ref in set(checkpoint_index)
    return False


class ExecutionSpec(_StrictRawModel):
    """Canonical execution identity inputs for ``execution_fingerprint``."""

    dataset_commit_sha: str | None = None
    benchmark: str | None = None
    domain: str | None = None
    task_id_set_sha256: str | None = None
    model_name: str | None = None
    sampling_params_json: str | None = None
    system_prompt_sha256: str | None = None
    adapter_type: str | None = None
    adapter_version: str | None = None
    agent_code_version: str | None = None
    harness_spec_sha256: str | None = None
    fault_policy_sha256: str | None = None
    simulator_model: str | None = None
    simulator_prompt_version: str | None = None
    tool_schema_sha256: str | None = None
    env_version: str | None = None
    external_kb_version: str | None = None
    seed: int | None = None

    _FINGERPRINT_FIELDS: tuple[str, ...] = (
        "dataset_commit_sha",
        "benchmark",
        "domain",
        "task_id_set_sha256",
        "model_name",
        "sampling_params_json",
        "system_prompt_sha256",
        "adapter_type",
        "adapter_version",
        "agent_code_version",
        "harness_spec_sha256",
        "fault_policy_sha256",
        "simulator_model",
        "simulator_prompt_version",
        "tool_schema_sha256",
        "env_version",
        "external_kb_version",
        "seed",
    )

    @field_validator("sampling_params_json", mode="before")
    @classmethod
    def _canonicalize_sampling_params(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return canonical_json(value)
        if isinstance(value, (list, tuple)):
            return canonical_json(list(value))
        return value

    def compute_execution_fingerprint(self) -> str:
        values = [getattr(self, name) for name in self._FINGERPRINT_FIELDS]
        payload = canonical_json(values).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def execution_fingerprint(self) -> str:
        return self.compute_execution_fingerprint()


ExperimentSpec = ExecutionSpec


class TrialKey(_StrictRawModel):
    task_id: str = Field(min_length=1)
    trial_index: int = Field(ge=0)
    benchmark: str | None = None
    domain: str | None = None
    seed: int | None = None

    @property
    def key(self) -> str:
        return f"{self.task_id}:{self.trial_index}"

    def as_key(self) -> str:
        return self.key


class EvalBundle(_StrictRawModel):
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
    def _compute_content_id(self) -> EvalBundle:
        object.__setattr__(self, "trajectories", _ImmutableList(self.trajectories))
        computed = self.compute_bundle_id()
        if self.bundle_id is None:
            object.__setattr__(self, "bundle_id", computed)
        elif self.bundle_id != computed:
            raise ValueError("bundle_id must equal the SHA-256 content address of the bundle")
        return self

    def compute_bundle_id(self) -> str:
        content = self.model_dump(mode="json", exclude={"bundle_id"})
        return hashlib.sha256(canonical_json(content).encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    """Stable, compact JSON encoding used for all content hashes."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def compute_execution_fingerprint(spec: ExecutionSpec) -> str:
    if not isinstance(spec, ExecutionSpec):
        raise TypeError("spec must be an ExecutionSpec")
    return spec.compute_execution_fingerprint()


_RAW_TRAJECTORY_IR_SCHEMA = r"""{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://agenteval.dev/schemas/trajectory-ir.v1_2.json",
  "title": "TrajectoryIR",
  "type": "object",
  "required": [
    "schema_version",
    "trace_id",
    "task_id",
    "benchmark",
    "domain",
    "trial_index",
    "seed",
    "capabilities",
    "agent_meta",
    "steps",
    "status"
  ],
  "properties": {
    "schema_version": { "const": "1.2.0" },
    "trace_id": { "type": "string", "minLength": 16 },
    "execution_fingerprint": {
      "type": ["string", "null"],
      "minLength": 8,
      "description": "SHA-256 of canonical ExecutionSpec"
    },
    "parent_trace_id": { "type": ["string", "null"] },
    "replay_mode": { "enum": [null, "exact_replay", "stateful_resume", "counterfactual_replay"] },
    "replay_from_step": { "type": ["integer", "null"], "minimum": 0 },
    "task_id": { "type": "string", "minLength": 1 },
    "benchmark": { "enum": ["tau2-bench", "who-and-when", "custom"] },
    "domain": { "type": "string", "minLength": 1 },
    "trial_index": { "type": "integer", "minimum": 0 },
    "seed": { "type": "integer" },
    "cache_bypassed": { "type": ["boolean", "null"] },
    "capabilities": { "$ref": "#/$defs/TraceCapabilities" },
    "agent_meta": {
      "type": "object",
      "required": ["adapter_type", "agent_id", "model_name"],
      "properties": {
        "adapter_type": {
          "enum": [
            "harness", "reference", "callable", "langgraph", "openai_agents",
            "subprocess_stdio", "subprocess_http", "passive_otel", "passive_messages"
          ]
        },
        "adapter_version": { "type": ["string", "null"] },
        "agent_id": { "type": "string", "minLength": 1 },
        "model_name": { "type": "string", "minLength": 1 },
        "temperature": { "type": ["number", "null"] },
        "system_prompt_sha256": { "type": ["string", "null"] },
        "harness_name": { "type": ["string", "null"] },
        "harness_spec_sha256": { "type": ["string", "null"] }
      }
    },
    "harness_telemetry": {
      "type": ["object", "null"],
      "properties": {
        "prefix_cache_hit_rate": { "type": ["number", "null"], "minimum": 0, "maximum": 1 },
        "static_prefix_hash_stable": { "type": ["boolean", "null"] },
        "compaction_events": { "type": "integer", "minimum": 0 },
        "offloaded_artifacts": { "type": "integer", "minimum": 0 },
        "memory_isolation_mode": { "enum": ["clean_room", "continual_ablation"] },
        "circuit_breaker_triggered": { "type": ["string", "null"] }
      }
    },
    "simulator_meta": {
      "type": ["object", "null"],
      "properties": {
        "model_name": { "type": "string", "minLength": 1 },
        "temperature": { "type": "number" },
        "prompt_version": { "type": "string", "minLength": 1 }
      }
    },
    "steps": {
      "type": "array",
      "items": { "$ref": "#/$defs/StepRecord" }
    },
    "initial_state_hash": { "type": ["string", "null"], "minLength": 1 },
    "terminal_state_hash": { "type": ["string", "null"], "minLength": 1 },
    "usage_ledgers": {
      "type": ["object", "null"],
      "required": ["agent", "simulator"],
      "properties": {
        "agent": { "$ref": "#/$defs/TokenBreakdown" },
        "simulator": { "$ref": "#/$defs/TokenBreakdown" },
        "infra_retries": { "anyOf": [{ "$ref": "#/$defs/TokenBreakdown" }, { "type": "null" }] }
      }
    },
    "runtime_cost_snapshot": {
      "type": ["object", "null"],
      "required": ["pricing_version", "currency", "agent_cost_usd"],
      "properties": {
        "pricing_version": { "type": "string", "minLength": 1 },
        "currency": { "const": "USD" },
        "agent_cost_usd": { "type": "number", "minimum": 0 },
        "simulator_cost_usd": { "type": ["number", "null"], "minimum": 0 },
        "infra_retry_cost_usd": { "type": ["number", "null"], "minimum": 0 }
      }
    },
    "status": {
      "enum": [
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault"
      ]
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_environment_state": { "const": true } },
            "required": ["has_environment_state"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["initial_state_hash", "terminal_state_hash"],
        "properties": {
          "initial_state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" },
          "terminal_state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_token_usage": { "const": true } },
            "required": ["has_token_usage"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["usage_ledgers"],
        "properties": {
          "usage_ledgers": {
            "type": "object",
            "required": ["agent"],
            "properties": {
              "agent": {
                "type": "object",
                "required": ["input_tokens", "output_tokens"],
                "properties": {
                  "input_tokens": { "type": "integer", "minimum": 0 },
                  "output_tokens": { "type": "integer", "minimum": 0 }
                }
              }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_cost_ledger": { "const": true } },
            "required": ["has_cost_ledger"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["runtime_cost_snapshot"],
        "properties": {
          "runtime_cost_snapshot": {
            "type": "object",
            "required": ["pricing_version", "currency", "agent_cost_usd"],
            "properties": {
              "agent_cost_usd": { "type": "number", "minimum": 0 }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "supports_replay": { "const": true } },
            "required": ["supports_replay"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "properties": {
          "capabilities": {
            "properties": { "has_step_checkpoints": { "const": true } },
            "required": ["has_step_checkpoints"]
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_step_checkpoints": { "const": true } },
            "required": ["has_step_checkpoints"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "properties": {
          "steps": {
            "type": "array",
            "minItems": 1,
            "items": {
              "required": ["checkpoint_ref"],
              "properties": {
                "checkpoint_ref": { "type": "string", "minLength": 1 }
              }
            }
          }
        }
      }
    }
  ],
  "$defs": {
    "TraceCapabilities": {
      "type": "object",
      "required": [
        "has_environment_state",
        "has_step_checkpoints",
        "has_token_usage",
        "has_cost_ledger",
        "supports_replay",
        "supports_actor_attribution"
      ],
      "properties": {
        "has_environment_state": { "type": "boolean" },
        "has_step_checkpoints": { "type": "boolean" },
        "has_token_usage": { "type": "boolean" },
        "has_cost_ledger": { "type": "boolean" },
        "supports_replay": { "type": "boolean" },
        "supports_actor_attribution": { "type": "boolean" }
      }
    },
    "TokenBreakdown": {
      "type": "object",
      "required": [
        "input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens",
        "cached_included_in_input", "reasoning_included_in_output"
      ],
      "properties": {
        "input_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "output_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "cached_input_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "reasoning_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "cached_included_in_input": { "type": "boolean", "default": true },
        "reasoning_included_in_output": { "type": "boolean", "default": true }
      }
    },
    "StepRecord": {
      "type": "object",
      "required": ["step_index", "span_id", "actor_type", "actor_id", "role"],
      "properties": {
        "step_index": { "type": "integer", "minimum": 0 },
        "source_step_index": { "type": ["integer", "string", "null"] },
        "span_id": { "type": "string", "minLength": 8 },
        "actor_type": { "enum": ["system", "user_simulator", "human_user", "agent", "tool_env"] },
        "actor_id": { "type": "string", "minLength": 1 },
        "role": { "enum": ["system", "user", "assistant", "tool"] },
        "content": { "type": ["string", "null"] },
        "reasoning_summary": { "type": ["string", "null"] },
        "tool_calls": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "arguments"],
            "properties": {
              "call_id": { "type": "string", "minLength": 1 },
              "event_order": { "type": ["integer", "null"], "minimum": 0 },
              "tool_name": { "type": "string", "minLength": 1 },
              "arguments": { "type": "object" },
              "is_mutating": { "type": ["boolean", "null"] },
              "idempotency_key": { "type": ["string", "null"] }
            }
          }
        },
        "tool_outputs": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "status", "output"],
            "properties": {
              "call_id": { "type": "string", "minLength": 1 },
              "event_order": { "type": ["integer", "null"], "minimum": 0 },
              "tool_name": { "type": "string", "minLength": 1 },
              "status": { "enum": ["ok", "tool_error", "injected_fault"] },
              "commit_status": {
                "enum": [null, "not_mutating", "committed", "commit_unknown", "not_committed"]
              },
              "output": {},
              "injected_fault_type": {
                "enum": [null, "timeout", "http_503", "corrupted_payload", "rate_limit_429"]
              }
            }
          }
        },
        "pre_state_snapshot": {
          "anyOf": [{ "$ref": "#/$defs/EnvStateSnapshotRef" }, { "type": "null" }]
        },
        "post_state_snapshot": {
          "anyOf": [{ "$ref": "#/$defs/EnvStateSnapshotRef" }, { "type": "null" }]
        },
        "checkpoint_ref": { "type": ["string", "null"] },
        "started_at_ms": { "type": ["number", "null"] },
        "duration_ms": { "type": ["number", "null"], "minimum": 0 },
        "tokens": { "anyOf": [{ "$ref": "#/$defs/TokenBreakdown" }, { "type": "null" }] },
        "error": {
          "type": ["object", "null"],
          "properties": {
            "category": {
              "enum": [
                "infra_error",
                "tool_schema_error",
                "tool_execution_error",
                "injected_env_fault",
                "guardrail_violation",
                "simulator_or_env_fault"
              ]
            },
            "code": { "type": "string" },
            "message": { "type": "string" },
            "retryable": { "type": "boolean" }
          }
        }
      }
    },
    "EnvStateSnapshotRef": {
      "type": "object",
      "required": ["snapshot_id", "state_hash", "summary"],
      "properties": {
        "snapshot_id": { "type": "string", "minLength": 1 },
        "state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" },
        "summary": { "type": "object" }
      }
    }
  }
}"""
TRAJECTORY_IR_SCHEMA: dict[str, Any] = json.loads(_RAW_TRAJECTORY_IR_SCHEMA)
TRAJECTORY_IR_JSON_SCHEMA = TRAJECTORY_IR_SCHEMA


def export_trajectory_ir_json_schema() -> dict[str, Any]:
    """Return a defensive copy of the frozen Draft 2020-12 TrajectoryIR schema."""

    return copy.deepcopy(TRAJECTORY_IR_SCHEMA)
