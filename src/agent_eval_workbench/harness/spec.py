"""Declarative, immutable harness policy specifications and YAML loading."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json

ContextStrategy = Literal["raw_append", "sliding_window", "entity_anchored_compaction"]
MemoryIsolationMode = Literal["clean_room", "continual_ablation"]

DEFAULT_PROTECTED_ENTITY_PATTERNS: tuple[str, ...] = (
    r"#[A-Z]\d{4,}\b",
    r"\b(?:user|account|customer)[ _-]?id\s*[:=]\s*[A-Za-z0-9_.-]{2,}",
    r"\border(?:[ _-]?id)?\s*[:=#]\s*[A-Za-z0-9_-]{2,}\b",
    r"\b(?:user|usr|account|customer|order)[ _-]?\d{3,}\b",
    r"\b(?:reservation|booking|confirmation)[ _-]?(?:id|code|number|no)\s*[:=#]?\s*"
    r"[A-Za-z0-9_-]{3,}\b",
)


class ContextPolicySpec(StrictImmutableModel):
    strategy: ContextStrategy
    max_messages: int = Field(ge=2)
    max_chars: int = Field(ge=256)
    offload_threshold_chars: int = Field(ge=128)
    enforce_static_prefix: bool = True
    protected_entity_patterns: tuple[str, ...] = DEFAULT_PROTECTED_ENTITY_PATTERNS

    @field_validator("protected_entity_patterns", mode="before")
    @classmethod
    def _coerce_patterns(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(value)
        return value

    @field_validator("protected_entity_patterns")
    @classmethod
    def _validate_patterns(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            if not pattern.strip():
                raise ValueError("protected entity pattern must not be empty")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid protected entity pattern {pattern!r}: {exc}") from exc
        return patterns


class MemoryPolicySpec(StrictImmutableModel):
    isolation_mode: MemoryIsolationMode = "clean_room"
    enable_l1_working: bool = True
    enable_l2_semantic: bool = True
    enable_l3_procedural: bool = False


class ToolPolicySpec(StrictImmutableModel):
    enable_schema_validation: bool = True
    enable_risk_gate: bool = True
    enable_idempotency_guard: bool = True
    deferred_discovery: bool = False


class RuntimePolicySpec(StrictImmutableModel):
    max_steps: int = Field(default=20, ge=1)
    max_wall_time_s: float = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    max_agent_cost_usd: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    loop_stall_threshold: int = Field(default=3, ge=2)


class HarnessSpec(StrictImmutableModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    context: ContextPolicySpec
    memory: MemoryPolicySpec = Field(default_factory=MemoryPolicySpec)
    tools: ToolPolicySpec = Field(default_factory=ToolPolicySpec)
    runtime: RuntimePolicySpec = Field(default_factory=RuntimePolicySpec)

    def compute_spec_sha256(self) -> str:
        payload = canonical_json(self.model_dump(mode="json"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def spec_sha256(self) -> str:
        return self.compute_spec_sha256()

    @classmethod
    def from_yaml(cls, path: str | Path) -> HarnessSpec:
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("harness spec YAML must define a mapping at the top level")
        return cls.model_validate(dict(raw))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=True, allow_unicode=True)


__all__ = [
    "DEFAULT_PROTECTED_ENTITY_PATTERNS",
    "ContextPolicySpec",
    "ContextStrategy",
    "HarnessSpec",
    "MemoryIsolationMode",
    "MemoryPolicySpec",
    "RuntimePolicySpec",
    "ToolPolicySpec",
]
