"""Execution identity and immutable EvalBundle container models."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, ClassVar
from urllib.parse import quote

from pydantic import Field, field_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle


class ExecutionSpec(StrictImmutableModel):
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

    _FINGERPRINT_FIELDS: ClassVar[tuple[str, ...]] = (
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
        if value is None:
            return None
        if isinstance(value, Mapping):
            return canonical_json(value)
        if isinstance(value, (list, tuple)):
            return canonical_json(list(value))
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError("sampling_params_json must contain valid JSON") from exc
            return canonical_json(parsed)
        return value

    def compute_execution_fingerprint(self) -> str:
        values = [getattr(self, name) for name in self._FINGERPRINT_FIELDS]
        payload = canonical_json(values).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def execution_fingerprint(self) -> str:
        return self.compute_execution_fingerprint()


ExperimentSpec = ExecutionSpec


class TrialKey(StrictImmutableModel):
    task_id: str = Field(min_length=1)
    trial_index: int = Field(ge=0)
    benchmark: str | None = None
    domain: str | None = None
    seed: int | None = None
    execution_fingerprint: str | None = None

    @property
    def key(self) -> str:
        base = f"{self.task_id}:{self.trial_index}"
        scope: list[str] = []
        if self.benchmark is not None:
            scope.append(f"benchmark={quote(self.benchmark, safe='')}")
        if self.domain is not None:
            scope.append(f"domain={quote(self.domain, safe='')}")
        if self.seed is not None:
            scope.append(f"seed={self.seed}")
        if self.execution_fingerprint is not None:
            scope.append(f"execution_fingerprint={quote(self.execution_fingerprint, safe='')}")
        if not scope:
            return base
        return "|".join([base, *scope])

    def as_key(self) -> str:
        return self.key


def compute_execution_fingerprint(spec: ExecutionSpec) -> str:
    if not isinstance(spec, ExecutionSpec):
        raise TypeError("spec must be an ExecutionSpec")
    return spec.compute_execution_fingerprint()


__all__ = [
    "EvalBundle",
    "ExecutionSpec",
    "ExperimentSpec",
    "TrialKey",
    "compute_execution_fingerprint",
]
