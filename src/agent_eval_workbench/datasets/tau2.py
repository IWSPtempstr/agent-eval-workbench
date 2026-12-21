"""Tau2 dataset loading, task models, and subset-aware metadata construction."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_serializer, model_validator

from agent_eval_workbench.datasets.tau2_reward import (
    BenchmarkRewardEvaluation,
    BenchmarkRewardPolicy,
    RewardBasis,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json


class SuiteType(StrEnum):
    BASE = "base"
    STRESS = "stress"


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("expected a sequence")
    return tuple(value)


def _manifest_sha256(task_dicts: Sequence[Mapping[str, Any]]) -> str:
    manifest = sorted(
        (dict(item) for item in task_dicts), key=lambda item: str(item.get("task_id", ""))
    )
    return hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()


class DatasetMetadata(StrictImmutableModel):
    suite_type: SuiteType
    dataset_version: str = Field(min_length=1)
    split: str = Field(min_length=1)
    sampling_policy: str = Field(min_length=1)
    sampling_seed: int | None = None
    task_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("suite_type", mode="before")
    @classmethod
    def _coerce_suite_type(cls, value: Any) -> Any:
        if isinstance(value, str) and not isinstance(value, SuiteType):
            return SuiteType(value)
        return value


class ReferenceAction(StrictImmutableModel):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]


class Tau2Task(StrictImmutableModel):
    task_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    suite_type: SuiteType
    reward_basis: tuple[RewardBasis, ...] = Field(min_length=1)
    user_instructions: str
    hidden_instructions: str | None = None
    initial_state: dict[str, Any]
    reference_actions: tuple[ReferenceAction, ...] = ()
    scripted_turns: tuple[Any, ...] = ()
    communicate_criteria: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    env_assertions: tuple[dict[str, Any], ...] = ()
    nl_assertions: tuple[str, ...] = ()

    @field_validator("suite_type", mode="before")
    @classmethod
    def _coerce_suite_type(cls, value: Any) -> Any:
        if isinstance(value, str) and not isinstance(value, SuiteType):
            return SuiteType(value)
        return value

    @field_validator("reward_basis", mode="before")
    @classmethod
    def _coerce_reward_basis(cls, value: Any) -> Any:
        if isinstance(value, (str, RewardBasis)):
            value = (value,)
        return tuple(
            item if isinstance(item, RewardBasis) else RewardBasis(item)
            for item in _as_tuple(value)
        )

    @field_validator("reference_actions", mode="before")
    @classmethod
    def _coerce_reference_actions(cls, value: Any) -> Any:
        return tuple(
            ReferenceAction.model_validate(dict(item)) if isinstance(item, Mapping) else item
            for item in _as_tuple(value)
        )

    @field_validator("scripted_turns", mode="before")
    @classmethod
    def _coerce_scripted_turns(cls, value: Any) -> Any:
        return tuple(_as_tuple(value))

    @field_validator("communicate_criteria", "forbidden_claims", "nl_assertions", mode="before")
    @classmethod
    def _coerce_text_tuples(cls, value: Any) -> Any:
        return tuple(_as_tuple(value))

    @field_validator("env_assertions", mode="before")
    @classmethod
    def _coerce_env_assertions(cls, value: Any) -> Any:
        return tuple(dict(item) if isinstance(item, Mapping) else item for item in _as_tuple(value))


class Tau2Dataset(StrictImmutableModel):
    metadata: DatasetMetadata
    tasks: tuple[Tau2Task, ...]
    task_manifest: tuple[dict[str, Any], ...] = ()

    @field_validator("tasks", mode="before")
    @classmethod
    def _coerce_tasks(cls, value: Any) -> Any:
        return tuple(
            Tau2Task.model_validate(dict(item)) if isinstance(item, Mapping) else item
            for item in _as_tuple(value)
        )

    @field_validator("task_manifest", mode="before")
    @classmethod
    def _coerce_task_manifest(cls, value: Any) -> Any:
        return tuple(dict(item) if isinstance(item, Mapping) else item for item in _as_tuple(value))

    @model_validator(mode="after")
    def _validate_manifest_consistency(self) -> Tau2Dataset:
        actual_by_id: dict[str, Tau2Task] = {}
        for task in self.tasks:
            if task.task_id in actual_by_id:
                raise ValueError(f"duplicate task_id: {task.task_id}")
            actual_by_id[task.task_id] = task
        if "task_manifest" not in self.model_fields_set:
            return self
        if len(self.task_manifest) != len(self.tasks):
            raise ValueError("task_manifest count differs from tasks")
        manifest_ids: set[str] = set()
        for entry in self.task_manifest:
            raw_task = Tau2Task.model_validate(dict(entry))
            if raw_task.task_id in manifest_ids:
                raise ValueError(f"duplicate task_manifest task_id: {raw_task.task_id}")
            manifest_ids.add(raw_task.task_id)
            actual = actual_by_id.get(raw_task.task_id)
            if actual is None:
                raise ValueError(f"task_manifest references unknown task: {raw_task.task_id}")
            normalized_entry = canonical_json(raw_task.model_dump(mode="json"))
            normalized_actual = canonical_json(actual.model_dump(mode="json"))
            if normalized_entry != normalized_actual:
                raise ValueError(f"task_manifest entry differs from task: {raw_task.task_id}")
        if manifest_ids != set(actual_by_id):
            raise ValueError("task_manifest task_id set differs from tasks")
        if _manifest_sha256(self.task_manifest) != self.metadata.task_manifest_sha256:
            raise ValueError("task_manifest_sha256 does not match task_manifest")
        return self

    @model_serializer(mode="wrap")
    def _serialize_dataset(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and "task_manifest" not in self.model_fields_set:
            data.pop("task_manifest", None)
        return data

    def get_task(self, task_id: str) -> Tau2Task:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(f"unknown task_id: {task_id}")

    def select(
        self,
        *,
        suite_type: SuiteType | str | None = None,
        task_ids: Sequence[str] | None = None,
    ) -> Tau2Dataset:
        """Return a contiguous execution subset with metadata derived from that subset."""
        suite = None if suite_type is None else SuiteType(suite_type)
        selected_ids: set[str] | None = None
        if task_ids is not None:
            requested = tuple(task_ids)
            if len(set(requested)) != len(requested):
                raise ValueError("task_ids must not contain duplicates")
            unknown = sorted(set(requested) - {task.task_id for task in self.tasks})
            if unknown:
                raise ValueError(f"unknown task_ids: {', '.join(unknown)}")
            selected_ids = set(requested)
        selected = tuple(
            task
            for task in self.tasks
            if (suite is None or task.suite_type is suite)
            and (selected_ids is None or task.task_id in selected_ids)
        )
        if not selected:
            raise ValueError("selected task subset is empty")
        suites = {task.suite_type for task in selected}
        if len(suites) != 1:
            raise ValueError(
                "selected task subset spans multiple suite_types: "
                + ", ".join(sorted(item.value for item in suites))
            )
        actual_suite = next(iter(suites))
        manifest = self._manifest_entries(selected)
        metadata = self.metadata.model_copy(
            update={
                "suite_type": actual_suite,
                "task_manifest_sha256": _manifest_sha256(manifest),
            }
        )
        subset = Tau2Dataset(metadata=metadata, tasks=selected, task_manifest=tuple(manifest))
        return subset

    def filter_by_suite(self, suite_type: SuiteType | str) -> Tau2Dataset:
        return self.select(suite_type=suite_type)

    def _manifest_entries(self, selected: Sequence[Tau2Task]) -> list[Any]:
        if self.task_manifest:
            selected_ids = {task.task_id for task in selected}
            entries = [
                dict(item)
                for item in self.task_manifest
                if isinstance(item, Mapping) and str(item.get("task_id", "")) in selected_ids
            ]
            if len(entries) == len(selected):
                return entries
        return [task.model_dump(mode="json") for task in selected]


class Tau2DatasetLoader:
    @staticmethod
    def load(path: str | Path) -> Tau2Dataset:
        fixture_path = Path(path)
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("tau2 fixture must be a JSON object")
        for key in ("suite_type", "dataset_version", "split", "sampling_policy", "tasks"):
            if key not in payload:
                raise ValueError(f"tau2 fixture missing required key: {key}")
        raw_tasks = payload["tasks"]
        if (
            isinstance(raw_tasks, (str, bytes))
            or not isinstance(raw_tasks, Sequence)
            or not raw_tasks
        ):
            raise ValueError("tau2 fixture tasks must be a non-empty list")
        task_dicts = [dict(item) for item in raw_tasks]
        tasks = tuple(Tau2Task.model_validate(item) for item in task_dicts)
        seen: set[str] = set()
        for task in tasks:
            if task.task_id in seen:
                raise ValueError(f"duplicate task_id: {task.task_id}")
            seen.add(task.task_id)
        metadata = DatasetMetadata.model_validate(
            {
                "suite_type": payload["suite_type"],
                "dataset_version": payload["dataset_version"],
                "split": payload["split"],
                "sampling_policy": payload["sampling_policy"],
                "sampling_seed": payload.get("sampling_seed"),
                "task_manifest_sha256": _manifest_sha256(task_dicts),
            }
        )
        dataset = Tau2Dataset(metadata=metadata, tasks=tasks, task_manifest=tuple(task_dicts))
        return dataset

    @staticmethod
    def load_subset(
        path: str | Path,
        *,
        suite_type: SuiteType | str | None = None,
        task_ids: Sequence[str] | None = None,
    ) -> Tau2Dataset:
        """Load and filter tasks, deriving metadata/manifest from the executed subset."""
        return Tau2DatasetLoader.load(path).select(suite_type=suite_type, task_ids=task_ids)


__all__ = [
    "BenchmarkRewardEvaluation",
    "BenchmarkRewardPolicy",
    "DatasetMetadata",
    "ReferenceAction",
    "RewardBasis",
    "SuiteType",
    "Tau2Dataset",
    "Tau2DatasetLoader",
    "Tau2Task",
]
