"""Who&When dataset loading with physical separation between safe traces and ground truth."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.trajectory import TrajectoryIR

_GROUND_TRUTH_KEYS = frozenset(
    {"mistake_agent", "mistake_step", "mistake_reason", "ground_truth", "is_corrected"}
)
_SUBSET_ALIASES = {
    "algorithm_generated": "algorithm_generated",
    "algorithmgenerated": "algorithm_generated",
    "ag": "algorithm_generated",
    "hand_crafted": "hand_crafted",
    "handcrafted": "hand_crafted",
    "hc": "hand_crafted",
}


class WhoAndWhenSubset(StrEnum):
    """The two official ICML Who&When subsets."""

    ALGORITHM_GENERATED = "algorithm_generated"
    HAND_CRAFTED = "hand_crafted"

    @property
    def label(self) -> str:
        return SUBSET_LABELS[self]


SUBSET_LABELS: dict[WhoAndWhenSubset, str] = {
    WhoAndWhenSubset.ALGORITHM_GENERATED: "Algorithm-Generated",
    WhoAndWhenSubset.HAND_CRAFTED: "Hand-Crafted",
}

SUBSET_ORDER: tuple[WhoAndWhenSubset, ...] = (
    WhoAndWhenSubset.ALGORITHM_GENERATED,
    WhoAndWhenSubset.HAND_CRAFTED,
)


def normalize_subset(value: WhoAndWhenSubset | str) -> WhoAndWhenSubset:
    """Normalize official and shorthand subset labels."""

    if isinstance(value, WhoAndWhenSubset):
        return value
    token = "_".join(str(value).strip().casefold().replace("-", " ").lower().split())
    if "_" not in token:
        token = str(value).strip().casefold().replace("-", "").replace(" ", "")
    if token not in _SUBSET_ALIASES:
        raise ValueError(f"unknown Who&When subset: {value!r}")
    return WhoAndWhenSubset(_SUBSET_ALIASES[token])


def _to_payload(payload: Any) -> Any:
    if hasattr(payload, "model_dump"):
        try:
            return payload.model_dump(mode="json")
        except TypeError:
            return payload.model_dump()
    return payload


def assert_no_ground_truth_leak(payload: Any) -> None:
    """Raise if any ground-truth label key appears anywhere in a safe payload."""

    def walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                key_text = str(key)
                if key_text in _GROUND_TRUTH_KEYS:
                    raise ValueError(f"ground truth label leak at {path}.{key_text}")
                walk(value, f"{path}.{key_text}")
        elif isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")

    walk(_to_payload(payload), "$")


def _maybe_text(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


class WhoAndWhenGroundTruth(StrictImmutableModel):
    """Official ground-truth labels physically isolated from attributor inputs."""

    question_id: str = Field(min_length=1)
    mistake_agent: str | None = None
    mistake_step: int | None = None
    mistake_reason: str | None = None
    ground_truth: str | None = None
    is_corrected: bool | None = None

    @field_validator("mistake_agent", "mistake_reason", "ground_truth", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: Any) -> Any:
        return _maybe_text(value)

    @field_validator("mistake_step", mode="before")
    @classmethod
    def _normalize_mistake_step(cls, value: Any) -> Any:
        if isinstance(value, str):
            token = value.strip()
            if token.casefold() in {"", "none", "null", "n/a", "na"}:
                return None
            if token.lstrip("-").isdigit():
                return int(token)
        return value

    @field_validator("is_corrected", mode="before")
    @classmethod
    def _normalize_is_corrected(cls, value: Any) -> Any:
        if isinstance(value, str):
            token = value.strip().casefold()
            if token in {"true", "yes", "1"}:
                return True
            if token in {"false", "no", "0"}:
                return False
            if token in {"", "none", "null"}:
                return None
        return value


class WhoAndWhenSample(StrictImmutableModel):
    """Safe task sample: contains only inputs eligible to enter the attributor."""

    question_id: str = Field(min_length=1)
    question: str
    subset: WhoAndWhenSubset
    trajectory: TrajectoryIR

    @model_validator(mode="before")
    @classmethod
    def _reject_leaked_ground_truth(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            leaked = sorted(_GROUND_TRUTH_KEYS.intersection(value.keys()))
            if leaked:
                raise ValueError(
                    "ground truth labels must stay in WhoAndWhenGroundTruth: " + ", ".join(leaked)
                )
        return value

    @field_validator("subset", mode="before")
    @classmethod
    def _coerce_subset(cls, value: Any) -> Any:
        if isinstance(value, str) and not isinstance(value, WhoAndWhenSubset):
            return normalize_subset(value)
        return value

    @field_validator("trajectory", mode="before")
    @classmethod
    def _coerce_trajectory(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            assert_no_ground_truth_leak(value)
            return TrajectoryIR.model_validate(dict(value))
        return value

    @model_validator(mode="after")
    def _assert_trajectory_firewall(self) -> WhoAndWhenSample:
        assert_no_ground_truth_leak(self.trajectory)
        return self


class WhoAndWhenDataset(StrictImmutableModel):
    """Separated container holding safe samples and isolated ground truths."""

    samples: tuple[WhoAndWhenSample, ...]
    ground_truths: tuple[WhoAndWhenGroundTruth, ...]

    @field_validator("samples", mode="before")
    @classmethod
    def _coerce_samples(cls, value: Any) -> Any:
        items = (
            list(value)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
            else value
        )
        return tuple(
            WhoAndWhenSample.model_validate(dict(item)) if isinstance(item, Mapping) else item
            for item in items
        )

    @field_validator("ground_truths", mode="before")
    @classmethod
    def _coerce_ground_truths(cls, value: Any) -> Any:
        items = (
            list(value)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
            else value
        )
        return tuple(
            WhoAndWhenGroundTruth.model_validate(dict(item)) if isinstance(item, Mapping) else item
            for item in items
        )

    @model_validator(mode="after")
    def _validate_alignment(self) -> WhoAndWhenDataset:
        sample_ids = [sample.question_id for sample in self.samples]
        truth_ids = [truth.question_id for truth in self.ground_truths]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("duplicate sample question_id")
        if len(set(truth_ids)) != len(truth_ids):
            raise ValueError("duplicate ground truth question_id")
        if set(sample_ids) != set(truth_ids):
            raise ValueError("ground_truths question_id set must align with samples")
        return self

    def ground_truth_for(self, question_id: str) -> WhoAndWhenGroundTruth:
        for truth in self.ground_truths:
            if truth.question_id == question_id:
                return truth
        raise KeyError(f"unknown question_id: {question_id}")

    @property
    def ground_truth_by_id(self) -> dict[str, WhoAndWhenGroundTruth]:
        return {truth.question_id: truth for truth in self.ground_truths}

    def __iter__(self):
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def subset_samples(self, subset: WhoAndWhenSubset | str) -> tuple[WhoAndWhenSample, ...]:
        target = normalize_subset(subset)
        return tuple(sample for sample in self.samples if sample.subset is target)

    def select(self, subset: WhoAndWhenSubset | str) -> WhoAndWhenDataset:
        target = normalize_subset(subset)
        samples = tuple(sample for sample in self.samples if sample.subset is target)
        truth_by_id = {truth.question_id: truth for truth in self.ground_truths}
        return WhoAndWhenDataset(
            samples=samples,
            ground_truths=tuple(truth_by_id[sample.question_id] for sample in samples),
        )

    @property
    def algorithm_generated(self) -> tuple[WhoAndWhenSample, ...]:
        return self.subset_samples(WhoAndWhenSubset.ALGORITHM_GENERATED)

    @property
    def hand_crafted(self) -> tuple[WhoAndWhenSample, ...]:
        return self.subset_samples(WhoAndWhenSubset.HAND_CRAFTED)

    @property
    def trajectories(self) -> tuple[TrajectoryIR, ...]:
        return tuple(sample.trajectory for sample in self.samples)


class WhoAndWhenLoader:
    """Parse official Who&When records and strip ground truth into a separate object."""

    @staticmethod
    def _load_items(path: str | Path) -> list[dict[str, Any]]:
        fixture_path = Path(path)
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("Who&When fixture must be a JSON object")
        raw_items = payload.get("samples")
        if raw_items is None:
            raw_items = payload.get("tasks")
        if raw_items is None:
            raw_items = payload.get("data")
        if (
            isinstance(raw_items, (str, bytes))
            or not isinstance(raw_items, Sequence)
            or not raw_items
        ):
            raise ValueError("Who&When fixture samples must be a non-empty list")
        return [dict(item) for item in raw_items]

    @staticmethod
    def _parse_item(item: Mapping[str, Any]) -> tuple[WhoAndWhenSample, WhoAndWhenGroundTruth]:
        question_id = item.get("question_ID", item.get("question_id"))
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Who&When sample missing question_ID")
        question = item.get("question")
        if not isinstance(question, str):
            raise ValueError(f"Who&When sample {question_id} missing question")
        subset_value = item.get("subset", item.get("subset_type"))
        if subset_value is None:
            raise ValueError(f"Who&When sample {question_id} missing subset")
        subset = normalize_subset(subset_value)
        raw_trajectory = item.get("trajectory")
        if not isinstance(raw_trajectory, Mapping):
            raise ValueError(f"Who&When sample {question_id} missing trajectory object")
        assert_no_ground_truth_leak(raw_trajectory)
        trajectory = TrajectoryIR.model_validate(dict(raw_trajectory))
        sample = WhoAndWhenSample(
            question_id=question_id,
            question=question,
            subset=subset,
            trajectory=trajectory,
        )
        truth = WhoAndWhenGroundTruth(
            question_id=question_id,
            mistake_agent=item.get("mistake_agent"),
            mistake_step=item.get("mistake_step"),
            mistake_reason=item.get("mistake_reason"),
            ground_truth=item.get("ground_truth"),
            is_corrected=item.get("is_corrected"),
        )
        return sample, truth

    @staticmethod
    def load(path: str | Path) -> WhoAndWhenDataset:
        samples: list[WhoAndWhenSample] = []
        truths: list[WhoAndWhenGroundTruth] = []
        for item in WhoAndWhenLoader._load_items(path):
            sample, truth = WhoAndWhenLoader._parse_item(item)
            samples.append(sample)
            truths.append(truth)
        return WhoAndWhenDataset(samples=tuple(samples), ground_truths=tuple(truths))

    @staticmethod
    def load_samples(path: str | Path) -> tuple[WhoAndWhenSample, ...]:
        return WhoAndWhenLoader.load(path).samples

    @staticmethod
    def load_ground_truths(path: str | Path) -> tuple[WhoAndWhenGroundTruth, ...]:
        return WhoAndWhenLoader.load(path).ground_truths


__all__ = [
    "SUBSET_LABELS",
    "SUBSET_ORDER",
    "WhoAndWhenDataset",
    "WhoAndWhenGroundTruth",
    "WhoAndWhenLoader",
    "WhoAndWhenSample",
    "WhoAndWhenSubset",
    "assert_no_ground_truth_leak",
    "normalize_subset",
]
