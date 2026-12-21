"""Who&When benchmark evaluation with label-leak firewall and dual-subset reporting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from agent_eval_workbench.datasets.who_and_when import (
    SUBSET_LABELS,
    WhoAndWhenDataset,
    WhoAndWhenGroundTruth,
    WhoAndWhenSample,
    WhoAndWhenSubset,
    assert_no_ground_truth_leak,
    normalize_subset,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.trajectory import TrajectoryIR

OVERALL_LABEL = "Overall"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


class WhoAndWhenMetrics(StrictImmutableModel):
    """Metrics for one report column (a subset or the overall aggregate)."""

    column: str = Field(min_length=1)
    sample_count: int = Field(ge=0)
    inconclusive_count: int = Field(ge=0)
    who_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    step_at_1: float | None = Field(default=None, ge=0.0, le=1.0)
    step_at_3: float | None = Field(default=None, ge=0.0, le=1.0)
    step_pm_1: float | None = Field(default=None, ge=0.0, le=1.0)
    inconclusive_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @property
    def who_acc(self) -> float | None:
        return self.who_accuracy

    @property
    def when_acc(self) -> float | None:
        return self.step_at_1

    @property
    def when_accuracy(self) -> float | None:
        return self.step_at_1

    @property
    def step_pm1(self) -> float | None:
        return self.step_pm_1

    @property
    def n_samples(self) -> int:
        return self.sample_count


class WhoAndWhenReport(StrictImmutableModel):
    """Three-column Who&When report: Algorithm-Generated, Hand-Crafted, and Overall."""

    algorithm_generated: WhoAndWhenMetrics
    hand_crafted: WhoAndWhenMetrics
    overall: WhoAndWhenMetrics

    @property
    def columns(self) -> dict[str, WhoAndWhenMetrics]:
        return {
            SUBSET_LABELS[WhoAndWhenSubset.ALGORITHM_GENERATED]: self.algorithm_generated,
            SUBSET_LABELS[WhoAndWhenSubset.HAND_CRAFTED]: self.hand_crafted,
            OVERALL_LABEL: self.overall,
        }


@dataclass(frozen=True)
class _Outcome:
    subset: WhoAndWhenSubset
    gt_agent: str | None
    gt_step: int | None
    pred_agent: str | None
    pred_step: int | None
    inconclusive: bool

    @property
    def step_diff(self) -> int | None:
        if self.pred_step is None or self.gt_step is None:
            return None
        return abs(self.pred_step - self.gt_step)


def _truth_field(truth: Any, name: str) -> Any:
    if isinstance(truth, WhoAndWhenGroundTruth):
        return getattr(truth, name)
    return _get(truth, name)


def _resolve_cases(samples: Any, ground_truths: Any = None) -> list[tuple[Any, Any]]:
    if isinstance(samples, WhoAndWhenDataset):
        return list(zip(samples.samples, samples.ground_truths, strict=True))
    if hasattr(samples, "samples") and hasattr(samples, "ground_truths"):
        return list(zip(samples.samples, samples.ground_truths, strict=True))
    items = list(samples)
    if ground_truths is not None:
        if isinstance(ground_truths, Mapping):
            truth_map = dict(ground_truths)
            pairs = []
            for item in items:
                question_id = _get(item, "question_id")
                if question_id not in truth_map:
                    raise ValueError(f"missing ground truth for question_id: {question_id}")
                pairs.append((item, truth_map[question_id]))
            return pairs
        truth_items = list(ground_truths)
        if len(truth_items) != len(items):
            raise ValueError("ground_truths length must match samples length")
        return list(zip(items, truth_items, strict=True))
    pairs = []
    for item in items:
        if isinstance(item, WhoAndWhenSample) or isinstance(item, TrajectoryIR):
            raise ValueError("ground_truths are required when evaluating safe samples")
        truth = _get(item, "ground_truth", None)
        if truth is None:
            raise ValueError("ground_truths are required when evaluating safe samples")
        pairs.append((item, truth))
    return pairs


def _trajectory_for(sample: Any) -> Any:
    if isinstance(sample, (WhoAndWhenSample, TrajectoryIR)):
        return sample.trajectory if isinstance(sample, WhoAndWhenSample) else sample
    if isinstance(sample, Mapping) and "trajectory" in sample:
        return sample["trajectory"]
    trajectory = _get(sample, "trajectory", None)
    return trajectory if trajectory is not None else sample


def _subset_for(sample: Any) -> WhoAndWhenSubset:
    subset = _get(sample, "subset", None)
    if subset is None:
        raise ValueError("sample must expose a Who&When subset")
    return normalize_subset(subset)


def _assert_firewall(sample: Any, trajectory: Any) -> None:
    assert_no_ground_truth_leak(trajectory)
    if isinstance(sample, (WhoAndWhenSample, TrajectoryIR, Mapping)):
        assert_no_ground_truth_leak(sample)


def _invoke_attributor(attributor: Any, trajectory: Any) -> Any:
    locate = getattr(attributor, "locate", None)
    if callable(locate):
        return locate(trajectory)
    if callable(attributor):
        return attributor(trajectory)
    for method_name in ("attribute", "predict"):
        method = getattr(attributor, method_name, None)
        if callable(method):
            return method(trajectory)
    raise TypeError("attributor must be callable or expose locate(trajectory)")


def _compute_metrics(
    column: str,
    outcomes: Sequence[_Outcome],
    subset: WhoAndWhenSubset | None = None,
) -> WhoAndWhenMetrics:
    items = (
        list(outcomes)
        if subset is None
        else [outcome for outcome in outcomes if outcome.subset is subset]
    )
    count = len(items)
    if count == 0:
        return WhoAndWhenMetrics(
            column=column,
            sample_count=0,
            inconclusive_count=0,
            who_accuracy=None,
            step_at_1=None,
            step_at_3=None,
            step_pm_1=None,
            inconclusive_rate=None,
        )
    who_correct = sum(
        1
        for outcome in items
        if outcome.pred_agent is not None
        and outcome.gt_agent is not None
        and outcome.pred_agent == outcome.gt_agent
    )
    step_at_1 = sum(1 for outcome in items if outcome.step_diff == 0)
    step_pm_1 = sum(1 for outcome in items if (diff := outcome.step_diff) is not None and diff <= 1)
    step_at_3 = sum(1 for outcome in items if (diff := outcome.step_diff) is not None and diff <= 3)
    inconclusive = sum(1 for outcome in items if outcome.inconclusive)
    return WhoAndWhenMetrics(
        column=column,
        sample_count=count,
        inconclusive_count=inconclusive,
        who_accuracy=who_correct / count,
        step_at_1=step_at_1 / count,
        step_at_3=step_at_3 / count,
        step_pm_1=step_pm_1 / count,
        inconclusive_rate=inconclusive / count,
    )


def evaluate_who_and_when(
    samples: Any,
    attributor: Any,
    *,
    ground_truths: Any = None,
) -> WhoAndWhenReport:
    """Evaluate an attributor on Who&When samples with strict ground-truth isolation."""

    cases = _resolve_cases(samples, ground_truths)
    outcomes: list[_Outcome] = []
    for sample, truth in cases:
        trajectory = _trajectory_for(sample)
        _assert_firewall(sample, trajectory)
        result = _invoke_attributor(attributor, trajectory)
        pred_agent = _get(result, "faulty_actor_id")
        pred_step = _as_int(_get(result, "first_faulty_step"))
        status = _get(result, "verification_status")
        outcomes.append(
            _Outcome(
                subset=_subset_for(sample),
                gt_agent=_truth_field(truth, "mistake_agent"),
                gt_step=_as_int(_truth_field(truth, "mistake_step")),
                pred_agent=str(pred_agent) if pred_agent is not None else None,
                pred_step=pred_step,
                inconclusive=status == "inconclusive",
            )
        )
    algorithm_generated = _compute_metrics(
        SUBSET_LABELS[WhoAndWhenSubset.ALGORITHM_GENERATED],
        outcomes,
        WhoAndWhenSubset.ALGORITHM_GENERATED,
    )
    hand_crafted = _compute_metrics(
        SUBSET_LABELS[WhoAndWhenSubset.HAND_CRAFTED],
        outcomes,
        WhoAndWhenSubset.HAND_CRAFTED,
    )
    overall = _compute_metrics(OVERALL_LABEL, outcomes)
    return WhoAndWhenReport(
        algorithm_generated=algorithm_generated,
        hand_crafted=hand_crafted,
        overall=overall,
    )


__all__ = [
    "OVERALL_LABEL",
    "WhoAndWhenMetrics",
    "WhoAndWhenReport",
    "evaluate_who_and_when",
]
