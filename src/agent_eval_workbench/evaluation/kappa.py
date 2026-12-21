"""Label normalization and Cohen's kappa with bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import Field

from agent_eval_workbench.evaluation.evidence import field_of
from agent_eval_workbench.schemas.primitives import StrictImmutableModel

PASS, FAIL, UNGRADABLE = "pass", "fail", "ungradable"
_LABELS = (PASS, FAIL, UNGRADABLE)
_HUMAN_KEYS = ("human_label", "ground_truth", "expected_verdict", "label")
_RAW_KEYS = ("raw_judge_verdict", "raw_verdict", "judge_verdict", "prediction", "verdict")
_HYBRID_KEYS = ("hybrid_judge_verdict", "hybrid_verdict", "judge_verdict", "prediction", "verdict")
_POS = {"pass", "passed", "positive", "pos", "success", "ok", "true"}
_NEG = {"fail", "failed", "negative", "neg", "failure", "false"}
_UNGRADABLE = {"ungradable", "unscorable", "invalid", "unknown", "none"}


def _label(value: Any) -> str:
    if value is None or isinstance(value, str) and value.strip().lower() in _UNGRADABLE:
        return UNGRADABLE
    if isinstance(value, bool):
        return PASS if value else FAIL
    token = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if token in _POS:
        return PASS
    if token in _NEG:
        return FAIL
    raise ValueError(f"unsupported label value: {value!r}")


def _labels(human, judge, samples, hkeys, jkeys) -> tuple[list[str], list[str]]:
    if samples is not None:
        human = [field_of(s, *hkeys) for s in samples] if human is None else human
        judge = [field_of(s, *jkeys) for s in samples] if judge is None else judge
    if human is None or judge is None:
        raise ValueError("human labels and judge labels (or samples) are required")
    hs, js = [_label(v) for v in human], [_label(v) for v in judge]
    if len(hs) != len(js):
        raise ValueError("human labels and judge labels must have equal length")
    return hs, js


def _ci(values: Any, alpha: float = 0.05) -> list[float] | None:
    if len(values) == 0:
        return None
    lo, hi = np.quantile(np.asarray(values, dtype=float), [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


class KappaResult(StrictImmutableModel):
    three_class_kappa: float | None
    binary_kappa: float | None
    n_total: int = Field(ge=0)
    n_gradable: int = Field(ge=0)
    n_ungradable: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    degenerate: bool = False
    bootstrap_samples: int | None = None
    bootstrap_seed: int | None = None
    three_class_ci: list[float] | None = None
    three_class_ci_lower: float | None = None
    three_class_ci_upper: float | None = None
    binary_ci: list[float] | None = None
    binary_ci_lower: float | None = None
    binary_ci_upper: float | None = None


def _kappa(truth: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float | None:
    n = len(truth)
    if n == 0:
        return None
    true_counts = {label: truth.count(label) for label in labels}
    pred_counts = {label: pred.count(label) for label in labels}
    observed = sum(a == b for a, b in zip(truth, pred, strict=True)) / n
    expected = sum(true_counts[label] * pred_counts[label] for label in labels) / (n * n)
    if abs(1.0 - expected) < 1e-12:
        return None
    return (observed - expected) / (1.0 - expected)


def _imbalance(counts: Mapping[str, int]) -> list[str]:
    total = sum(counts.values())
    if not total:
        return []
    out = (
        ["degenerate_single_class_distribution"] if sum(v > 0 for v in counts.values()) < 2 else []
    )
    return out + (["extreme_class_imbalance"] if max(counts.values()) / total >= 0.95 else [])


def _bootstrap_kappa(
    truth: Sequence[str], pred: Sequence[str], labels: Sequence[str], indices: Any
) -> list[float]:
    gt, gp = np.asarray(truth, dtype=object), np.asarray(pred, dtype=object)
    values: list[float] = []
    for row in indices:
        value = _kappa(gt[row].tolist(), gp[row].tolist(), labels)
        if value is not None:
            values.append(value)
    return values


def compute_cohens_kappa(human_labels=None, judge_labels=None, **options: Any) -> KappaResult:
    human = human_labels if human_labels is not None else options.get("y_true")
    judge = judge_labels if judge_labels is not None else options.get("y_pred")
    samples = options.get("samples")
    bootstrap_samples = options.get("bootstrap_samples", 0)
    bootstrap_seed = options.get("bootstrap_seed", 20261221)
    truth, pred = _labels(human, judge, samples, _HUMAN_KEYS, _HYBRID_KEYS)
    three = _kappa(truth, pred, _LABELS)
    gradable = [
        i
        for i, (t, p) in enumerate(zip(truth, pred, strict=True))
        if t in (PASS, FAIL) and p in (PASS, FAIL)
    ]
    b_truth = [truth[i] for i in gradable]
    b_pred = [pred[i] for i in gradable]
    binary = _kappa(b_truth, b_pred, (PASS, FAIL))
    warnings: list[str] = []
    for seq, labels in ((truth, _LABELS), (pred, _LABELS), (b_truth, (PASS, FAIL))):
        counts = {label: seq.count(label) for label in labels}
        warnings.extend(w for w in _imbalance(counts) if w not in warnings)
    if not gradable:
        warnings.append("no_gradable_samples")
    degenerate = three is None or binary is None or not gradable
    if degenerate:
        warnings.append("undefined_kappa")
    b_count = int(bootstrap_samples or 0)
    three_ci = binary_ci = None
    if b_count > 0 and truth:
        rng = np.random.default_rng(bootstrap_seed)
        full_idx = rng.integers(0, len(truth), size=(b_count, len(truth)))
        three_ci = _ci(_bootstrap_kappa(truth, pred, _LABELS, full_idx))
    if b_count > 0 and gradable:
        rng = np.random.default_rng(bootstrap_seed)
        idx = rng.integers(0, len(gradable), size=(b_count, len(gradable)))
        binary_ci = _ci(_bootstrap_kappa(b_truth, b_pred, (PASS, FAIL), idx))
    return KappaResult(
        three_class_kappa=three,
        binary_kappa=binary,
        n_total=len(truth),
        n_gradable=len(gradable),
        n_ungradable=len(truth) - len(gradable),
        warnings=warnings,
        degenerate=degenerate,
        bootstrap_samples=b_count or None,
        bootstrap_seed=bootstrap_seed if b_count else None,
        three_class_ci=three_ci,
        three_class_ci_lower=three_ci[0] if three_ci else None,
        three_class_ci_upper=three_ci[1] if three_ci else None,
        binary_ci=binary_ci,
        binary_ci_lower=binary_ci[0] if binary_ci else None,
        binary_ci_upper=binary_ci[1] if binary_ci else None,
    )
