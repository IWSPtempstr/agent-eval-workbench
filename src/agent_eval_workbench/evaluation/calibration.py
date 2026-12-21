from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import Field

from agent_eval_workbench.evaluation.pairwise import field_of
from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.results import CalibrationResult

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


class RoganGladenCalibrator:
    """Layer 3 population debiasing, physically isolated from per-trial scoring."""

    def __init__(self, *args: Any, **options: Any) -> None:
        keys = ("calibration_dataset_id", "eval_bundle_id", "judge_version")
        for key, value in zip(keys, args, strict=False):
            options.setdefault(key, value)
        self.calibration_dataset_id = options.get("calibration_dataset_id", "calibration-set")
        self.eval_bundle_id = options.get("eval_bundle_id", "eval-bundle")
        self.judge_version = options.get("judge_version", "judge-v1")
        self.j_min = float(options.get("j_min", 0.20))
        self.bootstrap_samples = int(options.get("bootstrap_samples", 2000))
        if self.bootstrap_samples <= 0:
            raise ValueError("bootstrap_samples must be positive")
        self.bootstrap_seed = int(options.get("bootstrap_seed", 20261221))
        self.min_valid_bootstrap_ratio = float(options.get("min_valid_bootstrap_ratio", 0.90))
        self.min_bootstrap_youden_j = float(options.get("min_bootstrap_youden_j", 0.05))

    def calibrate(self, samples=None, **kwargs: Any) -> CalibrationResult:
        human = kwargs.get("human_labels", kwargs.get("y_true"))
        judge = kwargs.get("judge_labels", kwargs.get("y_pred"))
        human, judge = _labels(human, judge, samples, _HUMAN_KEYS, _RAW_KEYS)
        pairs = [
            (t, p)
            for t, p in zip(human, judge, strict=True)
            if t in (PASS, FAIL) and p in (PASS, FAIL)
        ]
        tp = sum(t == PASS and p == PASS for t, p in pairs)
        fn = sum(t == PASS and p == FAIL for t, p in pairs)
        fp = sum(t == FAIL and p == PASS for t, p in pairs)
        tn = sum(t == FAIL and p == FAIL for t, p in pairs)
        ungradable = len(human) - len(pairs)
        total, gradable = len(human), tp + fp + tn + fn
        n_pos, n_neg = tp + fn, tn + fp
        gradable_rate = gradable / total if total else None
        precision = tp / (tp + fp) if tp + fp > 0 else None
        tpr = tp / n_pos if n_pos > 0 else None
        fpr = fp / n_neg if n_neg > 0 else None
        youden_j = tpr - fpr if tpr is not None and fpr is not None else None
        b, seed = self.bootstrap_samples, self.bootstrap_seed
        rg_params: dict[str, Any] = {
            "j_min": self.j_min,
            "n_total": total,
            "n_gradable": gradable,
            "n_ungradable": ungradable,
            "gradable_rate": gradable_rate,
            "ungradable_rate": None if gradable_rate is None else 1.0 - gradable_rate,
        }
        data: dict[str, Any] = {
            "calibration_dataset_id": kwargs.get(
                "calibration_dataset_id", self.calibration_dataset_id
            ),
            "eval_bundle_id": kwargs.get("eval_bundle_id", self.eval_bundle_id),
            "judge_version": kwargs.get("judge_version", self.judge_version),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "n_pos": n_pos,
            "n_neg": n_neg,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "tpr": tpr,
            "fpr": fpr,
            "youden_j": youden_j,
            "rg_params": rg_params,
            "bootstrap_samples": b,
            "bootstrap_seed": seed,
        }
        degenerate = n_pos == 0 or n_neg == 0 or youden_j is None or youden_j < self.j_min
        if degenerate:
            rg_params["rejection_reason"] = (
                "missing_class"
                if n_pos == 0 or n_neg == 0
                else f"youden_j_below_j_min ({youden_j} < {self.j_min})"
            )
            data.update(
                calibration_status="rejected_degenerate_judge",
                ci_status="not_computed_degenerate_judge",
            )
            return CalibrationResult(**data)
        p_raw = (tp + fp) / gradable
        denominator = tpr - fpr
        theta_rg = float(np.clip((p_raw - fpr) / denominator, 0.0, 1.0))
        rng = np.random.default_rng(seed)
        g = len(pairs)
        idx = rng.integers(0, g, size=(b, g))
        tb = np.asarray([t == PASS for t, _ in pairs])[idx]
        jb = np.asarray([p == PASS for _, p in pairs])[idx]
        n_pos_b = tb.sum(axis=1)
        n_neg_b = g - n_pos_b
        tp_b = (tb & jb).sum(axis=1).astype(float)
        fp_b = ((~tb) & jb).sum(axis=1).astype(float)
        tpr_b = tp_b / np.where(n_pos_b > 0, n_pos_b, 1)
        fpr_b = fp_b / np.where(n_neg_b > 0, n_neg_b, 1)
        j_b = tpr_b - fpr_b
        valid = (n_pos_b > 0) & (n_neg_b > 0) & (j_b > self.min_bootstrap_youden_j)
        valid_count = int(valid.sum())
        valid_ratio = valid_count / b
        dropped = b - valid_count
        confidence: list[float] | None = None
        ci_status = "unstable_low_valid_ratio"
        if valid_ratio >= self.min_valid_bootstrap_ratio and valid_count > 0:
            p_raw_b = (tp_b[valid] + fp_b[valid]) / g
            theta_b = np.clip((p_raw_b - fpr_b[valid]) / j_b[valid], 0.0, 1.0)
            confidence = _ci(theta_b)
            if confidence is not None:
                ci_status = "valid"
        ci_lower, ci_upper = (
            (confidence[0], confidence[1]) if confidence is not None else (None, None)
        )
        rg_params.update(
            p_raw=p_raw,
            rg_denominator=denominator,
            valid_bootstrap_ratio=valid_ratio,
            valid_bootstrap_count=valid_count,
            dropped_resamples=dropped,
        )
        data.update(
            calibration_status="calibrated",
            theta_rg=theta_rg,
            theta_rg_estimate=theta_rg,
            valid_bootstrap_ratio=valid_ratio,
            dropped_resamples=dropped,
            ci_status=ci_status,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence_interval=confidence,
        )
        return CalibrationResult(**data)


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
    binary_ci_lower: float | None = None
    binary_ci_upper: float | None = None


def _kappa(truth: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float | None:
    n = len(truth)
    if n == 0:
        return None
    true_counts = {label: truth.count(label) for label in labels}
    pred_counts = {label: pred.count(label) for label in labels}  # noqa: E501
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
    binary_ci = None
    if b_count > 0 and gradable:
        rng = np.random.default_rng(bootstrap_seed)
        idx = rng.integers(0, len(gradable), size=(b_count, len(gradable)))
        gt = np.asarray(b_truth, dtype=object)
        gp = np.asarray(b_pred, dtype=object)
        vals = []
        for row in idx:
            st, sp = gt[row].tolist(), gp[row].tolist()
            value = _kappa(st, sp, (PASS, FAIL))
            if value is not None:
                vals.append(value)
        binary_ci = _ci(vals)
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
        binary_ci_lower=binary_ci[0] if binary_ci else None,
        binary_ci_upper=binary_ci[1] if binary_ci else None,
    )


class ComparisonResult(StrictImmutableModel):
    n_samples: int = Field(ge=0)
    accuracy_raw: float | None = None
    accuracy_hybrid: float | None = None
    accuracy_diff: float | None = None
    mcnemar_b: int = 0
    mcnemar_c: int = 0
    mcnemar_statistic: float | None = None
    mcnemar_p_value: float | None = None
    precision_raw: float | None = None
    precision_hybrid: float | None = None
    delta_precision: float | None = None
    delta_precision_ci: list[float] | None = None
    delta_precision_ci_lower: float | None = None
    delta_precision_ci_upper: float | None = None
    recall_raw: float | None = None
    recall_hybrid: float | None = None
    fpr_raw: float | None = None
    fpr_hybrid: float | None = None
    predicted_positive_count_raw: int = 0
    predicted_positive_count_hybrid: int = 0


def _diff(a: float | None, b: float | None) -> float | None:
    return a - b if a is not None and b is not None else None


def _binary_metrics(truth: Sequence[bool], pred: Sequence[bool]) -> dict[str, Any]:
    tp = sum(a and b for a, b in zip(truth, pred, strict=True))
    fp = sum(not a and b for a, b in zip(truth, pred, strict=True))
    fn = sum(a and not b for a, b in zip(truth, pred, strict=True))
    tn = sum(not a and not b for a, b in zip(truth, pred, strict=True))
    n = len(truth)
    return {
        "accuracy": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "positives": int(sum(pred)),
    }


def _mcnemar(b: int, c: int) -> tuple[float, float]:
    n = b + c
    if n == 0:
        return 0.0, 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2**n)
    return (b - c) ** 2 / n, min(1.0, 2.0 * tail)


def compare_raw_vs_hybrid(
    human_labels=None, raw_judge_labels=None, hybrid_judge_labels=None, **aliases: Any
) -> ComparisonResult:
    human = human_labels if human_labels is not None else aliases.get("y_true")
    raw_labels = raw_judge_labels or aliases.get("raw_predictions", aliases.get("raw_verdicts"))
    hybrid_labels = hybrid_judge_labels or aliases.get(
        "hybrid_predictions", aliases.get("hybrid_verdicts")
    )
    samples = aliases.get("samples")
    bootstrap_samples = aliases.get("bootstrap_samples", 2000)
    bootstrap_seed = aliases.get("bootstrap_seed", 20261221)
    if samples is not None and raw_labels is None:
        raw_labels = [field_of(s, *_RAW_KEYS) for s in samples]
    if samples is not None and hybrid_labels is None:
        hybrid_labels = [field_of(s, *_HYBRID_KEYS) for s in samples]
    truth, raw = _labels(human, raw_labels, samples, _HUMAN_KEYS, _RAW_KEYS)
    truth2, hybrid = _labels(human, hybrid_labels, samples, _HUMAN_KEYS, _HYBRID_KEYS)
    if truth != truth2 or len(raw) != len(hybrid):
        raise ValueError("all label sequences must have equal length and human labels")
    filtered = [
        (t == PASS, r == PASS, h == PASS)
        for t, r, h in zip(truth, raw, hybrid, strict=True)
        if t in (PASS, FAIL)
    ]
    truth_b, raw_b, hybrid_b = (
        (list(c) for c in zip(*filtered, strict=True)) if filtered else ([], [], [])
    )
    n = len(filtered)
    raw_m, hyb_m = _binary_metrics(truth_b, raw_b), _binary_metrics(truth_b, hybrid_b)
    b = sum(r == t and h != t for t, r, h in zip(truth_b, raw_b, hybrid_b, strict=True))
    c = sum(r != t and h == t for t, r, h in zip(truth_b, raw_b, hybrid_b, strict=True))
    statistic, p_value = _mcnemar(b, c)
    accuracy_diff = _diff(hyb_m["accuracy"], raw_m["accuracy"])
    delta_precision = _diff(hyb_m["precision"], raw_m["precision"])
    ci: list[float] | None = None
    if bootstrap_samples > 0 and n > 0:
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, n, size=(bootstrap_samples, n))
        t_a = np.asarray(truth_b, dtype=bool)
        r_a, h_a = np.asarray(raw_b, dtype=bool), np.asarray(hybrid_b, dtype=bool)
        ts, rs, hs = t_a[indices], r_a[indices], h_a[indices]
        r_pos, h_pos = rs.sum(axis=1), hs.sum(axis=1)
        valid = (r_pos > 0) & (h_pos > 0)
        if valid.any():
            r_tp, h_tp = (ts & rs).sum(axis=1), (ts & hs).sum(axis=1)
            delta = h_tp[valid] / h_pos[valid] - r_tp[valid] / r_pos[valid]
            ci = _ci(delta.astype(float).tolist())
    ci_lower, ci_upper = (ci[0], ci[1]) if ci is not None else (None, None)
    return ComparisonResult(
        n_samples=n,
        accuracy_raw=raw_m["accuracy"],
        accuracy_hybrid=hyb_m["accuracy"],
        accuracy_diff=accuracy_diff,
        mcnemar_b=b,
        mcnemar_c=c,
        mcnemar_statistic=statistic,
        mcnemar_p_value=p_value,
        precision_raw=raw_m["precision"],
        precision_hybrid=hyb_m["precision"],
        delta_precision=delta_precision,
        delta_precision_ci=ci,
        delta_precision_ci_lower=ci_lower,
        delta_precision_ci_upper=ci_upper,
        recall_raw=raw_m["recall"],
        recall_hybrid=hyb_m["recall"],
        fpr_raw=raw_m["fpr"],
        fpr_hybrid=hyb_m["fpr"],
        predicted_positive_count_raw=raw_m["positives"],
        predicted_positive_count_hybrid=hyb_m["positives"],
    )
