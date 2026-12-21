from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import Field

from agent_eval_workbench.evaluation import kappa as _k
from agent_eval_workbench.evaluation.evidence import field_of
from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.results import CalibrationResult

KappaResult, compute_cohens_kappa = _k.KappaResult, _k.compute_cohens_kappa
PASS, FAIL, UNGRADABLE = _k.PASS, _k.FAIL, _k.UNGRADABLE
_HUMAN_KEYS, _RAW_KEYS, _HYBRID_KEYS = _k._HUMAN_KEYS, _k._RAW_KEYS, _k._HYBRID_KEYS
_label, _labels, _ci = _k._label, _k._labels, _k._ci
_optional_text = _k._optional_text

_EVAL_KEYS = (
    "eval_verdict",
    "evaluation_verdict",
    "judge_verdict",
    "raw_judge_verdict",
    "hybrid_judge_verdict",
    "verdict",
    "prediction",
)
_DOMAIN_KEYS = ("domain", "domain_id", "task_domain", "category_domain")
_TASK_KEYS = ("task_id", "taskId")


def _target_observations(evaluation_samples: Any, eval_verdicts: Any) -> list[dict[str, Any]]:
    samples = None if evaluation_samples is None else list(evaluation_samples)
    verdicts = None if eval_verdicts is None else list(eval_verdicts)
    if samples is not None and verdicts is not None and len(samples) != len(verdicts):
        raise ValueError("evaluation_samples and eval_verdicts must have equal length")
    if samples is not None:
        scalar = all(not isinstance(s, Mapping) and not hasattr(s, "model_dump") for s in samples)
        if verdicts is None:
            verdicts = [sample if scalar else field_of(sample, *_EVAL_KEYS) for sample in samples]
        return [
            {
                "label": _label(raw),
                "domain": None if scalar else _optional_text(field_of(sample, *_DOMAIN_KEYS)),
                "task_id": None if scalar else _optional_text(field_of(sample, *_TASK_KEYS)),
            }
            for sample, raw in zip(samples, verdicts, strict=True)
        ]
    observations = []
    for item in verdicts or []:
        structured = isinstance(item, Mapping) or hasattr(item, "model_dump")
        observations.append(
            {
                "label": _label(field_of(item, *_EVAL_KEYS) if structured else item),
                "domain": _optional_text(field_of(item, *_DOMAIN_KEYS)) if structured else None,
                "task_id": _optional_text(field_of(item, *_TASK_KEYS)) if structured else None,
            }
        )
    return observations


def _bootstrap_target_rates(
    observations: Sequence[Mapping[str, Any]], rows: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Domain-stratified, task-cluster bootstrap; falls back to per-sample resampling."""
    if not observations:
        return np.zeros(rows), np.zeros(rows, dtype=bool)
    has_domain = any(obs.get("domain") for obs in observations)
    strata: dict[str | None, list[int]] = {}
    for index, obs in enumerate(observations):
        stratum = None
        if has_domain:
            stratum = obs.get("domain") or "__unassigned_domain__"
        strata.setdefault(stratum, []).append(index)
    pass_totals = np.zeros(rows)
    count_totals = np.zeros(rows)
    for indices in strata.values():
        clusters: dict[str, list[int]] = {}
        for index in indices:
            obs = observations[index]
            cluster_key = obs.get("task_id") or f"__sample__{index}"
            clusters.setdefault(cluster_key, []).append(int(obs["label"] == PASS))
        cluster_pass = np.asarray([sum(v) for v in clusters.values()], dtype=float)
        cluster_n = np.asarray([len(v) for v in clusters.values()], dtype=float)
        choices = rng.integers(0, len(cluster_pass), size=(rows, len(cluster_pass)))
        pass_totals += cluster_pass[choices].sum(axis=1)
        count_totals += cluster_n[choices].sum(axis=1)
    valid = count_totals > 0
    rates = np.divide(pass_totals, count_totals, out=np.zeros(rows), where=valid)
    return rates, valid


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

    def calibrate(
        self,
        samples=None,
        evaluation_samples=None,
        eval_verdicts=None,
        **kwargs: Any,
    ) -> CalibrationResult:
        if evaluation_samples is None:
            evaluation_samples = kwargs.get(
                "evaluation_samples", kwargs.get("target_samples", kwargs.get("eval_samples"))
            )
        if eval_verdicts is None:
            eval_verdicts = kwargs.get(
                "eval_verdicts",
                kwargs.get("evaluation_verdicts", kwargs.get("target_verdicts")),
            )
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
        target_obs = _target_observations(evaluation_samples, eval_verdicts)
        target_gradable = [o for o in target_obs if o["label"] in (PASS, FAIL)]
        target_total, n_eval_gradable = len(target_obs), len(target_gradable)
        n_target_pass = sum(o["label"] == PASS for o in target_gradable)
        p_raw = n_target_pass / n_eval_gradable if n_eval_gradable else None
        eval_gradable_rate = n_eval_gradable / target_total if target_total else None
        b, seed = self.bootstrap_samples, self.bootstrap_seed
        rg_params: dict[str, Any] = {
            "j_min": self.j_min,
            "n_total": total,
            "n_gradable": gradable,
            "n_ungradable": ungradable,
            "gradable_rate": gradable_rate,
            "ungradable_rate": None if gradable_rate is None else 1.0 - gradable_rate,
            "n_eval_total": target_total,
            "n_eval_gradable": n_eval_gradable,
            "n_eval_ungradable": target_total - n_eval_gradable,
            "eval_gradable_rate": eval_gradable_rate,
            "eval_ungradable_rate": (
                None if eval_gradable_rate is None else 1.0 - eval_gradable_rate
            ),
            "p_raw": p_raw,
            "p_raw_source": "target_evaluation_population",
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
        j_tolerance = 1e-12
        degenerate = (
            n_pos == 0 or n_neg == 0 or youden_j is None or youden_j + j_tolerance < self.j_min
        )
        if degenerate:
            if n_pos == 0 or n_neg == 0:
                reason = "missing_class"
            else:
                reason = f"youden_j_below_j_min ({youden_j} < {self.j_min})"
            rg_params["rejection_reason"] = reason
            data.update(
                calibration_status="rejected_degenerate_judge",
                ci_status="not_computed_degenerate_judge",
            )
            return CalibrationResult(**data)
        if n_eval_gradable == 0 or p_raw is None:
            rg_params["rejection_reason"] = "missing_eval_population"
            data.update(
                calibration_status="rejected_missing_eval_population",
                theta_rg=None,
                theta_rg_estimate=None,
                ci_status="not_computed_missing_eval_population",
            )
            return CalibrationResult(**data)
        denominator = tpr - fpr
        theta_rg = float(np.clip((p_raw - fpr) / denominator, 0.0, 1.0))
        rng = np.random.default_rng(seed)
        pos_pred = np.asarray([p == PASS for t, p in pairs if t == PASS], dtype=float)
        neg_pred = np.asarray([p == PASS for t, p in pairs if t == FAIL], dtype=float)
        pos_idx = rng.integers(0, n_pos, size=(b, n_pos))
        neg_idx = rng.integers(0, n_neg, size=(b, n_neg))
        tpr_b = pos_pred[pos_idx].sum(axis=1) / n_pos
        fpr_b = neg_pred[neg_idx].sum(axis=1) / n_neg
        j_b = tpr_b - fpr_b
        calibration_valid = j_b > self.min_bootstrap_youden_j
        p_raw_b, target_valid = _bootstrap_target_rates(target_gradable, b, rng)
        valid = calibration_valid & target_valid
        valid_count = int(valid.sum())
        valid_ratio = valid_count / b
        dropped = b - valid_count
        confidence: list[float] | None = None
        ci_status = "unstable_low_valid_ratio"
        if valid_ratio >= self.min_valid_bootstrap_ratio and valid_count > 0:
            theta_b = np.clip((p_raw_b[valid] - fpr_b[valid]) / j_b[valid], 0.0, 1.0)
            confidence = _ci(theta_b)
            if confidence is not None:
                ci_status = "valid"
        ci_lower, ci_upper = (
            (confidence[0], confidence[1]) if confidence is not None else (None, None)
        )
        rg_params.update(
            rg_denominator=denominator,
            valid_bootstrap_ratio=valid_ratio,
            valid_bootstrap_count=valid_count,
            dropped_resamples=dropped,
            bootstrap_mode="two_sample_stratified_cluster",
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


class ComparisonResult(StrictImmutableModel):
    n_samples: int = Field(ge=0)
    n_total_samples: int = Field(default=0, ge=0)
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
    raw_ungradable_count: int = 0
    raw_ungradable_rate: float | None = None
    hybrid_ungradable_count: int = 0
    hybrid_ungradable_rate: float | None = None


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
    total = len(truth)
    raw_ungradable = sum(label == UNGRADABLE for label in raw)
    hybrid_ungradable = sum(label == UNGRADABLE for label in hybrid)
    filtered = [
        (t == PASS, r == PASS, h == PASS)
        for t, r, h in zip(truth, raw, hybrid, strict=True)
        if t in (PASS, FAIL) and r in (PASS, FAIL) and h in (PASS, FAIL)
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
        n_total_samples=total,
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
        raw_ungradable_count=raw_ungradable,
        raw_ungradable_rate=raw_ungradable / total if total else None,
        hybrid_ungradable_count=hybrid_ungradable,
        hybrid_ungradable_rate=hybrid_ungradable / total if total else None,
    )
