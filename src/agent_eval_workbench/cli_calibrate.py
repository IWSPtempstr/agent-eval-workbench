"""Calibration CLI command using the existing Rogan-Gladen and comparison modules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli_bundle_model import resolve_bundle_file
from agent_eval_workbench.cli_bundles import extract_bundle_data
from agent_eval_workbench.cli_common import (
    CLIConfigError,
    parse_json_document,
    redact_payload,
    write_json_file,
)
from agent_eval_workbench.evaluation.calibration import (
    RoganGladenCalibrator,
    compare_raw_vs_hybrid,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_HUMAN_KEYS = ("human_label", "ground_truth", "expected_verdict", "label", "human_verdict")
_RAW_KEYS = (
    "raw_judge_verdict",
    "raw_judge_label",
    "raw_verdict",
    "judge_verdict",
    "raw_label",
    "judge_label",
    "prediction",
    "verdict",
    "eval_verdict",
)
_HYBRID_KEYS = (
    "hybrid_judge_verdict",
    "hybrid_judge_label",
    "hybrid_verdict",
    "hybrid_label",
)
_EVAL_RAW_KEYS = (
    "raw_judge_verdict",
    "raw_judge_label",
    "raw_verdict",
    "raw_label",
    "judge_verdict",
    "judge_label",
    "verdict",
    "eval_verdict",
    "evaluation_verdict",
    "prediction",
    "benchmark_passed",
    "passed",
)
_EVAL_HYBRID_KEYS = (
    "hybrid_judge_verdict",
    "hybrid_judge_label",
    "hybrid_verdict",
    "hybrid_label",
    "workbench_passed",
    "verdict",
    "passed",
)
_POS = {"pass", "passed", "positive", "pos", "success", "ok", "true"}
_NEG = {"fail", "failed", "negative", "neg", "failure", "false"}
_UNGRADABLE = {"ungradable", "unscorable", "invalid", "unknown", "none", "not_applicable"}


def _normalize_label(value: Any) -> str:
    if value is None:
        return "ungradable"
    if isinstance(value, bool):
        return "pass" if value else "fail"
    token = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if token in _POS:
        return "pass"
    if token in _NEG:
        return "fail"
    if token in _UNGRADABLE:
        return "ungradable"
    for prefix, label in (("pass", "pass"), ("fail", "fail")):
        if token.startswith(prefix):
            return label
    return "ungradable"


def _label_from_record(record: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        if key in record and record[key] is not None:
            return _normalize_label(record[key])
    if "expected_passed" in record:
        return _normalize_label(record["expected_passed"])
    if "benchmark_passed" in record and "workbench_passed" in record:
        value = record.get("benchmark_passed")
        if value is None:
            value = record.get("workbench_passed")
        if isinstance(value, bool):
            return "pass" if value else "fail"
    return "ungradable"


def _extract_samples(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, (list, tuple)):
        return [dict(item) for item in doc if isinstance(item, Mapping)]
    if not isinstance(doc, Mapping):
        return []
    for key in ("samples", "items", "data", "calibration_samples", "records"):
        value = doc.get(key)
        if isinstance(value, list):
            items = [dict(item) for item in value if isinstance(item, Mapping)]
            if items:
                return items
    human_arrays = (
        "human_labels",
        "y_true",
        "human_verdicts",
        "ground_truths",
        "expected_verdicts",
    )
    raw_arrays = (
        "raw_judge_labels",
        "raw_labels",
        "judge_labels",
        "raw_judge_verdicts",
        "judge_verdicts",
        "raw_predictions",
    )
    hybrid_arrays = (
        "hybrid_judge_labels",
        "hybrid_labels",
        "hybrid_judge_verdicts",
        "hybrid_predictions",
        "hybrid_verdicts",
    )
    human_list = next((doc[key] for key in human_arrays if isinstance(doc.get(key), list)), None)
    raw_list = next((doc[key] for key in raw_arrays if isinstance(doc.get(key), list)), None)
    hybrid_list = next((doc[key] for key in hybrid_arrays if isinstance(doc.get(key), list)), None)
    if human_list is not None and raw_list is not None and len(human_list) == len(raw_list):
        built: list[dict[str, Any]] = []
        for index, (human, raw) in enumerate(zip(human_list, raw_list, strict=True)):
            sample: dict[str, Any] = {
                "human_label": human,
                "raw_judge_verdict": raw,
            }
            if hybrid_list is not None and index < len(hybrid_list):
                sample["hybrid_judge_verdict"] = hybrid_list[index]
            built.append(sample)
        return built
    if any(key in doc for key in _HUMAN_KEYS + _RAW_KEYS):
        return [dict(doc)]
    if any(key in doc for key in ("trajectories", "traces", "trajectory_irs", "runs")):
        try:
            resolved = None
            bundle = extract_bundle_data(Path("."), doc)
            _ = resolved
        except Exception:  # noqa: BLE001 - fall back to walking nested records below
            bundle = None
        if bundle is not None and bundle.records:
            out: list[dict[str, Any]] = []
            for rec in bundle.records:
                merged: dict[str, Any] = {}
                if rec.evaluation:
                    merged.update(rec.evaluation)
                if rec.verdict:
                    merged.setdefault("verdict", rec.verdict)
                merged.setdefault("task_id", rec.task_id)
                merged.setdefault("trace_id", rec.trace_id)
                if rec.domain:
                    merged.setdefault("domain", rec.domain)
                out.append(merged)
            return out
    for key in ("evaluations", "evaluation_results", "eval_results"):
        value = doc.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value if isinstance(item, Mapping)]
    return []


def _extract_eval_verdicts_from_doc(doc: Any) -> list[str] | None:
    if not isinstance(doc, Mapping):
        return None
    for key in (
        "eval_verdicts",
        "evaluation_verdicts",
        "target_eval_verdicts",
        "eval_predictions",
        "target_verdicts",
        "target_eval_predictions",
    ):
        value = doc.get(key)
        if isinstance(value, (list, tuple)):
            return [_normalize_label(item) for item in value]
    for key in ("evaluation_samples", "eval_samples", "target_samples"):
        value = doc.get(key)
        if isinstance(value, list):
            out: list[str] = []
            for item in value:
                if isinstance(item, Mapping):
                    out.append(
                        _normalize_label(
                            item.get("verdict")
                            or item.get("eval_verdict")
                            or item.get("judge_verdict")
                            or item.get("label")
                        )
                    )
                else:
                    out.append(_normalize_label(item))
            return out
    return None


def _explicit_label(record: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        if key in record and record[key] is not None:
            return _normalize_label(record[key])
    return None


def _labels_from_evaluation(
    evaluation: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    raw: Any = None
    for key in _EVAL_RAW_KEYS:
        if key in evaluation and evaluation[key] is not None:
            raw = evaluation[key]
            break
    hybrid: Any = None
    for key in _EVAL_HYBRID_KEYS:
        if key in evaluation and evaluation[key] is not None:
            hybrid = evaluation[key]
            break
    raw_label = _normalize_label(raw) if raw is not None else None
    hybrid_label = _normalize_label(hybrid) if hybrid is not None else None
    if raw_label is not None and hybrid_label is None:
        hybrid_label = raw_label
    if hybrid_label is not None and raw_label is None:
        raw_label = hybrid_label
    return raw_label, hybrid_label


def _extract_eval_bundle_verdicts(
    path: str | Path,
) -> tuple[str, list[str], dict[str, dict[str, str | None]]]:
    resolved = resolve_bundle_file(path)
    document = parse_json_document(resolved)
    bundle = extract_bundle_data(resolved, document)
    verdicts: list[str] = []
    by_trace: dict[str, dict[str, str | None]] = {}
    for rec in bundle.records:
        evaluation = dict(rec.evaluation or {})
        if rec.verdict is not None and "verdict" not in evaluation:
            evaluation["verdict"] = rec.verdict
        if rec.benchmark_passed is not None and "benchmark_passed" not in evaluation:
            evaluation["benchmark_passed"] = rec.benchmark_passed
        if rec.workbench_passed is not None and "workbench_passed" not in evaluation:
            evaluation["workbench_passed"] = rec.workbench_passed
        if evaluation:
            raw_label, hybrid_label = _labels_from_evaluation(evaluation)
            by_trace[rec.trace_id] = {
                "raw_judge_label": raw_label,
                "hybrid_judge_label": hybrid_label,
            }
            if rec.evaluation:
                raw = None
                for key in ("verdict", "eval_verdict", "evaluation_verdict", "prediction"):
                    if rec.evaluation.get(key) is not None:
                        raw = rec.evaluation[key]
                        break
                if raw is None:
                    raw = rec.evaluation.get("benchmark_passed")
                verdicts.append(_normalize_label(raw))
                continue
        if rec.evaluation:
            verdicts.append(_normalize_label(None))
        elif rec.verdict is not None:
            verdicts.append(_normalize_label(rec.verdict))
        elif rec.trace_id in by_trace:
            verdicts.append(_normalize_label(by_trace[rec.trace_id].get("raw_judge_label")))
    if not verdicts:
        embedded = _extract_eval_verdicts_from_doc(document)
        if embedded is not None:
            verdicts = embedded
    bundle_id = document.get("bundle_id") if isinstance(document, Mapping) else None
    return str(bundle_id or resolved.stem), verdicts, by_trace


def _matrix_metrics(matrix: Any) -> dict[str, Any]:
    if not isinstance(matrix, Mapping):
        return {
            "tp": None,
            "fp": None,
            "tn": None,
            "fn": None,
            "precision": None,
            "tpr": None,
            "fpr": None,
            "youden_j": None,
            "observed_prevalence": None,
        }
    tp = int(matrix.get("tp") or 0)
    fp = int(matrix.get("fp") or 0)
    tn = int(matrix.get("tn") or 0)
    fn = int(matrix.get("fn") or 0)
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else None
    tpr = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    youden = tpr - fpr if tpr is not None and fpr is not None else None
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "tpr": tpr,
        "fpr": fpr,
        "youden_j": youden,
        "observed_prevalence": (tp + fp) / total if total else None,
    }


def _collect_notes(samples: Sequence[Mapping[str, Any]]) -> list[str]:
    notes: list[str] = []
    for sample in samples:
        for key in ("note", "rationale", "quote", "assistant_response", "explanation"):
            value = sample.get(key)
            if isinstance(value, str) and value.strip():
                notes.append(value)
                break
    return notes[:100]


def execute_calibrate(
    dataset: str | Path,
    *,
    eval_bundle: str | Path | None = None,
    bootstrap_samples: int = 2000,
    out: str | Path | None = None,
) -> Path:
    """Compute Judge calibration metrics and write a redacted JSON report."""

    if bootstrap_samples <= 0:
        raise CLIConfigError("--bootstrap-samples must be > 0")
    dataset_path = Path(dataset)
    document = parse_json_document(dataset_path)
    samples = _extract_samples(document)
    if not samples:
        raise CLIConfigError(f"calibration dataset contains no samples: {dataset_path}")
    eval_bundle_id = "eval-bundle"
    eval_verdicts: list[str] | None = None
    eval_by_trace: dict[str, dict[str, str | None]] = {}
    if eval_bundle is not None:
        eval_bundle_id, eval_verdicts, eval_by_trace = _extract_eval_bundle_verdicts(eval_bundle)

    human: list[str] = []
    raw_labels: list[str] = []
    hybrid_labels: list[str] = []
    unmatched_trace_ids: set[str] = set()
    matched_trace_ids: set[str] = set()
    for sample in samples:
        human.append(_label_from_record(sample, _HUMAN_KEYS))
        trace_id_value = (
            sample.get("trace_id") or sample.get("source_trace_id") or sample.get("traceId")
        )
        trace_id = str(trace_id_value) if trace_id_value is not None else None
        joined: dict[str, str | None] | None = None
        if trace_id is not None and eval_bundle is not None:
            joined = eval_by_trace.get(trace_id)
            if joined is None:
                unmatched_trace_ids.add(trace_id)
            else:
                matched_trace_ids.add(trace_id)
        raw_explicit = _explicit_label(sample, _RAW_KEYS)
        hybrid_explicit = _explicit_label(sample, _HYBRID_KEYS)
        raw_label = raw_explicit
        if raw_label is None and joined is not None:
            raw_label = joined.get("raw_judge_label")
        if raw_label is None:
            raw_label = _label_from_record(sample, _RAW_KEYS)
        hybrid_label = hybrid_explicit
        if hybrid_label is None and joined is not None:
            hybrid_label = joined.get("hybrid_judge_label")
        if hybrid_label is None:
            hybrid_label = raw_label
        raw_labels.append(raw_label)
        hybrid_labels.append(hybrid_label)

    calibration_dataset_id = (
        document.get("calibration_dataset_id")
        if isinstance(document, Mapping) and document.get("calibration_dataset_id")
        else dataset_path.stem
    )
    judge_version = (
        document.get("judge_version")
        if isinstance(document, Mapping) and document.get("judge_version")
        else next(
            (
                str(sample["judge_version"])
                for sample in samples
                if sample.get("judge_version") is not None
            ),
            "judge-v1",
        )
    )
    if eval_verdicts is None and isinstance(document, Mapping):
        eval_verdicts = _extract_eval_verdicts_from_doc(document)
    if eval_verdicts is None:
        eval_verdicts = []

    calibrator = RoganGladenCalibrator(
        calibration_dataset_id=str(calibration_dataset_id),
        eval_bundle_id=str(eval_bundle_id),
        judge_version=str(judge_version),
        bootstrap_samples=bootstrap_samples,
    )
    raw_result = calibrator.calibrate(
        human_labels=human,
        judge_labels=raw_labels,
        eval_verdicts=eval_verdicts,
    )
    hybrid_calibrator = RoganGladenCalibrator(
        calibration_dataset_id=str(calibration_dataset_id),
        eval_bundle_id=str(eval_bundle_id),
        judge_version=str(judge_version),
        bootstrap_samples=bootstrap_samples,
    )
    hybrid_result = hybrid_calibrator.calibrate(
        human_labels=human,
        judge_labels=hybrid_labels,
        eval_verdicts=eval_verdicts,
    )
    comparison = compare_raw_vs_hybrid(
        human_labels=human,
        raw_judge_labels=raw_labels,
        hybrid_judge_labels=hybrid_labels,
        bootstrap_samples=bootstrap_samples,
    )
    raw_matrix_metrics = _matrix_metrics(raw_result.confusion_matrix)
    hybrid_matrix_metrics = _matrix_metrics(hybrid_result.confusion_matrix)
    report: dict[str, Any] = {
        "calibration_dataset_id": str(calibration_dataset_id),
        "eval_bundle_id": str(eval_bundle_id),
        "judge_version": str(judge_version),
        "calibration_status": raw_result.calibration_status,
        "confusion_matrix": raw_result.confusion_matrix,
        "raw_judge_confusion_matrix": raw_result.confusion_matrix,
        "hybrid_judge_confusion_matrix": hybrid_result.confusion_matrix,
        "n_pos": raw_result.n_pos,
        "n_neg": raw_result.n_neg,
        "tp": raw_result.tp,
        "fp": raw_result.fp,
        "tn": raw_result.tn,
        "fn": raw_result.fn,
        "precision": raw_result.precision,
        "tpr": raw_result.tpr,
        "fpr": raw_result.fpr,
        "youden_j": raw_result.youden_j,
        "rg_params": raw_result.rg_params,
        "theta_rg": raw_result.theta_rg,
        "theta_rg_estimate": raw_result.theta_rg_estimate,
        "valid_bootstrap_ratio": raw_result.valid_bootstrap_ratio,
        "dropped_resamples": raw_result.dropped_resamples,
        "bootstrap_samples": raw_result.bootstrap_samples,
        "bootstrap_seed": raw_result.bootstrap_seed,
        "ci_status": raw_result.ci_status,
        "ci_lower": raw_result.ci_lower,
        "ci_upper": raw_result.ci_upper,
        "confidence_interval": raw_result.confidence_interval,
        "raw": raw_result.model_dump(mode="json"),
        "raw_metrics": raw_matrix_metrics,
        "hybrid": hybrid_result.model_dump(mode="json"),
        "hybrid_metrics": hybrid_matrix_metrics,
        "raw_vs_hybrid": comparison.model_dump(mode="json"),
        "sample_count": len(samples),
        "matched_trace_count": len(matched_trace_ids),
        "unmatched_trace_ids": sorted(unmatched_trace_ids),
        "notes": _collect_notes(samples),
    }
    redactor = SecretRedactor()
    cleaned = redact_payload(report, redactor, context="calibration report")
    redactor.assert_no_secrets(canonical_json(cleaned), context="calibration report")
    output_path = (
        Path(out)
        if out is not None
        else dataset_path.with_name(f"{dataset_path.stem}.calibration.json")
    )
    write_json_file(output_path, cleaned, redactor=redactor)
    return output_path
