"""Derived-record ingestion mixin (metrics, replays, calibration)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_eval_workbench.bundle.normalize import (
    _as_bool,
    _as_dict,
    _as_float,
    _as_int,
    _as_list,
    _extract_trajectory_steps,
    _matrix_metrics,
    _normalize_confusion,
    _normalize_decoy,
    _normalize_replay_arm,
    _normalize_steps,
    _normalize_suite,
)


class _RecordsMixin:
    def _add_metrics(self, entry: Any, *, context: Mapping[str, Any] | None = None) -> None:
        data = _as_dict(entry)
        ctx = dict(context or {})
        for key in ("model", "model_name", "model_id", "domain", "suite", "split"):
            if data.get(key) is not None:
                if key in ("model", "model_name", "model_id"):
                    ctx["model"] = str(data[key])
                elif key == "domain":
                    ctx["domain"] = str(data[key])
                else:
                    ctx["suite"] = _normalize_suite(data[key])
        if "pass_pow_k" not in data:
            for alias in ("pass_hat_k", "pass_k"):
                if alias in data:
                    data["pass_pow_k"] = data[alias]
                    break
        record = {**data, "_context": ctx}
        self._append_unique(self._metrics, record)

    def _add_replay(self, entry: Any) -> None:
        data = _as_dict(entry)
        if "control_runs" in data or "treatment_runs" in data:
            source_trace_id = str(data.get("source_trace_id") or data.get("trace_id") or "")
            control_runs = data.get("control_runs") or data.get("control") or []
            treatment_runs = data.get("treatment_runs") or data.get("treatment") or []
            record = {
                "source_trace_id": source_trace_id,
                "replay_trace_id": str(
                    data.get("replay_trace_id")
                    or source_trace_id
                    or f"replay-{len(self._replays) + 1}"
                ),
                "replay_mode": "counterfactual_replay",
                "replay_from_step": _as_int(data.get("from_step") or data.get("replay_from_step")),
                "counterfactual_patch": data.get("patch") or data.get("counterfactual_patch"),
                "outcome": data.get("outcome") or "inconclusive",
                "delta_success_rate": _as_float(data.get("delta_success_rate")),
                "control_success_rate": _as_float(
                    data.get("control_success_rate")
                    if data.get("control_success_rate") is not None
                    else data.get("control_success_rate")
                ),
                "treatment_success_rate": _as_float(data.get("treatment_success_rate")),
                "control_gradable_count": _as_int(data.get("control_gradable_count")),
                "treatment_gradable_count": _as_int(data.get("treatment_gradable_count")),
                "paired_gradable_count": _as_int(data.get("paired_gradable_count")),
                "control": _normalize_replay_arm(control_runs),
                "treatment": _normalize_replay_arm(treatment_runs),
                "passed": _as_bool(data.get("passed") or data.get("success")),
                "status": data.get("status"),
                "error": data.get("error"),
                "diff_summary": data.get("diff_summary")
                or {
                    "outcome": data.get("outcome"),
                    "delta_success_rate": data.get("delta_success_rate"),
                },
            }
            control_rate = record["control_success_rate"]
            if control_rate is None:
                record["control_success_rate"] = _as_float(
                    data.get("control_success_rate") or (record["control"].get("success_rate"))
                )
            treatment_rate = record["treatment_success_rate"]
            if treatment_rate is None:
                record["treatment_success_rate"] = _as_float(
                    data.get("treatment_success_rate") or (record["treatment"].get("success_rate"))
                )
            self._append_unique(self._replays, record)
            return

        source_trace_id = str(
            data.get("source_trace_id") or data.get("parent_trace_id") or data.get("trace_id") or ""
        )
        replay_steps = _extract_trajectory_steps(
            data.get("replay_trajectory")
            if data.get("replay_trajectory") is not None
            else data.get("trajectory")
        )
        if not replay_steps and isinstance(data.get("steps"), list):
            replay_steps = _normalize_steps(data.get("steps"))
        record = {
            "source_trace_id": source_trace_id,
            "replay_trace_id": str(
                data.get("replay_trace_id") or f"replay-{len(self._replays) + 1}"
            ),
            "replay_mode": data.get("replay_mode") or data.get("mode") or "counterfactual_replay",
            "parent_trace_id": data.get("parent_trace_id") or source_trace_id or None,
            "replay_from_step": _as_int(data.get("replay_from_step")),
            "checkpoint_ref": data.get("checkpoint_ref"),
            "cache_bypassed": _as_bool(data.get("cache_bypassed")),
            "counterfactual_patch": data.get("counterfactual_patch"),
            "override_system_prompt": data.get("override_system_prompt"),
            "inject_hint": data.get("inject_hint"),
            "patch_memory": data.get("patch_memory"),
            "override_context_policy": data.get("override_context_policy"),
            "passed": _as_bool(data.get("passed")),
            "success": _as_bool(data.get("success")),
            "status": data.get("status"),
            "error": data.get("error"),
            "diff_summary": data.get("diff_summary"),
            "replay_bundle_id": data.get("replay_bundle_id"),
            "control": {"trace_id": source_trace_id, "steps": []},
            "treatment": {
                "trace_id": str(data.get("replay_trace_id") or ""),
                "steps": replay_steps,
            },
        }
        self._append_unique(self._replays, record)

    def _add_calibration(self, entry: Any) -> None:
        if entry is None:
            return
        if (
            isinstance(entry, Mapping)
            and "records" in entry
            and not any(
                key in entry
                for key in ("calibration_dataset_id", "confusion_matrix", "judge_version")
            )
        ):
            self._add_calibration(entry.get("records"))
            return
        if isinstance(entry, (list, tuple)):
            for item in entry:
                self._add_calibration(item)
            return
        data = _as_dict(entry)
        raw_matrix = _normalize_confusion(data.get("raw_judge_confusion_matrix"))
        hybrid_matrix = _normalize_confusion(data.get("hybrid_judge_confusion_matrix"))
        base_matrix = _normalize_confusion(data.get("confusion_matrix"))
        top_matrix = None
        if all(_as_int(data.get(k)) is not None for k in ("tp", "fp", "tn", "fn")):
            top_matrix = {
                key: int(_as_int(data.get(key)))  # type: ignore[arg-type]
                for key in ("tp", "fp", "tn", "fn")
            }
        raw_final = raw_matrix or base_matrix or top_matrix
        hybrid_final = hybrid_matrix or base_matrix or top_matrix
        raw_metrics = _matrix_metrics(raw_final)
        hybrid_metrics = _matrix_metrics(hybrid_final)
        if raw_metrics["tpr"] is None and _as_float(data.get("tpr")) is not None and not raw_matrix:
            raw_metrics["tpr"] = _as_float(data.get("tpr"))
        if raw_metrics["fpr"] is None and _as_float(data.get("fpr")) is not None and not raw_matrix:
            raw_metrics["fpr"] = _as_float(data.get("fpr"))
        if (
            raw_metrics["precision"] is None
            and _as_float(data.get("precision")) is not None
            and not raw_matrix
        ):
            raw_metrics["precision"] = _as_float(data.get("precision"))
        if (
            raw_metrics["youden_j"] is None
            and _as_float(data.get("youden_j")) is not None
            and not raw_matrix
        ):
            raw_metrics["youden_j"] = _as_float(data.get("youden_j"))

        rg_params = data.get("rg_params") if isinstance(data.get("rg_params"), Mapping) else {}
        p_raw = _as_float(rg_params.get("p_raw"))
        if p_raw is None:
            p_raw = raw_metrics["observed_prevalence"]
        theta_rg = _as_float(data.get("theta_rg"))
        if theta_rg is None:
            theta_rg = _as_float(data.get("theta_rg_estimate"))
        if theta_rg is None:
            tpr = raw_metrics["tpr"]
            fpr = raw_metrics["fpr"]
            if p_raw is not None and tpr is not None and fpr is not None and tpr != fpr:
                theta_rg = max(0.0, min(1.0, (p_raw - fpr) / (tpr - fpr)))
        ci_raw = data.get("confidence_interval")
        ci_lower = _as_float(data.get("ci_lower"))
        ci_upper = _as_float(data.get("ci_upper"))
        if (
            (ci_lower is None or ci_upper is None)
            and isinstance(ci_raw, (list, tuple))
            and len(ci_raw) == 2
        ):
            ci_lower = _as_float(ci_raw[0]) if ci_lower is None else ci_lower
            ci_upper = _as_float(ci_raw[1]) if ci_upper is None else ci_upper
        hybrid_prevalence = hybrid_metrics["observed_prevalence"]
        raw_prevalence = raw_metrics["observed_prevalence"]
        if p_raw is None:
            p_raw = raw_prevalence
        shift = (
            theta_rg - raw_prevalence
            if theta_rg is not None and raw_prevalence is not None
            else None
        )
        decoys = (
            data.get("false_positive_decoys")
            or data.get("false_positive_decoy")
            or data.get("decoys")
            or data.get("decoy_rows")
            or []
        )
        normalized_decoys = [_normalize_decoy(item) for item in _as_list(decoys)]
        record = {
            "calibration_dataset_id": data.get("calibration_dataset_id"),
            "eval_bundle_id": data.get("eval_bundle_id"),
            "judge_version": data.get("judge_version"),
            "calibration_status": data.get("calibration_status"),
            "ci_status": data.get("ci_status"),
            "raw": raw_metrics,
            "hybrid": hybrid_metrics,
            "debiased": {
                "raw_prevalence": p_raw,
                "hybrid_prevalence": hybrid_prevalence,
                "rg_debiased_prevalence": theta_rg,
                "theta_rg": theta_rg,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "confidence_interval": list(ci_raw) if isinstance(ci_raw, (list, tuple)) else None,
                "valid_bootstrap_ratio": _as_float(data.get("valid_bootstrap_ratio")),
                "dropped_resamples": _as_int(data.get("dropped_resamples")),
                "bootstrap_samples": _as_int(data.get("bootstrap_samples")),
                "bootstrap_seed": _as_int(data.get("bootstrap_seed")),
                "shift_raw_to_rg": shift,
            },
            "false_positive_decoys": [d for d in normalized_decoys if d is not None],
            "rg_params": dict(rg_params),
            "_context": {
                "model": data.get("model") or data.get("model_name"),
                "domain": data.get("domain"),
                "suite": data.get("suite"),
            },
        }
        self._append_unique(self._calibrations, record)
