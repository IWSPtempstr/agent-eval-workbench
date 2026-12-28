"""Independent deterministic evaluation components (lazy exports)."""

from __future__ import annotations

_LAZY_EXPORTS: dict[str, str] = {
    "CalibrationResult": "agent_eval_workbench.evaluation.calibration",
    "ComparisonResult": "agent_eval_workbench.evaluation.calibration",
    "KappaResult": "agent_eval_workbench.evaluation.calibration",
    "RoganGladenCalibrator": "agent_eval_workbench.evaluation.calibration",
    "compare_raw_vs_hybrid": "agent_eval_workbench.evaluation.calibration",
    "compute_cohens_kappa": "agent_eval_workbench.evaluation.calibration",
    "ContinuationResult": "agent_eval_workbench.evaluation.decision_point_judge",
    "DecisionPointCalibrationSummary": "agent_eval_workbench.schemas.decision_point",
    "DecisionPointContinuationRunner": "agent_eval_workbench.evaluation.decision_point_judge",
    "DecisionPointRolloutRunner": "agent_eval_workbench.evaluation.decision_point_rollout",
    "DualAxisDecisionPointJudge": "agent_eval_workbench.evaluation.decision_point_judge",
    "calibrate_decision_point_violations": "agent_eval_workbench.evaluation.decision_point_judge",
    "classify_tool_call_readonly": "agent_eval_workbench.evaluation.decision_point_readonly",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = sorted(_LAZY_EXPORTS)
