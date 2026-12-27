"""Independent deterministic evaluation components."""

from agent_eval_workbench.evaluation.calibration import (
    ComparisonResult,
    KappaResult,
    RoganGladenCalibrator,
    compare_raw_vs_hybrid,
    compute_cohens_kappa,
)
from agent_eval_workbench.evaluation.judge import (
    EvidenceAnchor,
    HybridJudgeEvaluator,
    JudgeMode,
    JudgeVerdict,
    Layer1EnvDiffGate,
    Layer1GateResult,
    Layer2EvidenceJudge,
    Layer2JudgeResult,
)
from agent_eval_workbench.evaluation.milestone_dag import (
    GuardrailRule,
    MilestoneDAGEvaluator,
    MilestoneDAGSpec,
    MilestoneEvaluation,
    MilestoneNode,
)
from agent_eval_workbench.evaluation.pairwise import (
    DirectionalVerdict,
    PairwiseJudge,
    PairwiseResult,
    PairwiseVerdict,
)
from agent_eval_workbench.evaluation.trajectory_match import (
    ArgMatchMode,
    TrajectoryMatchEvaluator,
    TrajectoryMatchMode,
    TrajectoryMatchResult,
    arguments_match,
    normalize_arguments,
)

_LAZY_EXPORTS: dict[str, str] = {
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


__all__ = [
    "ArgMatchMode",
    "ComparisonResult",
    "ContinuationResult",
    "DecisionPointCalibrationSummary",
    "DecisionPointContinuationRunner",
    "DecisionPointRolloutRunner",
    "DirectionalVerdict",
    "DualAxisDecisionPointJudge",
    "EvidenceAnchor",
    "GuardrailRule",
    "HybridJudgeEvaluator",
    "JudgeMode",
    "JudgeVerdict",
    "KappaResult",
    "Layer1EnvDiffGate",
    "Layer1GateResult",
    "Layer2EvidenceJudge",
    "Layer2JudgeResult",
    "MilestoneDAGEvaluator",
    "MilestoneDAGSpec",
    "MilestoneEvaluation",
    "MilestoneNode",
    "PairwiseJudge",
    "PairwiseResult",
    "PairwiseVerdict",
    "RoganGladenCalibrator",
    "TrajectoryMatchEvaluator",
    "TrajectoryMatchMode",
    "TrajectoryMatchResult",
    "arguments_match",
    "calibrate_decision_point_violations",
    "classify_tool_call_readonly",
    "compare_raw_vs_hybrid",
    "compute_cohens_kappa",
    "normalize_arguments",
]
