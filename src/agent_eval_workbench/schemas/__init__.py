"""Pydantic schemas for immutable trajectories and independent derived results."""

from agent_eval_workbench.schemas.bundle import (
    EvalBundle,
    ExecutionSpec,
    ExperimentSpec,
    TrialKey,
    compute_execution_fingerprint,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import (
    AttributionResult,
    CalibrationResult,
    CostResult,
    EvaluationResult,
    EvidenceReference,
    MetricsResult,
    ReplayRun,
    RootCauseCandidate,
)
from agent_eval_workbench.schemas.trajectory import (
    SCHEMA_VERSION,
    TRAJECTORY_IR_JSON_SCHEMA,
    TRAJECTORY_IR_SCHEMA,
    AgentMeta,
    EnvStateSnapshotRef,
    HarnessTelemetry,
    RuntimeCostSnapshot,
    SimulatorMeta,
    StepErrorInfo,
    StepRecord,
    TokenBreakdown,
    ToolCallRecord,
    ToolOutputRecord,
    TraceCapabilities,
    TrajectoryIR,
    UsageLedgers,
    export_trajectory_ir_json_schema,
)

_DECISION_POINT_EXPORTS = (
    "BehaviorFrame",
    "BehaviorSpec",
    "DecisionPointBenchmark",
    "DecisionPointCalibrationSummary",
    "DecisionPointEvaluation",
    "DecisionPointInstance",
    "DecisionPointPrefixMessage",
    "DecisionPointRolloutTurn",
    "DecisionPointVerdict",
    "InputSource",
    "MiningReport",
    "SimulatedToolOutputRecord",
    "compute_content_sha256",
)
_LAZY_EXPORTS: dict[str, str] = {
    name: "agent_eval_workbench.schemas.decision_point" for name in _DECISION_POINT_EXPORTS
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
    "SCHEMA_VERSION",
    "TRAJECTORY_IR_JSON_SCHEMA",
    "TRAJECTORY_IR_SCHEMA",
    "AgentMeta",
    "AttributionResult",
    "BehaviorFrame",
    "BehaviorSpec",
    "CalibrationResult",
    "CostResult",
    "DecisionPointBenchmark",
    "DecisionPointCalibrationSummary",
    "DecisionPointEvaluation",
    "DecisionPointInstance",
    "DecisionPointPrefixMessage",
    "DecisionPointRolloutTurn",
    "DecisionPointVerdict",
    "EnvStateSnapshotRef",
    "EvalBundle",
    "EvaluationResult",
    "EvidenceReference",
    "ExecutionSpec",
    "ExperimentSpec",
    "HarnessTelemetry",
    "InputSource",
    "MetricsResult",
    "MiningReport",
    "ReplayRun",
    "RootCauseCandidate",
    "RuntimeCostSnapshot",
    "SimulatorMeta",
    "SimulatedToolOutputRecord",
    "StepErrorInfo",
    "StepRecord",
    "TokenBreakdown",
    "ToolCallRecord",
    "ToolOutputRecord",
    "TraceCapabilities",
    "TrajectoryIR",
    "TrialKey",
    "UsageLedgers",
    "canonical_json",
    "compute_content_sha256",
    "compute_execution_fingerprint",
    "export_trajectory_ir_json_schema",
]
