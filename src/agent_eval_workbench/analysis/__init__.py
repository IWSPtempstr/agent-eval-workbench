"""Deterministic read-only analysis tools and controlled replay facade."""

from agent_eval_workbench.analysis.io_safety import (
    AnalysisError,
    redact_deep,
    resolve_and_read_json,
    validate_root_dir,
)
from agent_eval_workbench.analysis.tools import (
    ReplayPolicy,
    SharedBudgetLedger,
    get_calibration,
    get_decision_point_report,
    get_metrics,
    get_state_diff,
    get_trace_slice,
    get_violations,
    list_failures,
    run_counterfactual_replay,
    verify_citations,
)

__all__ = [
    "AnalysisError",
    "ReplayPolicy",
    "SharedBudgetLedger",
    "get_calibration",
    "get_decision_point_report",
    "get_metrics",
    "get_state_diff",
    "get_trace_slice",
    "get_violations",
    "list_failures",
    "redact_deep",
    "resolve_and_read_json",
    "run_counterfactual_replay",
    "validate_root_dir",
    "verify_citations",
]
