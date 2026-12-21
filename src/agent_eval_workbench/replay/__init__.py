"""Exact and stateful checkpoint replay."""

from agent_eval_workbench.replay.counterfactual import (
    CounterfactualImmutabilityError,
    CounterfactualOutcome,
    CounterfactualPatch,
    CounterfactualReport,
    CounterfactualTrialResult,
    PairedCounterfactualRunner,
)
from agent_eval_workbench.replay.engine import (
    CassetteMismatchError,
    ReplayEngine,
)

__all__ = [
    "CassetteMismatchError",
    "CounterfactualImmutabilityError",
    "CounterfactualOutcome",
    "CounterfactualPatch",
    "CounterfactualReport",
    "CounterfactualTrialResult",
    "PairedCounterfactualRunner",
    "ReplayEngine",
]
