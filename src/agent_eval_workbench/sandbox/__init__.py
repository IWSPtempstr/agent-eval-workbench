"""Sandbox, cassette storage, and deterministic environment utilities."""

from agent_eval_workbench.sandbox.anchor_sandbox import (
    AnchorAstValidator,
    AnchorCandidate,
    AnchorSandboxError,
    AnchorSubprocessRunner,
)
from agent_eval_workbench.sandbox.cassette import (
    CassetteError,
    CassetteImmutableError,
    CassetteIntegrityError,
    CassetteNotFoundError,
    CassetteReadOnlyError,
    CassetteStore,
    compute_cassette_id,
)
from agent_eval_workbench.sandbox.fault_injector import (
    AfterToolCallHook,
    BeforeToolCallHook,
    ChaosCase,
    DeterministicFaultInjector,
    FaultInjectionEvent,
    FaultType,
)
from agent_eval_workbench.sandbox.state_machine import (
    SnapshotRecord,
    SnapshotStore,
    StateDiff,
    StateDiffEntry,
    StatefulSandbox,
    compute_state_diff,
)
from agent_eval_workbench.sandbox.user_simulator import (
    DEFAULT_DERAILMENT_MARKERS,
    DeterministicUserSimulator,
    SimulatorConfig,
    SimulatorTurnResult,
)

__all__ = [
    "AnchorAstValidator",
    "AnchorCandidate",
    "AnchorSandboxError",
    "AnchorSubprocessRunner",
    "CassetteError",
    "CassetteImmutableError",
    "CassetteIntegrityError",
    "CassetteNotFoundError",
    "CassetteReadOnlyError",
    "CassetteStore",
    "compute_cassette_id",
    "AfterToolCallHook",
    "BeforeToolCallHook",
    "ChaosCase",
    "DeterministicFaultInjector",
    "FaultInjectionEvent",
    "FaultType",
    "SnapshotRecord",
    "SnapshotStore",
    "StateDiff",
    "StateDiffEntry",
    "StatefulSandbox",
    "compute_state_diff",
    "DEFAULT_DERAILMENT_MARKERS",
    "DeterministicUserSimulator",
    "SimulatorConfig",
    "SimulatorTurnResult",
]
