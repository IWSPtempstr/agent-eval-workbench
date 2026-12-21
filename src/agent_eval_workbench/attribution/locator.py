"""Stage 2 root-cause locator: self-healing, substantive filters, and deterministic ranking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.attribution.invariants import GuardCheckedConstraintEngine
from agent_eval_workbench.attribution.taxonomy import (
    CONSTRAINT_TO_CATEGORY,
    ValidationLogEntry,
    agent_rx_category_for,
    resolve_mast_codes,
)
from agent_eval_workbench.attribution.taxonomy import RootCauseCategory as Category
from agent_eval_workbench.evaluation.trajectory_match import arguments_match
from agent_eval_workbench.schemas.results import (
    AttributionResult,
    EvidenceReference,
    RootCauseCandidate,
)

_TERMINAL_CONSTRAINTS = frozenset(
    {
        "INV_PREMATURE_UNVERIFIED_TERMINATION",
        "INV_SIMULATOR_OR_SYSTEM_FAILURE",
        "INV_BUDGET_EXHAUSTED",
    }
)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _trajectory_dict(trajectory: Any) -> dict[str, Any]:
    if isinstance(trajectory, Mapping):
        return dict(trajectory)
    if hasattr(trajectory, "model_dump"):
        try:
            return dict(trajectory.model_dump(mode="json"))
        except TypeError:
            return dict(trajectory.model_dump())
    return {}


def _normalize_entry(entry: Any) -> ValidationLogEntry:
    if isinstance(entry, ValidationLogEntry):
        return entry
    if isinstance(entry, Mapping):
        return ValidationLogEntry.model_validate(dict(entry))
    if hasattr(entry, "model_dump"):
        return ValidationLogEntry.model_validate(_trajectory_dict(entry))
    raise TypeError(
        f"validation_log entries must be ValidationLogEntry or mapping, got {type(entry)}"
    )


def _evidence_tool_name(entry: ValidationLogEntry) -> str | None:
    evidence = entry.evidence
    if isinstance(evidence, Mapping):
        tool_name = evidence.get("tool_name")
    else:
        tool_name = getattr(evidence, "tool_name", None)
    return str(tool_name) if tool_name else None


def _evidence_call_id(entry: ValidationLogEntry) -> str | None:
    evidence = entry.evidence
    if isinstance(evidence, Mapping):
        call_id = evidence.get("call_id")
    else:
        call_id = getattr(evidence, "call_id", None)
    return str(call_id) if call_id else None


def _entry_note(entry: ValidationLogEntry) -> str | None:
    evidence = entry.evidence
    if isinstance(evidence, Mapping):
        note = evidence.get("note") or evidence.get("quote")
    else:
        note = getattr(evidence, "note", None) or getattr(evidence, "quote", None)
    return str(note) if note else None


def _frontier_specs(
    milestone_evaluation: Any, milestone_spec: Any
) -> tuple[list[tuple[str, Mapping[str, Any] | None, str]], bool]:
    frontier = list(_get(milestone_evaluation, "unmet_frontier_nodes", []) or [])
    if not frontier or milestone_spec is None:
        return [], False
    frontier_ids = {str(node) for node in frontier}
    specs: list[tuple[str, Mapping[str, Any] | None, str]] = []
    has_non_tool_node = False
    for node in _get(milestone_spec, "nodes", []) or []:
        node_id = str(_get(node, "node_id", ""))
        if node_id not in frontier_ids:
            continue
        tool_name = str(_get(node, "tool_name", "") or "")
        if not tool_name:
            has_non_tool_node = True
            continue
        required = _get(node, "required_args", None)
        req_map = dict(required) if isinstance(required, Mapping) else None
        mode = str(_get(node, "arg_match_mode", "subset") or "subset")
        specs.append((tool_name, req_map, mode))
    return specs, has_non_tool_node


def _entry_args(entry: ValidationLogEntry, raw_trajectory: Mapping[str, Any]) -> Mapping[str, Any]:
    evidence = entry.evidence
    if isinstance(evidence, Mapping):
        for key in ("arguments", "args", "required_args"):
            value = evidence.get(key)
            if isinstance(value, Mapping):
                return value
    call_id = _evidence_call_id(entry)
    if call_id:
        for step in raw_trajectory.get("steps") or []:
            for call in _get(step, "tool_calls", []) or []:
                if str(_get(call, "call_id", "")) == call_id:
                    arguments = _get(call, "arguments", {}) or {}
                    if isinstance(arguments, Mapping):
                        return arguments
    return {}


def _matches_frontier(
    entry: ValidationLogEntry,
    raw_trajectory: Mapping[str, Any],
    specs: list[tuple[str, Mapping[str, Any] | None, str]],
) -> bool:
    tool_name = _evidence_tool_name(entry)
    if not tool_name:
        return False
    actual_args = _entry_args(entry, raw_trajectory)
    for frontier_tool, required_args, mode in specs:
        if tool_name != frontier_tool:
            continue
        if required_args is None and mode != "ignore":
            if mode == "exact":
                if arguments_match(dict(actual_args), {}, mode):  # type: ignore[arg-type]
                    return True
                continue
            return True
        if arguments_match(dict(actual_args), dict(required_args or {}), mode):  # type: ignore[arg-type]
            return True
    return False


class Stage2RootCauseLocator:
    """Select root-cause candidates from stage 1 validation logs without inventing labels."""

    attributor_version = "stage2-rule-locator-1.0.0"

    def __init__(
        self,
        attributor_version: str | None = None,
        engine: GuardCheckedConstraintEngine | None = None,
    ) -> None:
        if attributor_version is not None:
            self.attributor_version = attributor_version
        self.engine = engine or GuardCheckedConstraintEngine()

    def locate(
        self,
        trajectory: Any,
        *,
        validation_log: Sequence[Any] | None = None,
        milestone_evaluation: Any = None,
        milestone_spec: Any = None,
        terminal_symptom: str | None = None,
        tool_schemas: Any = None,
        guardrail_policy: Mapping[str, Any] | None = None,
        simulator_policy: Mapping[str, Any] | None = None,
        requires_write: bool | None = None,
    ) -> AttributionResult:
        raw_trajectory = _trajectory_dict(trajectory)
        trace_id_value = _get(trajectory, "trace_id") or raw_trajectory.get("trace_id")
        if not trace_id_value:
            raise ValueError("trajectory must provide a non-empty trace_id")
        trace_id = str(trace_id_value)
        trajectory_status = str(_get(trajectory, "status") or raw_trajectory.get("status") or "")
        if validation_log is None:
            entries = self.engine.check(
                trajectory,
                tool_schemas=tool_schemas,
                guardrail_policy=guardrail_policy,
                simulator_policy=simulator_policy,
                milestone_spec=milestone_spec,
                requires_write=requires_write,
            )
        else:
            entries = [_normalize_entry(entry) for entry in validation_log]
        entries = [entry for entry in entries if entry.guard_matched]

        frontier_nodes = list(_get(milestone_evaluation, "unmet_frontier_nodes", []) or [])
        frontier_specs, has_non_tool_frontier = _frontier_specs(
            milestone_evaluation, milestone_spec
        )
        guardrail_violated = bool(_get(milestone_evaluation, "guardrail_violated", False))

        annotated: list[ValidationLogEntry] = []
        for entry in entries:
            if entry.blocks_dag_frontier is not None:
                annotated.append(entry)
                continue
            blocks = False
            if guardrail_violated and entry.constraint_id == "INV_GUARDRAIL_TRIGGERED":
                blocks = True
            if frontier_nodes:
                if milestone_spec is None:
                    blocks = True
                elif _matches_frontier(entry, raw_trajectory, frontier_specs):
                    blocks = True
                elif has_non_tool_frontier:
                    blocks = True
                elif entry.constraint_id in _TERMINAL_CONSTRAINTS:
                    blocks = True
            annotated.append(entry.model_copy(update={"blocks_dag_frontier": blocks}))

        violated = [entry for entry in annotated if entry.violated]
        active = [entry for entry in violated if entry.recovered_at_step is None]
        has_dag_context = milestone_evaluation is not None or milestone_spec is not None

        def substantive(entry: ValidationLogEntry) -> bool:
            if entry.blocks_dag_frontier:
                return True
            category = CONSTRAINT_TO_CATEGORY.get(entry.constraint_id)
            if category is Category.GUARDRAIL_TRIGGERED:
                return True
            if entry.constraint_id in _TERMINAL_CONSTRAINTS:
                return True
            return not has_dag_context

        terminal_status = trajectory_status not in {"", "completed"}
        if has_dag_context:
            pool = [entry for entry in active if substantive(entry)]
        elif terminal_status:
            pool = [
                entry
                for entry in active
                if entry.constraint_id in _TERMINAL_CONSTRAINTS
                or CONSTRAINT_TO_CATEGORY.get(entry.constraint_id) is Category.GUARDRAIL_TRIGGERED
            ]
        else:
            pool = active

        if not pool:
            symptom = terminal_symptom
            if symptom is None and trajectory_status and trajectory_status != "completed":
                symptom = trajectory_status
            return AttributionResult(
                source_trace_id=trace_id,
                attributor_version=self.attributor_version,
                first_faulty_step=None,
                faulty_actor_id=None,
                root_cause_candidates=[],
                terminal_symptom=symptom,
                evidence=[],
                confidence=None,
                verification_status="inconclusive",
                primary_mast_code=None,
                secondary_mast_codes=[],
                agent_rx_category=None,
                validation_log=list(annotated),
            )

        ordered = sorted(
            pool,
            key=lambda entry: (
                -(entry.severity_tier if entry.severity_tier is not None else 0),
                -(1 if entry.blocks_dag_frontier else 0),
                entry.step_index if entry.step_index is not None else 10**9,
                entry.constraint_id,
            ),
        )
        top = ordered[0]
        first_step = top.step_index
        faulty_actor = top.actor_id
        if faulty_actor is None and first_step is not None:
            for step in raw_trajectory.get("steps") or []:
                if int(_get(step, "step_index", -1)) == first_step:
                    faulty_actor = _get(step, "actor_id")
                    break

        top_category = CONSTRAINT_TO_CATEGORY.get(top.constraint_id)
        top_agent_rx = agent_rx_category_for(top_category)
        primary_mast, secondary_mast = resolve_mast_codes(top_category)

        candidates: list[RootCauseCandidate] = []
        for entry in ordered:
            category = CONSTRAINT_TO_CATEGORY.get(entry.constraint_id)
            agent_rx = agent_rx_category_for(category)
            code_primary, code_secondary = resolve_mast_codes(category)
            note = _entry_note(entry)
            candidates.append(
                RootCauseCandidate(
                    step_index=entry.step_index,
                    first_faulty_step=entry.step_index,
                    actor_id=entry.actor_id,
                    faulty_actor_id=entry.actor_id,
                    constraint_id=entry.constraint_id,
                    category=category.value if category else None,
                    agent_rx_category=agent_rx.value if agent_rx else None,
                    primary_mast_code=code_primary,
                    mast_code=code_primary,
                    secondary_mast_codes=code_secondary,
                    severity_tier=entry.severity_tier,
                    blocks_dag_frontier=entry.blocks_dag_frontier,
                    recovered_at_step=entry.recovered_at_step,
                    rationale=note,
                    summary=note or f"{entry.constraint_id} violated",
                    confidence=None,
                    evidence=[entry.evidence] if entry.evidence is not None else [],
                )
            )

        evidence_refs: list[EvidenceReference] = []
        for entry in ordered:
            evidence = entry.evidence
            if isinstance(evidence, EvidenceReference):
                evidence_refs.append(evidence)
            elif isinstance(evidence, Mapping):
                try:
                    evidence_refs.append(EvidenceReference.model_validate(dict(evidence)))
                except (ValidationError, TypeError):
                    evidence_refs.append(
                        EvidenceReference(
                            step_index=entry.step_index,
                            source="validation_log",
                            constraint_id=entry.constraint_id,
                            note=_entry_note(entry) or entry.constraint_id,
                        )
                    )
            else:
                evidence_refs.append(
                    EvidenceReference(
                        step_index=entry.step_index,
                        source="validation_log",
                        constraint_id=entry.constraint_id,
                        note=str(evidence)
                        if evidence is not None
                        else (_entry_note(entry) or entry.constraint_id),
                    )
                )

        if terminal_symptom is None:
            if trajectory_status and trajectory_status != "completed":
                terminal_symptom = trajectory_status
            else:
                terminal_symptom = _entry_note(top) or f"{top.constraint_id}@{top.step_index}"

        return AttributionResult(
            source_trace_id=trace_id,
            attributor_version=self.attributor_version,
            first_faulty_step=first_step,
            faulty_actor_id=str(faulty_actor) if faulty_actor is not None else None,
            root_cause_candidates=candidates,
            terminal_symptom=terminal_symptom,
            evidence=evidence_refs,
            confidence=None,
            verification_status="rule_supported",
            primary_mast_code=primary_mast,
            secondary_mast_codes=secondary_mast,
            agent_rx_category=top_agent_rx.value if top_agent_rx else None,
            validation_log=list(annotated),
        )


__all__ = ["Stage2RootCauseLocator"]
