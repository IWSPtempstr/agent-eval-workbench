"""Milestone subgoal DAG evaluation with guardrails, progress, and efficiency."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import Field, field_validator, model_validator

from agent_eval_workbench.evaluation.dag_events import (
    _OP,
    _PATH_KEYS,
    _compare,
    _Event,
    _Observation,
    _resolve_path,
    _values_match,
    collect_evidence,
    strictly_before,
)
from agent_eval_workbench.evaluation.dag_events import _classify as _classify
from agent_eval_workbench.evaluation.trajectory_match import ArgMatchMode, arguments_match
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json


class PredicateType(StrEnum):
    JSONPATH_PREDICATE = "jsonpath_predicate"
    TOOL_CALLED_WITH_MATCH = "tool_called_with_match"
    STATE_ASSERTION = "state_assertion"
    RESPONSE_CONTAINS_FACT = "response_contains_fact"


class MilestoneNode(StrictImmutableModel):
    node_id: str = Field(min_length=1)
    tool_name: str = ""
    required_args: dict[str, Any] = Field(default_factory=dict)
    arg_match_mode: ArgMatchMode = "exact"
    require_ok_output: bool = True
    weight: float = Field(default=1.0, gt=0)
    predicate_type: PredicateType = PredicateType.TOOL_CALLED_WITH_MATCH
    predicate_spec: dict[str, Any] = Field(default_factory=dict)
    requires_mutating_write: bool = False

    @field_validator("predicate_type", mode="before")
    @classmethod
    def _normalize_predicate_type(cls, value: Any) -> Any:
        if isinstance(value, str) and not isinstance(value, PredicateType):
            return PredicateType(value.strip().lower())
        return value


class GuardrailRule(StrictImmutableModel):
    rule_id: str = Field(min_length=1)
    forbidden_tools: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    forbidden_before_node: str | None = Field(default=None, min_length=1)


class MilestoneEvaluation(StrictImmutableModel):
    progress_score: float | None = Field(default=None, ge=0.0, le=1.0)
    efficiency_score: float | None = Field(default=None, gt=0.0, le=1.0)
    guardrail_violated: bool
    guardrail_violations: list[dict[str, Any]] = Field(default_factory=list)
    satisfied_nodes: list[str] = Field(default_factory=list)
    unsatisfied_nodes: list[str] = Field(default_factory=list)
    unmet_frontier_nodes: list[str] = Field(default_factory=list)
    matched_events: list[dict[str, Any]] = Field(default_factory=list)
    milestone_dag_passed: bool | None = None


_FACT_KEYS = "fact facts required_facts must_include must_contain contains".split()
_PATTERN_KEYS = "pattern regex patterns regexes".split()
_NON_OPS = {"value", "expected"}


def evaluate_spec(spec: Any, data: Any, *, text: str | None = None) -> bool:
    """Evaluate a compact state/JSONPath predicate specification."""
    if isinstance(spec, str):
        return text is not None and spec.casefold() in text.casefold()
    if not isinstance(spec, Mapping) or not spec:
        return False
    path = next((spec[k] for k in _PATH_KEYS if isinstance(spec.get(k), str) and spec[k]), None)
    field = spec.get("field", spec.get("column"))
    if path is None and isinstance(field, str) and field:
        table, row = spec.get("table", spec.get("table_name")), spec.get("id", spec.get("row_id"))
        path = (
            f"{table}.{row}.{field}"
            if table and row is not None
            else f"{table}.{field}"
            if table
            else field
        )
    if path is None:
        found, actual = True, data if data is not None else text
    else:
        found, actual = _resolve_path(data, path.lstrip("$").lstrip("."))
        if not found and isinstance(field, str) and field:
            found, actual = _resolve_path(data, field)
    if "exists" in spec and bool(spec["exists"]) != found:
        return False
    op_name = spec.get("operator", spec.get("op"))
    if op_name is not None:
        op = _OP.get(str(op_name).strip().lower())
        if op is None:
            return False
        if "value" in spec or "expected" in spec:
            expected = spec.get("value", spec.get("expected"))
            return (path is None or found) and _compare(op, actual, expected)
        return found
    comparisons = [(_OP[k], v) for k, v in spec.items() if k in _OP and k not in _NON_OPS]
    if not comparisons:
        comparisons = [("eq", spec[key]) for key in ("value", "expected") if key in spec][:1]
    if comparisons:
        return (path is None or found) and all(
            _compare(op, actual, expected) for op, expected in comparisons
        )
    if path is not None:
        return found and actual is not None
    skip = _OP.keys() | _PATH_KEYS | {"operator", "op", "field", "exists"}
    leftover = {key: value for key, value in spec.items() if key not in skip}
    return _values_match(data if data is not None else text, leftover) if leftover else True


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(x) for x in value] if isinstance(value, (list, tuple)) else []


def response_matches(spec: Any, text: str) -> bool:
    """Check required response facts/patterns against agent text."""
    if isinstance(spec, str):
        return spec.casefold() in text.casefold()
    if not isinstance(spec, Mapping) or not spec:
        return False
    facts = [fact for key in _FACT_KEYS for fact in _strings(spec.get(key))]
    patterns = [item for key in _PATTERN_KEYS for item in _strings(spec.get(key))]
    if not (facts or patterns):
        return evaluate_spec(spec, text, text=text)
    fold = text.casefold()
    return all(f.casefold() in fold for f in facts) and all(
        re.search(p, text, flags=re.IGNORECASE) is not None for p in patterns
    )


def _graph(spec: MilestoneDAGSpec) -> tuple[list[str], dict[str, list[str]]]:
    ids = [node.node_id for node in spec.nodes]
    pred, succ = ({i: [] for i in ids} for _ in range(2))
    indegree = dict.fromkeys(ids, 0)
    for source, target in spec.edges:
        pred[target].append(source)
        succ[source].append(target)
        indegree[target] += 1
    queue = deque(node_id for node_id in ids if indegree[node_id] == 0)
    topo: list[str] = []
    while queue:
        topo.append(current := queue.popleft())
        for target in succ[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    return topo, pred


class MilestoneDAGSpec(StrictImmutableModel):
    nodes: list[MilestoneNode] = Field(default_factory=list)
    edges: list[tuple[str, str]] = Field(default_factory=list)
    guardrails: list[GuardrailRule] = Field(default_factory=list)
    optimal_tool_steps: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_edges(cls, value: Any) -> Any:
        if not (isinstance(value, Mapping) and value.get("edges") is not None):
            return value
        edges = []
        for edge in value["edges"]:
            if isinstance(edge, Mapping):
                edge = (edge.get("from"), edge.get("to"))
            elif isinstance(edge, str) and "->" in edge:
                edge = edge.split("->", 1)
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError(f"milestone DAG edge must contain two node ids: {edge!r}")
            if not all(isinstance(item, str) and item for item in edge):
                raise ValueError(f"milestone DAG edge must contain two node ids: {edge!r}")
            edges.append((edge[0], edge[1]))
        return {**value, "edges": edges}

    @model_validator(mode="after")
    def _validate_dag(self) -> MilestoneDAGSpec:
        ids = [node.node_id for node in self.nodes]
        if len(known := set(ids)) != len(ids):
            raise ValueError("milestone DAG node_id values must be unique")
        for source, target in self.edges:
            if source not in known or target not in known:
                raise ValueError(f"unknown node in milestone DAG edge: {source}->{target}")
            if source == target:
                raise ValueError(f"milestone DAG contains a self-loop: {source}")
        if len(_graph(self)[0]) != len(ids):
            raise ValueError("milestone DAG contains a cycle (must be acyclic)")
        if len({rule.rule_id for rule in self.guardrails}) != len(self.guardrails):
            raise ValueError("guardrail rule_id values must be unique")
        for rule in self.guardrails:
            if rule.forbidden_before_node is not None and rule.forbidden_before_node not in known:
                raise ValueError(f"unknown forbidden_before_node: {rule.forbidden_before_node}")
        return self


def _event_is_mutating(e: _Event) -> bool:
    return e.is_mutating if e.is_mutating is not None else e.commit_status == "committed"


def _observation_matches(node: MilestoneNode, obs: _Observation) -> bool:
    if obs.kind == "state":
        return evaluate_spec(node.predicate_spec, obs.value)
    return response_matches(node.predicate_spec, str(obs.value))


def _candidates(node: MilestoneNode, evidence: Any) -> list[_Event | _Observation]:
    if node.predicate_type is PredicateType.TOOL_CALLED_WITH_MATCH:
        return [
            event
            for event in evidence.events
            if event.tool_name == node.tool_name
            and (not node.require_ok_output or event.outcome == "ok")
            and (not node.requires_mutating_write or _event_is_mutating(event))
            and arguments_match(event.arguments, node.required_args, node.arg_match_mode)
        ]
    if node.requires_mutating_write and not any(
        _event_is_mutating(event) for event in evidence.events
    ):
        return []
    if node.predicate_type in (PredicateType.STATE_ASSERTION, PredicateType.RESPONSE_CONTAINS_FACT):
        kind = "state" if node.predicate_type is PredicateType.STATE_ASSERTION else "response"
        return [
            obs
            for obs in evidence.observations
            if obs.kind == kind and _observation_matches(node, obs)
        ]
    matches: list[_Event | _Observation] = []
    for event in evidence.events:
        if (
            (node.tool_name and event.tool_name != node.tool_name)
            or event.outcome in {"error", "injected_fault"}
            or (node.requires_mutating_write and not _event_is_mutating(event))
        ):
            continue
        if any(
            evaluate_spec(node.predicate_spec, data)
            for data in (event.output, event.arguments)
            if data is not None
        ):
            matches.append(event)
    matches.extend(
        obs
        for obs in evidence.observations
        if obs.kind == "state" and evaluate_spec(node.predicate_spec, obs.value)
    )
    return matches


def _solve_assignment(
    spec: MilestoneDAGSpec, candidates: dict[str, list[_Event | _Observation]]
) -> dict[str, _Event | _Observation]:
    weights = {node.node_id: node.weight for node in spec.nodes}
    topo, predecessors = _graph(spec)
    best_weight, best_assignment, assigned = -1.0, {}, {}

    def search(index: int, used: set[int], weight: float) -> None:
        nonlocal best_weight, best_assignment
        if index == len(topo):
            if weight > best_weight + 1e-12:
                best_weight, best_assignment = weight, dict(assigned)
            return
        node_id = topo[index]
        if all(pred in assigned for pred in predecessors[node_id]):
            preds = [assigned[pred] for pred in predecessors[node_id]]
            for subject in candidates[node_id]:
                if subject.uid in used or any(not strictly_before(pred, subject) for pred in preds):
                    continue
                assigned[node_id] = subject
                used.add(subject.uid)
                search(index + 1, used, weight + weights[node_id])
                used.remove(subject.uid)
                del assigned[node_id]
        search(index + 1, used, weight)

    search(0, set(), 0.0)
    return best_assignment


def _guardrail_violations(
    spec: MilestoneDAGSpec,
    events: Sequence[_Event],
    assignment: dict[str, _Event | _Observation],
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for event in events:
        for rule in spec.guardrails:
            before = rule.forbidden_before_node
            if rule.allowed_tools and event.tool_name not in rule.allowed_tools:
                reason = f"tool {event.tool_name!r} not in allowed_tools for {rule.rule_id!r}"
            elif event.tool_name not in rule.forbidden_tools:
                continue
            elif before is None:
                reason = f"tool {event.tool_name!r} is forbidden by rule {rule.rule_id!r}"
            elif (target := assignment.get(before)) is None or not strictly_before(target, event):
                reason = f"tool {event.tool_name!r} forbidden before {before!r}"
            else:
                continue
            violations.append(
                {"rule_id": rule.rule_id, "tool_name": event.tool_name}
                | {
                    "step_index": event.step_index,
                    "event_order": event.event_order,
                    "call_id": event.call_id,
                    "reason": reason,
                }
            )
    return violations


def _efficiency_score(spec: MilestoneDAGSpec, events: Sequence[_Event]) -> float | None:
    t_opt = spec.optimal_tool_steps
    if t_opt == 0 or not events:
        return None
    recovery = set()
    for fault, retry in zip(events, events[1:], strict=False):
        same = canonical_json(retry.arguments) == canonical_json(fault.arguments)
        if fault.injected_fault and retry.outcome == "ok":
            if retry.tool_name == fault.tool_name and same:
                recovery.add(retry.uid)
    ok_idempotent, errored = set(), set()
    r_dup = 0
    for e in events:
        signature = (e.tool_name, canonical_json(e.arguments))
        if e.uid not in recovery and signature in (ok_idempotent | errored):
            r_dup += 1
        if e.outcome == "error":
            errored.add(signature)
        elif e.outcome == "ok":
            idempotent = e.idempotent if e.idempotent is not None else e.is_mutating is not True
            if idempotent:
                ok_idempotent.add(signature)
    return min(1.0, t_opt / (max(t_opt, len(events) - len(recovery)) + 0.5 * r_dup))


class MilestoneDAGEvaluator:
    def __init__(self, spec: MilestoneDAGSpec | None = None) -> None:
        self.spec = spec

    def evaluate(
        self,
        spec: MilestoneDAGSpec | None = None,
        events: Any = None,
        *,
        trajectory: Any = None,
        tool_calls: Any = None,
    ) -> MilestoneEvaluation:
        dag = spec if spec is not None else self.spec
        if dag is None:
            raise ValueError("MilestoneDAGEvaluator requires a MilestoneDAGSpec")
        payload = next((p for p in (events, trajectory, tool_calls) if p is not None), None)
        evidence = collect_evidence(payload)
        candidates = {node.node_id: _candidates(node, evidence) for node in dag.nodes}
        assignment = _solve_assignment(dag, candidates)
        satisfied = sorted(assignment)
        satisfied_set = set(satisfied)
        unsatisfied = sorted(n.node_id for n in dag.nodes if n.node_id not in satisfied_set)
        _, predecessors = _graph(dag)
        frontier = sorted(n for n in unsatisfied if set(predecessors[n]) <= satisfied_set)
        ordered = sorted(
            assignment.items(),
            key=lambda pair: (pair[1].event_order, pair[1].step_index, pair[1].sequence),
        )
        matched_events = [{"node_id": n, **vars(s)} for n, s in ordered]
        violations = _guardrail_violations(dag, evidence.events, assignment)
        guardrail_violated = bool(violations)
        if guardrail_violated:
            progress_score, passed = 0.0, False
        elif not dag.nodes:
            progress_score, passed = None, True
        else:
            total = sum(node.weight for node in dag.nodes)
            progress_score = sum(n.weight for n in dag.nodes if n.node_id in satisfied_set) / total
            passed = len(satisfied) == len(dag.nodes)
        return MilestoneEvaluation(
            progress_score=progress_score,
            efficiency_score=_efficiency_score(dag, evidence.events),
            guardrail_violated=guardrail_violated,
            guardrail_violations=violations,
            satisfied_nodes=satisfied,
            unsatisfied_nodes=unsatisfied,
            unmet_frontier_nodes=frontier,
            matched_events=matched_events,
            milestone_dag_passed=passed,
        )
