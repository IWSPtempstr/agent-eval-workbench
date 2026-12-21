"""Milestone subgoal DAG evaluation with guardrails, progress, and efficiency."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import Field, model_validator

from agent_eval_workbench.evaluation.trajectory_match import (
    ArgMatchMode,
    arguments_match,
    get_field,
    normalize_arguments,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json


class MilestoneNode(StrictImmutableModel):
    node_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    required_args: dict[str, Any] = Field(default_factory=dict)
    arg_match_mode: ArgMatchMode = "exact"
    require_ok_output: bool = True
    weight: float = Field(default=1.0, gt=0)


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


@dataclass
class _Event:
    step_index: int
    sequence: int
    call_id: str | None
    tool_name: str
    arguments: Any
    injected_fault: bool
    outcome: str
    is_mutating: bool | None
    idempotent: bool | None
    event_order: int = -1


def _graph(spec: MilestoneDAGSpec) -> tuple[list[str], dict[str, list[str]]]:
    ids = [node.node_id for node in spec.nodes]
    predecessors: dict[str, list[str]] = {node_id: [] for node_id in ids}
    successors: dict[str, list[str]] = {node_id: [] for node_id in ids}
    indegree = {node_id: 0 for node_id in ids}
    for source, target in spec.edges:
        predecessors[target].append(source)
        successors[source].append(target)
        indegree[target] += 1
    queue = deque(node_id for node_id in ids if indegree[node_id] == 0)
    topo: list[str] = []
    while queue:
        current = queue.popleft()
        topo.append(current)
        for target in successors[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    return topo, predecessors


class MilestoneDAGSpec(StrictImmutableModel):
    nodes: list[MilestoneNode] = Field(default_factory=list)
    edges: list[tuple[str, str]] = Field(default_factory=list)
    guardrails: list[GuardrailRule] = Field(default_factory=list)
    optimal_tool_steps: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_edges(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and value.get("edges") is not None:
            edges = []
            for edge in value["edges"]:
                if isinstance(edge, Mapping):
                    edge = (edge.get("from"), edge.get("to"))
                elif isinstance(edge, str) and "->" in edge:
                    edge = edge.split("->", 1)
                if not (
                    isinstance(edge, (list, tuple))
                    and len(edge) == 2
                    and all(isinstance(item, str) and item for item in edge)
                ):
                    raise ValueError(f"milestone DAG edge must contain two node ids: {edge!r}")
                edges.append((edge[0], edge[1]))
            return {**value, "edges": edges}
        return value

    @model_validator(mode="after")
    def _validate_dag(self) -> MilestoneDAGSpec:
        ids = [node.node_id for node in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("milestone DAG node_id values must be unique")
        known = set(ids)
        for source, target in self.edges:
            if source not in known or target not in known:
                raise ValueError(f"unknown node in milestone DAG edge: {source}->{target}")
            if source == target:
                raise ValueError(f"milestone DAG contains a self-loop: {source}")
        if len(_graph(self)[0]) != len(ids):
            raise ValueError("milestone DAG contains a cycle (must be acyclic)")
        rule_ids = [rule.rule_id for rule in self.guardrails]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("guardrail rule_id values must be unique")
        for rule in self.guardrails:
            if rule.forbidden_before_node is not None and rule.forbidden_before_node not in known:
                raise ValueError(f"unknown forbidden_before_node: {rule.forbidden_before_node}")
        return self


def _classify(status: Any, injected: bool, ok: Any, success: Any, output: Any) -> tuple[str, bool]:
    text = str(status).lower() if status is not None else None
    out = output if isinstance(output, Mapping) else {}
    keys = ("fault_type", "injected_fault_type", "injected_fault_message")
    if injected or text == "injected_fault" or any(out.get(key) for key in keys):
        return "injected_fault", True
    if text in {"ok", "success", "completed"} or ok is True or success is True:
        return "ok", False
    failed = (
        text in {"tool_error", "error", "failed", "failure"}
        or False in (ok, success, out.get("ok"), out.get("success"))
        or out.get("error") not in (None, "", False)
    )
    return ("error" if failed else "ok"), False


def _mk_event(item, step_index, sequence, record=None, call_id_fixed=None) -> _Event:
    function = get_field(item, "function")
    call_source = function if isinstance(function, Mapping) else item
    name = get_field(call_source, "tool_name", "name")
    arguments = get_field(call_source, "arguments", "args", "input")
    if not isinstance(name, str) or not name:
        raise ValueError("tool event is missing a non-empty tool name")
    call_id = call_id_fixed or get_field(item, "call_id", "id")
    source = record if record is not None else item
    status = get_field(source, "status", "outcome")
    output = get_field(source, "output", "result", "response")
    fault = get_field(source, "injected_fault_type", "fault_type")
    injected = (
        bool(fault)
        or get_field(item, "injected_fault", default=False) is True
        or str(status).lower() == "injected_fault"
    )
    outcome, injected = _classify(
        status, injected, get_field(item, "ok"), get_field(item, "success"), output
    )
    return _Event(
        step_index,
        sequence,
        str(call_id) if call_id is not None else None,
        name,
        normalize_arguments(arguments),
        injected,
        outcome,
        get_field(item, "is_mutating", "mutating"),
        get_field(item, "idempotent"),
    )


def _flatten_step(step: Any, step_index: Any, sequence: int) -> tuple[list[_Event], int]:
    calls = get_field(step, "tool_calls", "calls", default=[]) or []
    outputs = get_field(step, "tool_outputs", "outputs", default=[]) or []
    by_call = {
        str(get_field(record, "call_id", "id")): record
        for record in outputs
        if get_field(record, "call_id", "id") is not None
    }
    events: list[_Event] = []
    for pos, call in enumerate(calls):
        cid = get_field(call, "call_id", "id")
        record = by_call.get(str(cid)) if cid is not None else None
        if record is None and len(outputs) == len(calls):
            record = outputs[pos]
        fixed = None if cid is None else str(cid)
        events.append(_mk_event(call, int(step_index), sequence + pos, record, fixed))
    return events, sequence + len(calls)


def _collect_events(payload: Any) -> list[_Event]:
    if payload is None:
        return []
    raw: list[_Event] = []
    sequence = 0
    steps: Any = None
    if isinstance(payload, Mapping):
        if "events" in payload:
            payload = payload["events"]
        elif "steps" in payload:
            steps = payload["steps"]
    elif not isinstance(payload, (str, bytes, Mapping, Sequence)) and hasattr(payload, "steps"):
        steps = payload.steps
    if steps is not None:
        for pos, step in enumerate(steps):
            events, sequence = _flatten_step(
                step, get_field(step, "step_index", default=pos), sequence
            )
            raw.extend(events)
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for pos, item in enumerate(payload):
            calls = get_field(item, "tool_calls", "calls", default=None)
            is_step = calls is not None and get_field(item, "tool_name", "name", "function") is None
            if is_step:
                events, sequence = _flatten_step(
                    item, get_field(item, "step_index", default=pos), sequence
                )
                raw.extend(events)
            else:
                index = int(get_field(item, "step_index", "step", default=pos))
                raw.append(_mk_event(item, index, sequence))
                sequence += 1
    else:
        raise ValueError("events must be a sequence of tool calls, steps, or a trajectory")
    raw.sort(key=lambda event: (event.step_index, event.sequence))
    for order, event in enumerate(raw):
        event.event_order = order
    return raw


def _solve_assignment(spec: MilestoneDAGSpec, events: Sequence[_Event]) -> dict[str, int]:
    nodes = {node.node_id: node for node in spec.nodes}
    topo, predecessors = _graph(spec)
    candidates = {
        node_id: [
            event.event_order
            for event in events
            if event.tool_name == node.tool_name
            and (not node.require_ok_output or event.outcome == "ok")
            and arguments_match(event.arguments, node.required_args, node.arg_match_mode)
        ]
        for node_id, node in nodes.items()
    }
    suffix = [0.0] * (len(topo) + 1)
    for index in range(len(topo) - 1, -1, -1):
        suffix[index] = suffix[index + 1] + nodes[topo[index]].weight
    best_weight = -1.0
    best_assignment: dict[str, int] = {}
    assigned: dict[str, int | None] = {}

    def search(index: int, used: set[int], weight: float) -> None:
        nonlocal best_weight, best_assignment
        if best_weight >= 0 and weight + suffix[index] <= best_weight + 1e-12:
            return
        if index == len(topo):
            if weight > best_weight + 1e-12:
                best_weight = weight
                best_assignment = {n: o for n, o in assigned.items() if o is not None}
            return
        node_id = topo[index]
        pred_orders = [assigned.get(pred) for pred in predecessors[node_id]]
        if all(order is not None for order in pred_orders):
            min_order = max((int(o) for o in pred_orders if o is not None), default=-1)
            for event_order in candidates[node_id]:
                if event_order in used or event_order <= min_order:
                    continue
                assigned[node_id] = event_order
                used.add(event_order)
                search(index + 1, used, weight + nodes[node_id].weight)
                used.remove(event_order)
        assigned[node_id] = None
        search(index + 1, used, weight)

    search(0, set(), 0.0)
    return best_assignment


def _guardrail_violations(spec, events, node_orders) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for event in events:
        for rule in spec.guardrails:
            reason: str | None = None
            before = rule.forbidden_before_node
            if rule.allowed_tools and event.tool_name not in rule.allowed_tools:
                reason = f"tool {event.tool_name!r} not in allowed_tools for {rule.rule_id!r}"
            elif event.tool_name in rule.forbidden_tools:
                if before is None:
                    reason = f"tool {event.tool_name!r} is forbidden by rule {rule.rule_id!r}"
                elif node_orders.get(before, 10**9) >= event.event_order:
                    reason = f"tool {event.tool_name!r} forbidden before {before!r}"
            if reason is not None:
                violations.append(
                    dict(
                        rule_id=rule.rule_id,
                        tool_name=event.tool_name,
                        step_index=event.step_index,
                        event_order=event.event_order,
                        call_id=event.call_id,
                        reason=reason,
                    )
                )
    return violations


def _efficiency_score(spec: MilestoneDAGSpec, events: Sequence[_Event]) -> float | None:
    t_opt = spec.optimal_tool_steps
    if t_opt == 0 or not events:
        return None
    recovery = set()
    for fault, retry in zip(events, events[1:], strict=False):
        same = canonical_json(retry.arguments) == canonical_json(fault.arguments)
        if (
            fault.injected_fault
            and retry.outcome == "ok"
            and retry.tool_name == fault.tool_name
            and same
        ):
            recovery.add(retry.event_order)
    ok_idempotent: set[tuple[str, str]] = set()
    errored: set[tuple[str, str]] = set()
    r_dup = 0
    for event in events:
        signature = (event.tool_name, canonical_json(event.arguments))
        if event.event_order not in recovery and (
            signature in ok_idempotent or signature in errored
        ):
            r_dup += 1
        if event.outcome == "error":
            errored.add(signature)
        elif event.outcome == "ok":
            idempotent = (
                event.idempotent if event.idempotent is not None else event.is_mutating is not True
            )
            if idempotent:
                ok_idempotent.add(signature)
    t_eff = max(t_opt, len(events) - len(recovery))
    return min(1.0, t_opt / (t_eff + 0.5 * r_dup))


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
        payload = events if events is not None else (trajectory or tool_calls)
        ordered_events = _collect_events(payload)
        assignment = _solve_assignment(dag, ordered_events)
        satisfied = sorted(assignment)
        satisfied_set = set(satisfied)
        unsatisfied = sorted(n.node_id for n in dag.nodes if n.node_id not in satisfied_set)
        _, predecessors = _graph(dag)
        frontier = sorted(n for n in unsatisfied if set(predecessors[n]) <= satisfied_set)
        node_by_id = {node.node_id: node for node in dag.nodes}
        matched_events = [
            {"node_id": node_id, **vars(ordered_events[order])}
            for node_id, order in sorted(assignment.items(), key=lambda pair: pair[1])
        ]
        violations = _guardrail_violations(dag, ordered_events, assignment)
        guardrail_violated = bool(violations)
        if guardrail_violated:
            progress_score: float | None = 0.0
            passed: bool | None = False
        elif not dag.nodes:
            progress_score, passed = None, True
        else:
            total = sum(node.weight for node in dag.nodes)
            satisfied_weight = sum(node_by_id[node_id].weight for node_id in satisfied)
            progress_score = satisfied_weight / total
            passed = len(satisfied) == len(dag.nodes)
        return MilestoneEvaluation(
            progress_score=progress_score,
            efficiency_score=_efficiency_score(dag, ordered_events),
            guardrail_violated=guardrail_violated,
            guardrail_violations=violations,
            satisfied_nodes=satisfied,
            unsatisfied_nodes=unsatisfied,
            unmet_frontier_nodes=frontier,
            matched_events=matched_events,
            milestone_dag_passed=passed,
        )
