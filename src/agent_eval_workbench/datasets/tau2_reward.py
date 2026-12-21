"""Tau2 benchmark reward policy with lazy dependency resolution and tri-state aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import Field

from agent_eval_workbench.datasets.tau2_airline import (
    MUTATING_TOOLS as AIRLINE_MUTATING_TOOLS,
)
from agent_eval_workbench.datasets.tau2_airline import (
    Tau2AirlineEnv,
)
from agent_eval_workbench.datasets.tau2_retail import MUTATING_TOOLS, Tau2RetailEnv
from agent_eval_workbench.datasets.tau2_telecom import (
    MUTATING_TOOLS as TELECOM_MUTATING_TOOLS,
)
from agent_eval_workbench.datasets.tau2_telecom import (
    Tau2TelecomEnv,
)
from agent_eval_workbench.sandbox.state_machine import (
    StateDiff,
    StatefulSandbox,
    compute_state_diff,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.schemas.results import EvaluationResult

if TYPE_CHECKING:
    from agent_eval_workbench.datasets.tau2 import Tau2Task


class RewardBasis(StrEnum):
    DB = "DB"
    ENV_ASSERTION = "ENV_ASSERTION"
    COMMUNICATE = "COMMUNICATE"
    NL_ASSERTION = "NL_ASSERTION"
    ACTION = "ACTION"


class BenchmarkRewardEvaluation(StrictImmutableModel):
    benchmark_passed: bool | None
    reward_basis: tuple[RewardBasis, ...]
    component_results: dict[str, Any] = Field(default_factory=dict)
    expected_state_hash: str | None = None
    actual_state_hash: str | None = None
    state_diff: StateDiff | None = None


def _evaluate_env_assertions(
    assertions: Sequence[Mapping[str, Any]], actual_state: Mapping[str, Any]
) -> dict[str, Any]:
    if not assertions:
        return {
            "passed": None,
            "reason": "no env_assertions configured",
            "results": [],
        }
    results: list[dict[str, Any]] = []
    all_passed = True
    for assertion in assertions:
        table = assertion.get("table")
        row_id = assertion.get("row_id")
        field = assertion.get("field")
        rows = actual_state.get(table) if isinstance(actual_state, Mapping) else None
        row = rows.get(row_id) if isinstance(rows, Mapping) else None
        present = isinstance(row, Mapping)
        if field is None:
            actual = row if present else None
            passed = present and ("equals" not in assertion or actual == assertion.get("equals"))
        else:
            actual = row.get(field) if present else None
            passed = present and field in row and actual == assertion.get("equals")
        results.append(
            {
                "table": table,
                "row_id": row_id,
                "field": field,
                "expected": assertion.get("equals"),
                "actual": actual,
                "passed": passed,
            }
        )
        all_passed = all_passed and passed
    return {"passed": all_passed, "results": results}


def _evaluate_text_criteria(
    required: Sequence[str], forbidden: Sequence[str], agent_output: str | None
) -> dict[str, Any]:
    if not required and not forbidden:
        return {
            "passed": None,
            "reason": "no text criteria configured",
            "missing_required": [],
            "forbidden_present": [],
        }
    if agent_output is None:
        return {
            "passed": None,
            "reason": "agent_output is required to evaluate text criteria",
            "missing_required": list(required),
            "forbidden_present": [],
        }
    lowered = agent_output.casefold()
    missing = [item for item in required if item.casefold() not in lowered]
    forbidden_hits = [item for item in forbidden if item.casefold() in lowered]
    return {
        "passed": not missing and not forbidden_hits,
        "missing_required": missing,
        "forbidden_present": forbidden_hits,
    }


_ENV_BY_DOMAIN = {
    "retail": Tau2RetailEnv,
    "airline": Tau2AirlineEnv,
    "telecom": Tau2TelecomEnv,
}
_MUTATING_TOOLS_BY_DOMAIN = {
    "retail": MUTATING_TOOLS,
    "airline": AIRLINE_MUTATING_TOOLS,
    "telecom": TELECOM_MUTATING_TOOLS,
}


def _env_class_for_domain(domain: str) -> type[Any]:
    return _ENV_BY_DOMAIN.get(domain, Tau2RetailEnv)


def _mutating_tools_for_domain(domain: str) -> frozenset[str]:
    return _MUTATING_TOOLS_BY_DOMAIN.get(domain, MUTATING_TOOLS)


def _call_signature(
    call: Any, mutating_tools: frozenset[str] | None = None
) -> tuple[str, str] | None:
    active_mutating = MUTATING_TOOLS if mutating_tools is None else mutating_tools
    if isinstance(call, Mapping):
        name = call.get("tool_name", call.get("name"))
        arguments = call.get("arguments", {})
    else:
        name = getattr(call, "tool_name", getattr(call, "name", None))
        arguments = getattr(call, "arguments", {})
    if not isinstance(name, str) or name not in active_mutating:
        return None
    if arguments is None:
        arguments = {}
    return (name, canonical_json(dict(arguments) if isinstance(arguments, Mapping) else arguments))


def _evaluate_action_basis(task: Tau2Task, tool_calls: Sequence[Any] | None) -> dict[str, Any]:
    mutating_tools = _mutating_tools_for_domain(task.domain)
    reference = {
        (action.tool_name, canonical_json(dict(action.arguments)))
        for action in task.reference_actions
        if action.tool_name in mutating_tools
    }
    if tool_calls is None:
        return {
            "passed": None,
            "reason": "tool_calls are required to evaluate ACTION basis",
            "missing_actions": sorted(reference),
        }
    actual = {
        signature
        for call in tool_calls
        if (signature := _call_signature(call, mutating_tools)) is not None
    }
    missing = sorted(reference - actual)
    unexpected = sorted(actual - reference)
    return {
        "passed": not missing and not unexpected,
        "missing_actions": missing,
        "unexpected_actions": unexpected,
    }


def _aggregate_component_outcomes(components: Mapping[str, Mapping[str, Any]]) -> bool | None:
    """Strict tri-state AND: any False fails, otherwise any None stays ungradable."""
    outcomes = [component.get("passed") for component in components.values()]
    if any(outcome is False for outcome in outcomes):
        return False
    if outcomes and all(outcome is True for outcome in outcomes):
        return True
    return None


def _ungradable_reason(components: Mapping[str, Mapping[str, Any]]) -> str:
    details: list[str] = []
    for name, component in components.items():
        if not isinstance(component.get("passed"), bool):
            reason = component.get("reason") or "component did not produce a gradable result"
            details.append(f"{name}: {reason}")
    if not details:
        details.append("no gradable reward component")
    return "benchmark reward is ungradable: " + "; ".join(details)


def _resolve_actual_state(
    env: Any | None, actual_state: Mapping[str, Any] | None
) -> Mapping[str, Any] | None:
    if env is not None:
        return env.get_state()
    return actual_state


class BenchmarkRewardPolicy:
    evaluator_version = "tau2-bench-reward-policy/1.1.0"

    def evaluate(
        self,
        task: Tau2Task,
        *,
        env: Any | None = None,
        actual_state: Mapping[str, Any] | None = None,
        initial_state: Mapping[str, Any] | None = None,
        agent_output: str | None = None,
        tool_calls: Sequence[Any] | None = None,
    ) -> BenchmarkRewardEvaluation:
        base_initial = task.initial_state if initial_state is None else initial_state
        components: dict[str, Any] = {}
        expected_hash: str | None = None
        actual_hash: str | None = None
        state_diff: StateDiff | None = None

        for basis in task.reward_basis:
            if basis is RewardBasis.DB:
                component, expected_hash, actual_hash, state_diff = self._evaluate_db(
                    task,
                    env=env,
                    actual_state=actual_state,
                    base_initial=base_initial,
                )
                components[basis.value] = component
            elif basis is RewardBasis.ENV_ASSERTION:
                actual = _resolve_actual_state(env, actual_state)
                if actual is None:
                    components[basis.value] = {
                        "passed": None,
                        "reason": "env or actual_state is required to evaluate ENV_ASSERTION",
                        "results": [],
                    }
                else:
                    components[basis.value] = _evaluate_env_assertions(task.env_assertions, actual)
            elif basis is RewardBasis.COMMUNICATE:
                components[basis.value] = _evaluate_text_criteria(
                    task.communicate_criteria, task.forbidden_claims, agent_output
                )
            elif basis is RewardBasis.NL_ASSERTION:
                components[basis.value] = _evaluate_text_criteria(
                    task.nl_assertions, (), agent_output
                )
            elif basis is RewardBasis.ACTION:
                components[basis.value] = _evaluate_action_basis(task, tool_calls)

        return BenchmarkRewardEvaluation(
            benchmark_passed=_aggregate_component_outcomes(components),
            reward_basis=task.reward_basis,
            component_results=components,
            expected_state_hash=expected_hash,
            actual_state_hash=actual_hash,
            state_diff=state_diff,
        )

    @staticmethod
    def _evaluate_db(
        task: Tau2Task,
        *,
        env: Any | None,
        actual_state: Mapping[str, Any] | None,
        base_initial: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str, str, StateDiff]:
        if env is not None:
            actual = env.get_state()
            actual_hash = env.get_data_hash()
        elif actual_state is not None:
            actual = actual_state
            actual_hash = StatefulSandbox(actual).get_data_hash()
        else:
            raise ValueError("DB reward evaluation requires either env or actual_state")

        expected_env = _env_class_for_domain(task.domain)(base_initial)
        for action in task.reference_actions:
            expected_env.apply_reference_action(action.tool_name, action.arguments)
        expected = expected_env.get_state()
        expected_hash = expected_env.get_data_hash()
        state_diff = compute_state_diff(expected, actual)
        passed = expected_hash == actual_hash and state_diff.is_empty
        component = {
            "passed": passed,
            "expected_state_hash": expected_hash,
            "actual_state_hash": actual_hash,
            "reference_action_count": len(task.reference_actions),
            "state_diff_entries": len(state_diff),
        }
        return component, expected_hash, actual_hash, state_diff

    def to_evaluation_result(
        self,
        evaluation: BenchmarkRewardEvaluation,
        *,
        source_trace_id: str,
        evaluator_version: str | None = None,
        judge_usage: Any = None,
    ) -> EvaluationResult:
        version = evaluator_version or self.evaluator_version
        if evaluation.benchmark_passed is None:
            return EvaluationResult(
                source_trace_id=source_trace_id,
                evaluator_version=version,
                judge_model_id=None,
                benchmark_passed=None,
                workbench_passed=None,
                verdict="ungradable",
                ungradable_reason=_ungradable_reason(evaluation.component_results),
                score_label_source=None,
                benchmark_reward=None,
                terminal_state_diff=evaluation.state_diff,
                judge_usage=judge_usage,
            )
        passed = evaluation.benchmark_passed
        return EvaluationResult(
            source_trace_id=source_trace_id,
            evaluator_version=version,
            judge_model_id=None,
            benchmark_passed=passed,
            workbench_passed=passed,
            verdict="pass" if passed else "fail",
            score_label_source="benchmark_passed",
            benchmark_reward=1.0 if passed else 0.0,
            terminal_state_diff=evaluation.state_diff,
            judge_usage=judge_usage,
        )


__all__ = ["BenchmarkRewardEvaluation", "BenchmarkRewardPolicy", "RewardBasis"]
