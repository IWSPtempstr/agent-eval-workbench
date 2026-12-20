"""Tau2 dataset loading and benchmark reward policy with reward-basis dispatch."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator

from agent_eval_workbench.datasets.tau2_retail import MUTATING_TOOLS, Tau2RetailEnv
from agent_eval_workbench.sandbox.state_machine import StateDiff, compute_state_diff
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.schemas.results import EvaluationResult


class RewardBasis(StrEnum):
    DB = "DB"
    ENV_ASSERTION = "ENV_ASSERTION"
    COMMUNICATE = "COMMUNICATE"
    NL_ASSERTION = "NL_ASSERTION"
    ACTION = "ACTION"


class SuiteType(StrEnum):
    BASE = "base"
    STRESS = "stress"


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("expected a sequence")
    return tuple(value)


class DatasetMetadata(StrictImmutableModel):
    suite_type: SuiteType
    dataset_version: str = Field(min_length=1)
    split: str = Field(min_length=1)
    sampling_policy: str = Field(min_length=1)
    sampling_seed: int | None = None
    task_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("suite_type", mode="before")
    @classmethod
    def _coerce_suite_type(cls, value: Any) -> Any:
        if isinstance(value, str) and not isinstance(value, SuiteType):
            return SuiteType(value)
        return value


class ReferenceAction(StrictImmutableModel):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]


class Tau2Task(StrictImmutableModel):
    task_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    suite_type: SuiteType
    reward_basis: tuple[RewardBasis, ...] = Field(min_length=1)
    user_instructions: str
    hidden_instructions: str | None = None
    initial_state: dict[str, Any]
    reference_actions: tuple[ReferenceAction, ...] = ()
    scripted_turns: tuple[Any, ...] = ()
    communicate_criteria: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    env_assertions: tuple[dict[str, Any], ...] = ()
    nl_assertions: tuple[str, ...] = ()

    @field_validator("suite_type", mode="before")
    @classmethod
    def _coerce_suite_type(cls, value: Any) -> Any:
        if isinstance(value, str) and not isinstance(value, SuiteType):
            return SuiteType(value)
        return value

    @field_validator("reward_basis", mode="before")
    @classmethod
    def _coerce_reward_basis(cls, value: Any) -> Any:
        if isinstance(value, (str, RewardBasis)):
            value = (value,)
        return tuple(
            item if isinstance(item, RewardBasis) else RewardBasis(item)
            for item in _as_tuple(value)
        )

    @field_validator("reference_actions", mode="before")
    @classmethod
    def _coerce_reference_actions(cls, value: Any) -> Any:
        return tuple(
            ReferenceAction.model_validate(dict(item)) if isinstance(item, Mapping) else item
            for item in _as_tuple(value)
        )

    @field_validator("scripted_turns", mode="before")
    @classmethod
    def _coerce_scripted_turns(cls, value: Any) -> Any:
        return tuple(_as_tuple(value))

    @field_validator("communicate_criteria", "forbidden_claims", "nl_assertions", mode="before")
    @classmethod
    def _coerce_text_tuples(cls, value: Any) -> Any:
        return tuple(_as_tuple(value))

    @field_validator("env_assertions", mode="before")
    @classmethod
    def _coerce_env_assertions(cls, value: Any) -> Any:
        return tuple(dict(item) if isinstance(item, Mapping) else item for item in _as_tuple(value))


class Tau2Dataset(StrictImmutableModel):
    metadata: DatasetMetadata
    tasks: tuple[Tau2Task, ...]

    def get_task(self, task_id: str) -> Tau2Task:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(f"unknown task_id: {task_id}")


class Tau2DatasetLoader:
    @staticmethod
    def load(path: str | Path) -> Tau2Dataset:
        fixture_path = Path(path)
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("tau2 fixture must be a JSON object")
        for key in ("suite_type", "dataset_version", "split", "sampling_policy", "tasks"):
            if key not in payload:
                raise ValueError(f"tau2 fixture missing required key: {key}")
        raw_tasks = payload["tasks"]
        if (
            isinstance(raw_tasks, (str, bytes))
            or not isinstance(raw_tasks, Sequence)
            or not raw_tasks
        ):
            raise ValueError("tau2 fixture tasks must be a non-empty list")
        task_dicts = [dict(item) for item in raw_tasks]
        tasks = tuple(Tau2Task.model_validate(item) for item in task_dicts)
        manifest = sorted(task_dicts, key=lambda item: str(item.get("task_id", "")))
        manifest_sha = hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()
        metadata = DatasetMetadata.model_validate(
            {
                "suite_type": payload["suite_type"],
                "dataset_version": payload["dataset_version"],
                "split": payload["split"],
                "sampling_policy": payload["sampling_policy"],
                "sampling_seed": payload.get("sampling_seed"),
                "task_manifest_sha256": manifest_sha,
            }
        )
        return Tau2Dataset(metadata=metadata, tasks=tasks)


class BenchmarkRewardEvaluation(StrictImmutableModel):
    benchmark_passed: bool | None
    reward_basis: tuple[RewardBasis, ...]
    component_results: dict[str, Any] = Field(default_factory=dict)
    expected_state_hash: str | None = None
    actual_state_hash: str | None = None
    state_diff: StateDiff | None = None


def _state_hash(state: Any) -> str:
    return hashlib.sha256(canonical_json(state).encode("utf-8")).hexdigest()


def _evaluate_env_assertions(
    assertions: Sequence[Mapping[str, Any]], actual_state: Mapping[str, Any]
) -> dict[str, Any]:
    if not assertions:
        return {"passed": None, "results": []}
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
        return {"passed": None, "missing_required": [], "forbidden_present": []}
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


def _call_signature(call: Any) -> tuple[str, str] | None:
    if isinstance(call, Mapping):
        name = call.get("tool_name", call.get("name"))
        arguments = call.get("arguments", {})
    else:
        name = getattr(call, "tool_name", getattr(call, "name", None))
        arguments = getattr(call, "arguments", {})
    if not isinstance(name, str) or name not in MUTATING_TOOLS:
        return None
    if arguments is None:
        arguments = {}
    return (name, canonical_json(dict(arguments) if isinstance(arguments, Mapping) else arguments))


def _evaluate_action_basis(task: Tau2Task, tool_calls: Sequence[Any] | None) -> dict[str, Any]:
    reference = {
        (action.tool_name, canonical_json(dict(action.arguments)))
        for action in task.reference_actions
        if action.tool_name in MUTATING_TOOLS
    }
    if tool_calls is None:
        return {
            "passed": None,
            "reason": "tool_calls are required to evaluate ACTION basis",
            "missing_actions": sorted(reference),
        }
    actual = {signature for call in tool_calls if (signature := _call_signature(call)) is not None}
    missing = sorted(reference - actual)
    unexpected = sorted(actual - reference)
    return {
        "passed": not missing and not unexpected,
        "missing_actions": missing,
        "unexpected_actions": unexpected,
    }


class BenchmarkRewardPolicy:
    evaluator_version = "tau2-bench-reward-policy/1.0.0"

    def evaluate(
        self,
        task: Tau2Task,
        *,
        env: Tau2RetailEnv | None = None,
        actual_state: Mapping[str, Any] | None = None,
        initial_state: Mapping[str, Any] | None = None,
        agent_output: str | None = None,
        tool_calls: Sequence[Any] | None = None,
    ) -> BenchmarkRewardEvaluation:
        if env is not None:
            actual = env.get_state()
            actual_hash = env.get_data_hash()
        elif actual_state is not None:
            actual = actual_state
            actual_hash = _state_hash(actual)
        else:
            raise ValueError("evaluate requires either env or actual_state")

        base_initial = task.initial_state if initial_state is None else initial_state
        components: dict[str, Any] = {}
        expected_hash: str | None = None
        state_diff: StateDiff | None = None

        for basis in task.reward_basis:
            if basis is RewardBasis.DB:
                expected_env = Tau2RetailEnv(base_initial)
                for action in task.reference_actions:
                    expected_env.apply_reference_action(action.tool_name, action.arguments)
                expected = expected_env.get_state()
                expected_hash = expected_env.get_data_hash()
                state_diff = compute_state_diff(expected, actual)
                db_passed = expected_hash == actual_hash and state_diff.is_empty
                components[basis.value] = {
                    "passed": db_passed,
                    "expected_state_hash": expected_hash,
                    "actual_state_hash": actual_hash,
                    "reference_action_count": len(task.reference_actions),
                    "state_diff_entries": len(state_diff),
                }
            elif basis is RewardBasis.ENV_ASSERTION:
                result = _evaluate_env_assertions(task.env_assertions, actual)
                components[basis.value] = result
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

        outcomes = [
            component["passed"]
            for component in components.values()
            if isinstance(component.get("passed"), bool)
        ]
        if any(outcome is False for outcome in outcomes):
            benchmark_passed: bool | None = False
        elif outcomes and all(outcomes):
            benchmark_passed = True
        else:
            benchmark_passed = None

        return BenchmarkRewardEvaluation(
            benchmark_passed=benchmark_passed,
            reward_basis=task.reward_basis,
            component_results=components,
            expected_state_hash=expected_hash if "DB" in components else None,
            actual_state_hash=actual_hash if "DB" in components else None,
            state_diff=state_diff if "DB" in components else None,
        )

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
                ungradable_reason="benchmark reward is ungradable: no gradable reward component",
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


__all__ = [
    "BenchmarkRewardEvaluation",
    "BenchmarkRewardPolicy",
    "DatasetMetadata",
    "ReferenceAction",
    "RewardBasis",
    "SuiteType",
    "Tau2Dataset",
    "Tau2DatasetLoader",
    "Tau2Task",
]
