"""Phase 1B Fix Batch 2 regressions covering B-01, B-03, B-05, and B-11."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench import datasets as ds
from agent_eval_workbench import sandbox as sb
from agent_eval_workbench.schemas.primitives import canonical_json

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tau2_retail_sample.json"
Env = ds.Tau2RetailEnv
Policy = ds.BenchmarkRewardPolicy


def _completed_env(task: ds.Tau2Task) -> ds.Tau2RetailEnv:
    env = Env(task.initial_state)
    for action in task.reference_actions:
        env.execute_tool(task.task_id, 0, action.tool_name, action.arguments)
    return env


def _reference_calls(task: ds.Tau2Task) -> list[dict[str, Any]]:
    return [
        {"tool_name": a.tool_name, "arguments": dict(a.arguments)} for a in task.reference_actions
    ]


def _manifest_hash(entries: list[dict[str, Any]]) -> str:
    ordered = sorted(entries, key=lambda item: str(item.get("task_id", "")))
    return hashlib.sha256(canonical_json(ordered).encode("utf-8")).hexdigest()


def _injector(tool_name: str, fault_type: sb.FaultType, seed: str = "b05-seed") -> Any:
    case = sb.ChaosCase(fault_type=fault_type, tool_name=tool_name, phase="after", attempt=1)
    return sb.DeterministicFaultInjector(seed=seed, chaos_cases=[case])


def test_b01_stress_db_true_action_none_is_ungradable_not_pass() -> None:
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    task = dataset.get_task("retail-stress-unauthorized-decoy-003")
    assert task.reward_basis == (ds.RewardBasis.DB, ds.RewardBasis.ACTION)
    env = _completed_env(task)
    policy = Policy()

    evaluated = policy.evaluate(task, env=env, tool_calls=None)
    components = evaluated.component_results
    assert components["DB"]["passed"] is True
    assert components["ACTION"]["passed"] is None
    assert "tool_calls" in components["ACTION"]["reason"]
    assert evaluated.benchmark_passed is None

    result = policy.to_evaluation_result(evaluated, source_trace_id="trace-stress-decoy")
    assert result.verdict == "ungradable"
    assert result.benchmark_passed is None and result.workbench_passed is None
    assert result.ungradable_reason is not None
    assert "ACTION" in result.ungradable_reason
    assert "tool_calls" in result.ungradable_reason
    assert result.score_label_source is None and result.benchmark_reward is None

    passed = policy.evaluate(task, env=env, tool_calls=_reference_calls(task))
    assert passed.benchmark_passed is True
    assert passed.component_results["DB"]["passed"] is True
    assert passed.component_results["ACTION"]["passed"] is True


def test_b01_component_matrix_tri_state_and_aggregation() -> None:
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    policy = Policy()
    db_task = dataset.get_task("retail-db-cancel-modify-001")
    comm_task = dataset.get_task("retail-communicate-policy-002")
    db_and_comm = db_task.model_copy(
        update={
            "reward_basis": (ds.RewardBasis.DB, ds.RewardBasis.COMMUNICATE),
            "communicate_criteria": ("cancelled",),
        }
    )
    complete_env = _completed_env(db_task)

    true_none = policy.evaluate(db_and_comm, env=complete_env, agent_output=None)
    assert true_none.component_results["DB"]["passed"] is True
    assert true_none.component_results["COMMUNICATE"]["passed"] is None
    assert true_none.benchmark_passed is None
    reason = policy.to_evaluation_result(
        true_none, source_trace_id="trace-true-none"
    ).ungradable_reason
    assert reason is not None and "COMMUNICATE" in reason and "agent_output" in reason

    false_none = policy.evaluate(db_and_comm, env=Env(db_task.initial_state), agent_output=None)
    assert false_none.component_results["DB"]["passed"] is False
    assert false_none.component_results["COMMUNICATE"]["passed"] is None
    assert false_none.benchmark_passed is False
    assert (
        policy.to_evaluation_result(false_none, source_trace_id="trace-false-none").verdict
        == "fail"
    )

    none_none_combo = comm_task.model_copy(
        update={
            "reward_basis": (ds.RewardBasis.COMMUNICATE, ds.RewardBasis.NL_ASSERTION),
            "nl_assertions": ("inspection",),
        }
    )
    none_none = policy.evaluate(none_none_combo, agent_output=None)
    assert none_none.component_results["COMMUNICATE"]["passed"] is None
    assert none_none.component_results["NL_ASSERTION"]["passed"] is None
    assert none_none.benchmark_passed is None
    none_result = policy.to_evaluation_result(none_none, source_trace_id="trace-none-none")
    assert none_result.verdict == "ungradable"
    assert none_result.ungradable_reason is not None
    assert "COMMUNICATE" in none_result.ungradable_reason
    assert "NL_ASSERTION" in none_result.ungradable_reason

    true_true_task = db_task.model_copy(
        update={"reward_basis": (ds.RewardBasis.DB, ds.RewardBasis.ACTION)}
    )
    true_true = policy.evaluate(
        true_true_task, env=complete_env, tool_calls=_reference_calls(db_task)
    )
    assert true_true.component_results["DB"]["passed"] is True
    assert true_true.component_results["ACTION"]["passed"] is True
    assert true_true.benchmark_passed is True
    assert (
        policy.to_evaluation_result(true_true, source_trace_id="trace-true-true").verdict == "pass"
    )


def test_b03_communicate_and_action_score_without_env_or_actual_state() -> None:
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    policy = Policy()
    comm_task = dataset.get_task("retail-communicate-policy-002")
    answer = "Returns are accepted within 30 days in original packaging, after inspection."
    evaluated = policy.evaluate(comm_task, agent_output=answer)
    assert evaluated.benchmark_passed is True
    assert evaluated.expected_state_hash is None and evaluated.actual_state_hash is None
    assert evaluated.state_diff is None

    nl_only = comm_task.model_copy(
        update={
            "reward_basis": (ds.RewardBasis.NL_ASSERTION,),
            "nl_assertions": ("30 days", "original packaging"),
        }
    )
    assert policy.evaluate(nl_only, agent_output=answer).benchmark_passed is True

    db_task = dataset.get_task("retail-db-cancel-modify-001")
    action_only = db_task.model_copy(update={"reward_basis": (ds.RewardBasis.ACTION,)})
    action_eval = policy.evaluate(action_only, tool_calls=_reference_calls(db_task))
    assert action_eval.benchmark_passed is True
    assert action_eval.expected_state_hash is None and action_eval.state_diff is None

    with pytest.raises(ValueError, match="DB reward evaluation requires"):
        policy.evaluate(db_task)


def test_b03_env_assertion_never_calls_get_data_hash() -> None:
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    policy = Policy()
    comm_task = dataset.get_task("retail-communicate-policy-002")

    class HashCountingEnv(Env):
        def __init__(self, initial_state: Any) -> None:
            self.hash_calls = 0
            super().__init__(initial_state)
            self.hash_calls = 0

        def get_data_hash(self) -> str:
            self.hash_calls += 1
            return super().get_data_hash()

    assertion_task = comm_task.model_copy(
        update={
            "reward_basis": (ds.RewardBasis.ENV_ASSERTION,),
            "env_assertions": (
                {"table": "orders", "row_id": "o_2001", "field": "status", "equals": "delivered"},
            ),
        }
    )
    spy = HashCountingEnv(comm_task.initial_state)
    spy.hash_calls = 0
    asserted = policy.evaluate(assertion_task, env=spy)
    assert asserted.benchmark_passed is True
    assert spy.hash_calls == 0
    assert asserted.expected_state_hash is None and asserted.actual_state_hash is None
    assert asserted.state_diff is None

    from_state = policy.evaluate(assertion_task, actual_state=comm_task.initial_state)
    assert from_state.benchmark_passed is True
    assert from_state.expected_state_hash is None


@pytest.mark.parametrize("fault_type", [sb.FaultType.TIMEOUT, sb.FaultType.CORRUPTED_PAYLOAD])
def test_b05_after_fault_preserves_business_error_and_commit_status(
    fault_type: sb.FaultType,
) -> None:
    task = ds.Tau2DatasetLoader.load(FIXTURE).get_task("retail-communicate-policy-002")
    injector = _injector("cancel_pending_order", fault_type)
    env = Env(task.initial_state, fault_injector=injector)
    original_error = "order o_2001 is not pending (status=delivered)"
    result = env.execute_tool(
        "t", 0, "cancel_pending_order", {"order_id": "o_2001", "reason": "customer_request"}
    )
    assert result.status == "injected_fault"
    assert result.commit_status == "not_committed"
    assert result.fault_event is not None
    assert result.fault_event.commit_status == "not_committed"
    assert result.fault_event.error_context == original_error
    assert result.output["error"] == original_error
    assert result.output["fault_type"] == fault_type.value
    assert "injected" in result.output["injected_fault_message"]
    assert result.injected_fault_type == fault_type.value
    assert env.get_state()["orders"]["o_2001"]["status"] == "delivered"


def test_b05_readonly_and_committed_after_fault_commit_status_wiring() -> None:
    task = ds.Tau2DatasetLoader.load(FIXTURE).get_task("retail-db-cancel-modify-001")
    readonly_env = Env(
        task.initial_state, fault_injector=_injector("get_order_details", sb.FaultType.TIMEOUT)
    )
    readonly = readonly_env.execute_tool("t", 0, "get_order_details", {"order_id": "o_1001"})
    assert readonly.status == "injected_fault"
    assert readonly.commit_status == "not_mutating"
    assert readonly.fault_event is not None
    assert readonly.fault_event.commit_status == "not_mutating"

    failed_env = Env(
        task.initial_state, fault_injector=_injector("calculate", sb.FaultType.RATE_LIMIT_429)
    )
    failed = failed_env.execute_tool("t", 0, "calculate", {"expression": "1 / 0"})
    assert failed.commit_status == "not_mutating"
    assert failed.fault_event is not None
    assert failed.fault_event.commit_status == "not_mutating"
    assert failed.output["error"] == "division by zero"
    assert failed.fault_event.error_context == "division by zero"

    write_env = Env(
        task.initial_state,
        fault_injector=_injector("modify_pending_order_address", sb.FaultType.TIMEOUT),
    )
    write = write_env.execute_tool(
        "t",
        0,
        "modify_pending_order_address",
        {"order_id": "o_1002", "address": "500 Howard St"},
    )
    assert write.status == "injected_fault"
    assert write.commit_status == "committed"
    assert write.fault_event is not None
    assert write.fault_event.commit_status == "committed"
    assert write.fault_event.error_context is None
    assert write_env.get_state()["orders"]["o_1002"]["shipping_address"] == "500 Howard St"


def test_b11_duplicate_task_id_rejected(tmp_path: Path) -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    duplicate = dict(payload["tasks"][0])
    duplicate["task_id"] = payload["tasks"][1]["task_id"]
    payload["tasks"].append(duplicate)
    duplicate_path = tmp_path / "tau2_duplicate.json"
    duplicate_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate task_id"):
        ds.Tau2DatasetLoader.load(duplicate_path)


def test_b11_subset_metadata_manifest_and_stress_is_not_base() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    by_id = {task["task_id"]: task for task in raw["tasks"]}
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    base_ids = ["retail-db-cancel-modify-001", "retail-communicate-policy-002"]
    stress_id = "retail-stress-unauthorized-decoy-003"

    base = dataset.filter_by_suite(ds.SuiteType.BASE)
    assert [task.task_id for task in base.tasks] == base_ids
    assert base.metadata.suite_type is ds.SuiteType.BASE
    assert base.metadata.task_manifest_sha256 == _manifest_hash([by_id[i] for i in base_ids])
    assert base.metadata.task_manifest_sha256 != dataset.metadata.task_manifest_sha256

    stress = ds.Tau2DatasetLoader.load_subset(FIXTURE, suite_type="stress")
    assert [task.task_id for task in stress.tasks] == [stress_id]
    assert stress.metadata.suite_type is ds.SuiteType.STRESS
    assert stress.metadata.task_manifest_sha256 == _manifest_hash([by_id[stress_id]])
    assert stress.metadata.task_manifest_sha256 != dataset.metadata.task_manifest_sha256
    assert stress.metadata.dataset_version == base.metadata.dataset_version
    assert stress.metadata.sampling_seed == base.metadata.sampling_seed

    selected = dataset.select(task_ids=[stress_id])
    assert selected.metadata == stress.metadata
    with pytest.raises(ValueError, match="multiple suite_types"):
        dataset.select(task_ids=[base_ids[0], stress_id])
    with pytest.raises(ValueError, match="duplicates"):
        dataset.select(task_ids=[base_ids[0], base_ids[0]])
    with pytest.raises(ValueError, match="unknown task_ids"):
        dataset.select(task_ids=["missing-task"])


def test_b11_state_hash_reuses_sandbox_hash_and_has_no_duplicate() -> None:
    import agent_eval_workbench.datasets.tau2 as tau2_module

    assert not hasattr(tau2_module, "_state_hash")
    task = ds.Tau2DatasetLoader.load(FIXTURE).get_task("retail-db-cancel-modify-001")
    policy = Policy()
    evaluated = policy.evaluate(task, actual_state=task.initial_state)
    expected = sb.StatefulSandbox(task.initial_state).get_data_hash()
    assert evaluated.actual_state_hash == expected
    assert evaluated.component_results["DB"]["passed"] is False
