"""T-004 contract tests: ExecutionSpec fingerprint, TrialKey, and EvalBundle identity."""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from _support import _active_trajectory, _full_execution_spec
from agent_eval_workbench.schemas import (
    EvalBundle,
    ExecutionSpec,
    ExperimentSpec,
    TrialKey,
    canonical_json,
    compute_execution_fingerprint,
)


def test_execution_fingerprint_is_deterministic_and_field_sensitive() -> None:
    spec = _full_execution_spec()
    fingerprint = spec.compute_execution_fingerprint()
    assert len(fingerprint) == 64
    assert fingerprint == compute_execution_fingerprint(spec)
    assert spec.execution_fingerprint == fingerprint
    assert ExperimentSpec is ExecutionSpec
    assert (
        ExecutionSpec.model_validate(spec.model_dump(mode="json")).compute_execution_fingerprint()
        == fingerprint
    )

    changed_every = {
        "dataset_commit_sha": "0" * 40,
        "benchmark": "who-and-when",
        "domain": "airline",
        "task_id_set_sha256": "1" * 64,
        "model_name": "other-model",
        "sampling_params_json": {"temperature": 0.2},
        "system_prompt_sha256": "2" * 64,
        "adapter_type": "callable",
        "adapter_version": "2.0.0",
        "agent_code_version": "cafebabe",
        "harness_spec_sha256": "3" * 64,
        "fault_policy_sha256": "4" * 64,
        "simulator_model": "sim-2",
        "simulator_prompt_version": "sim-v2",
        "tool_schema_sha256": "5" * 64,
        "env_version": "env-2",
        "external_kb_version": "kb-2",
        "seed": 8,
    }
    assert set(changed_every) == set(ExecutionSpec.model_fields)
    for field_name, value in changed_every.items():
        mutated = spec.model_copy(update={field_name: value})
        assert mutated.compute_execution_fingerprint() != fingerprint, field_name


def test_sampling_params_mapping_is_canonicalized_and_fingerprint_stable() -> None:
    from_dict = ExecutionSpec(model_name="m", sampling_params_json={"b": 2, "a": 1, "seed": 7})
    from_list = ExecutionSpec(model_name="m", sampling_params_json=[1, 2])
    assert json.loads(from_dict.sampling_params_json) == {"a": 1, "b": 2, "seed": 7}
    assert from_list.sampling_params_json == "[1,2]"
    reordered = _full_execution_spec().model_copy(
        update={"sampling_params_json": canonical_json({"top_p": 1.0, "temperature": 0.0})}
    )
    assert (
        reordered.compute_execution_fingerprint()
        == _full_execution_spec().compute_execution_fingerprint()
    )
    with pytest.raises(TypeError):
        compute_execution_fingerprint({"model_name": "m"})  # type: ignore[arg-type]


def test_p1_sampling_params_json_string_is_parsed_and_canonicalized() -> None:
    from_mapping = ExecutionSpec(
        model_name="m", sampling_params_json={"b": [2, {"z": 1, "a": 0}], "a": 1}
    )
    from_string = ExecutionSpec(
        model_name="m",
        sampling_params_json=' { "b" : [2, {"z": 1, "a": 0}], "a" : 1 } ',
    )
    assert from_string.sampling_params_json == from_mapping.sampling_params_json
    assert from_mapping.sampling_params_json == '{"a":1,"b":[2,{"a":0,"z":1}]}'
    assert (
        from_string.compute_execution_fingerprint() == from_mapping.compute_execution_fingerprint()
    )

    from_tuple = ExecutionSpec(model_name="m", sampling_params_json=(1, 2))
    assert from_tuple.sampling_params_json == "[1,2]"

    with pytest.raises(ValidationError, match="valid JSON"):
        ExecutionSpec(model_name="m", sampling_params_json="{not-json")


def test_trial_key_and_eval_bundle_content_addressing() -> None:
    key = TrialKey(task_id="retail-002", trial_index=2, benchmark="tau2-bench", seed=7)
    assert key.key == "retail-002:2|benchmark=tau2-bench|seed=7"
    assert key.as_key() == "retail-002:2|benchmark=tau2-bench|seed=7"

    bundle = EvalBundle(trajectories=[_active_trajectory()], execution_metadata={"frame": "grid"})
    expected = hashlib.sha256(
        canonical_json(bundle.model_dump(mode="json", exclude={"bundle_id"})).encode("utf-8")
    ).hexdigest()
    assert bundle.bundle_id == expected
    assert bundle.compute_bundle_id() == expected
    assert EvalBundle.model_validate(bundle.model_dump(mode="json")).bundle_id == expected

    tampered = bundle.model_dump(mode="json")
    tampered["bundle_id"] = "0" * 64
    with pytest.raises(ValidationError, match="bundle_id"):
        EvalBundle.model_validate(tampered)


def test_p1_06_trial_key_scopes_by_benchmark_domain_seed_and_fingerprint() -> None:
    legacy = TrialKey(task_id="retail-002", trial_index=2)
    assert legacy.key == "retail-002:2"
    assert legacy.as_key() == "retail-002:2"

    fingerprint = _full_execution_spec().execution_fingerprint
    base = TrialKey(task_id="retail-002", trial_index=2, execution_fingerprint=fingerprint)
    benchmarked = base.model_copy(update={"benchmark": "tau2-bench"})
    domained = benchmarked.model_copy(update={"domain": "retail"})
    seeded = domained.model_copy(update={"seed": 7})
    assert seeded.key == (
        f"retail-002:2|benchmark=tau2-bench|domain=retail|seed=7|"
        f"execution_fingerprint={fingerprint}"
    )
    assert seeded.as_key() == seeded.key
    keys = {
        legacy.key,
        base.key,
        benchmarked.key,
        domained.key,
        seeded.key,
        seeded.model_copy(update={"execution_fingerprint": "0" * 64}).key,
        seeded.model_copy(update={"seed": 8}).key,
        seeded.model_copy(update={"domain": "airline"}).key,
        seeded.model_copy(update={"benchmark": "who-and-when"}).key,
    }
    assert len(keys) == 9

    quoted = TrialKey(
        task_id="task/1",
        trial_index=0,
        benchmark="a/b c",
        domain="d:e",
        execution_fingerprint="x/y=z",
    )
    assert quoted.key == (
        "task/1:0|benchmark=a%2Fb%20c|domain=d%3Ae|execution_fingerprint=x%2Fy%3Dz"
    )


def test_p1_01_eval_bundle_enforces_checkpoint_refs_when_snapshots_present() -> None:
    with pytest.raises(ValidationError, match="Missing checkpoint_ref entries"):
        EvalBundle(trajectories=[_active_trajectory()], snapshots={})
    with pytest.raises(ValidationError, match="ckpt://retail-002/0"):
        EvalBundle(trajectories=[_active_trajectory()], snapshots={"ckpt://other/0": {}})

    valid = EvalBundle(
        trajectories=[_active_trajectory()],
        snapshots={"ckpt://retail-002/0": {"step": 0}},
    )
    assert valid.snapshots["ckpt://retail-002/0"]["step"] == 0
    without_snapshots = EvalBundle(trajectories=[_active_trajectory()])
    assert "snapshots" not in without_snapshots.model_dump(mode="json")


def test_p0_02_eval_bundle_is_deeply_immutable() -> None:
    bundle = EvalBundle(
        trajectories=[_active_trajectory()],
        snapshots={"ckpt://retail-002/0": {"nested": {"step": 0}}},
        artifacts=[{"name": "report"}],
        execution_metadata={"nested": {"frame": "grid"}},
    )
    with pytest.raises(TypeError, match="immutable"):
        bundle.execution_metadata["nested"]["frame"] = "hacked"  # type: ignore[index]
    with pytest.raises(TypeError, match="immutable"):
        bundle.snapshots["ckpt://retail-002/0"]["nested"]["step"] = 1  # type: ignore[index]
    with pytest.raises(TypeError, match="immutable"):
        bundle.artifacts.append({"name": "new"})  # type: ignore[union-attr]
    with pytest.raises(ValidationError):
        bundle.execution_metadata = {}  # type: ignore[misc]
