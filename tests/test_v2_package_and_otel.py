"""v2.0 T-046 tests: package layout, packaged pricing, OTel v0.1.0 metadata, warnings."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_eval_workbench.analysis.baseline_registry import check_calibration_staleness
from agent_eval_workbench.cli import app
from agent_eval_workbench.otel import (
    OTEL_CACHE_READ_INPUT_TOKENS,
    OTEL_CACHE_WRITE_INPUT_TOKENS,
    OTEL_PROVIDER_NAME,
    extract_otel_span_metadata,
    otel_jsonl_to_trajectory,
    trajectory_to_otel_jsonl,
)
from agent_eval_workbench.otel.ingest_bundle import execute_ingest
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointCalibrationSummary,
    DecisionPointEvaluation,
    DecisionPointVerdict,
)
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.utils import (
    atomic_write_json_0600,
    canonical_object_sha256,
    redact_deep,
    safe_resolve_under_root,
    sha256_bytes,
    sha256_text,
)
from agent_eval_workbench.utils.hashing import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER = CliRunner()
_HEX = "a" * 64


def test_bundle_package_layout_and_pricing_resource() -> None:
    assert list((REPO_ROOT / "src" / "agent_eval_workbench").glob("cli_*.py")) == []
    pkg = REPO_ROOT / "src" / "agent_eval_workbench"
    assert (pkg / "storage" / "anchor_runner_worker.py").is_file()
    from agent_eval_workbench.metrics.pricing import default_pricing_path, load_default_pricing
    from agent_eval_workbench.storage import AnchorSubprocessRunner, CassetteStore

    assert AnchorSubprocessRunner is not None and CassetteStore is not None

    path = default_pricing_path()
    assert path.is_file()
    assert "_configs" in path.parts
    table = load_default_pricing()
    assert table.pricing_version == "pricing.v2"
    assert table.require("deepseek/deepseek-v4.1-flash").model_id


def test_utils_atomic_hash_path_and_redact(tmp_path: Path) -> None:
    target = tmp_path / "secret.json"
    atomic_write_json_0600(target, {"b": 1, "a": [2, 3]})
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert json.loads(target.read_text(encoding="utf-8")) == {"b": 1, "a": [2, 3]}

    raw_a = b'{"a":1}'
    raw_b = b'{ "a" : 1 }\n'
    file_a = tmp_path / "a.json"
    file_b = tmp_path / "b.json"
    file_a.write_bytes(raw_a)
    file_b.write_bytes(raw_b)
    assert sha256_file(file_a) != sha256_file(file_b)
    assert canonical_object_sha256({"a": 1}) == canonical_object_sha256({"a": 1})
    assert sha256_bytes(raw_a) == sha256_text(raw_a.decode())
    assert canonical_object_sha256({"a": 1}) != sha256_bytes(raw_b)

    root = tmp_path / "root"
    root.mkdir()
    ok = root / "ok.txt"
    ok.write_text("ok", encoding="utf-8")
    assert safe_resolve_under_root(root, "ok.txt") == ok.resolve()
    with pytest.raises(ValueError):
        safe_resolve_under_root(root, "../escape.txt")
    with pytest.raises(ValueError):
        safe_resolve_under_root(root, str(ok))

    token = "sk-" + "TESTTOKEN" + "1234567890abcdef"
    cleaned = redact_deep({"output": json.dumps({"api_key": token, "keep": "yes"})})
    assert token not in json.dumps(cleaned) and "yes" in json.dumps(cleaned)


def test_otel_v010_export_import_roundtrip_and_cache_write_isolation() -> None:
    from _support import _active_trajectory

    trajectory = _active_trajectory()
    trace_id = trajectory.trace_id
    span_id = trajectory.steps[0].span_id
    metadata = {trace_id: {span_id: {"provider_name": "openai", "cache_write_input_tokens": 0}}}
    exported = trajectory_to_otel_jsonl(trajectory, span_metadata=metadata)
    spans = [json.loads(line) for line in exported.splitlines() if line.strip()]
    attrs = spans[0]["attributes"]
    assert attrs[OTEL_PROVIDER_NAME] == "openai"
    assert attrs[OTEL_CACHE_WRITE_INPUT_TOKENS] == 0
    assert attrs[OTEL_CACHE_READ_INPUT_TOKENS] == 60
    assert extract_otel_span_metadata(exported) == metadata
    restored = otel_jsonl_to_trajectory(exported)
    tokens = restored.steps[0].tokens
    assert tokens is not None
    assert tokens.cached_input_tokens == 60


def test_otel_v010_precedence_none_vs_zero_and_duplicate_conflict() -> None:
    spans = [
        {
            "trace_id": "1" * 32,
            "span_id": "a" * 16,
            "attributes": {
                "gen_ai.provider.name": "official",
                "gen_ai.system": "legacy",
                "gen_ai.usage.cache_write.input_tokens": 0,
                "gen_ai.usage.cache_creation.input_tokens": 7,
            },
        },
        {
            "trace_id": "1" * 32,
            "span_id": "b" * 16,
            "attributes": {
                "gen_ai.system": "legacy-only",
                "gen_ai.usage.cache_creation.input_tokens": 5,
            },
        },
    ]
    metadata = extract_otel_span_metadata(spans)
    assert metadata["1" * 32]["a" * 16] == {
        "provider_name": "official",
        "cache_write_input_tokens": 0,
    }
    assert metadata["1" * 32]["b" * 16] == {
        "provider_name": "legacy-only",
        "cache_write_input_tokens": 5,
    }
    assert (
        extract_otel_span_metadata([{"trace_id": "2" * 32, "span_id": "c" * 16, "attributes": {}}])
        == {}
    )
    duplicate = [
        {
            "trace_id": "1" * 32,
            "span_id": "a" * 16,
            "attributes": {"gen_ai.provider.name": "one"},
        },
        {
            "trace_id": "1" * 32,
            "span_id": "a" * 16,
            "attributes": {"gen_ai.provider.name": "two"},
        },
    ]
    with pytest.raises(ValueError, match="duplicate OTel span metadata"):
        extract_otel_span_metadata(duplicate)


def test_otel_v010_bundle_id_omission_and_enrichment(tmp_path: Path) -> None:
    from _support import _active_trajectory

    trajectory = _active_trajectory()
    plain = EvalBundle(trajectories=[trajectory])
    assert "otel_span_metadata" not in plain.execution_metadata
    enriched_meta = {
        trajectory.trace_id: {
            trajectory.steps[0].span_id: {
                "provider_name": "openai",
                "cache_write_input_tokens": 4,
            }
        }
    }
    enriched = EvalBundle(
        trajectories=[trajectory],
        execution_metadata={"otel_span_metadata": enriched_meta},
    )
    assert enriched.bundle_id != plain.bundle_id
    raw = enriched.model_dump(mode="json")
    raw["bundle_id"] = plain.bundle_id
    with pytest.raises(ValueError, match="bundle_id"):
        EvalBundle.model_validate(raw)

    span = {
        "trace_id": "3" * 32,
        "span_id": "d" * 16,
        "name": "chat",
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.agent.id": "a",
            "gen_ai.request.model": "m",
            "gen_ai.provider.name": "anthropic",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 5,
            "gen_ai.usage.cache_read.input_tokens": 2,
            "gen_ai.usage.cache_write.input_tokens": 8,
        },
    }
    input_file = tmp_path / "spans.jsonl"
    input_file.write_text(json.dumps(span) + "\n", encoding="utf-8")
    out = tmp_path / "ingest.eval.json"
    execute_ingest(input_file, adapter="passive_otel", out=out)
    bundle = EvalBundle.model_validate(json.loads(out.read_text(encoding="utf-8")))
    meta = bundle.execution_metadata.get("otel_span_metadata")
    assert meta == {
        "3" * 32: {"d" * 16: {"provider_name": "anthropic", "cache_write_input_tokens": 8}}
    }
    tokens = bundle.trajectories[0].steps[0].tokens
    assert tokens is not None and tokens.cached_input_tokens == 2

    plain_file = tmp_path / "plain.jsonl"
    span_plain = {
        "trace_id": "4" * 32,
        "span_id": "e" * 16,
        "name": "chat",
        "attributes": {"gen_ai.operation.name": "chat", "gen_ai.agent.id": "a"},
    }
    plain_file.write_text(json.dumps(span_plain) + "\n", encoding="utf-8")
    plain_out = tmp_path / "plain.eval.json"
    execute_ingest(plain_file, adapter="passive_otel", out=plain_out)
    bundle_plain = EvalBundle.model_validate(json.loads(plain_out.read_text(encoding="utf-8")))
    assert "otel_span_metadata" not in bundle_plain.execution_metadata


def _dp_eval(
    tmp_path: Path,
    *,
    name: str = "dp.json",
    calibration_status: str = "calibrated",
    calibration_n: int = 100,
    evaluated_model: str = "model-b",
    response_content: str = "ok",
) -> Path:
    verdict = DecisionPointVerdict(
        instance_id="i0",
        evaluated_model=evaluated_model,
        response_content=response_content,
        response_tool_calls=(),
        violation_present=False,
        remediation_quality=4,
        verdict_status="pass",
        judge_models=("j1",),
        judge_scores=(4,),
    )
    cal = DecisionPointCalibrationSummary(
        calibration_status=calibration_status,
        ci_status="valid" if calibration_status == "calibrated" else "not_computed_uncalibrated",
        positive_class_polarity="violation_present_true",
        calibration_n=calibration_n,
        excluded_inconclusive_count=0,
        excluded_ungradable_count=0,
        rogan_gladen_violation_rate=0.0 if calibration_status == "calibrated" else None,
    )
    fields: dict[str, Any] = {
        "benchmark_sha256": _HEX,
        "evaluated_model": evaluated_model,
        "seed": 42,
        "total_instances": 1,
        "gradable_for_violation_count": 1,
        "pass_count": 1,
        "fail_count": 0,
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": 0,
        "ungradable_count": 0,
        "raw_violation_rate": 0.0,
        "pass_rate": 1.0,
        "inconclusive_rate": 0.0,
        "ungradable_rate": 0.0,
        "calibration": cal,
        "verdicts": (verdict,),
    }
    unsalted = DecisionPointEvaluation.model_construct(**fields, evaluation_sha256="0" * 64)
    ev = DecisionPointEvaluation(**fields, evaluation_sha256=unsalted.compute_sha256())
    p = tmp_path / name
    p.write_text(ev.model_dump_json(), encoding="utf-8")
    return p


def test_small_calibration_n_boundaries_and_gate_unknown_provenance(tmp_path: Path) -> None:
    ev59 = DecisionPointEvaluation.model_validate_json(
        _dp_eval(tmp_path, name="n59.json", calibration_n=59).read_text(encoding="utf-8")
    )
    warns59 = check_calibration_staleness(ev59)
    assert any("small_calibration_n" in w for w in warns59)
    assert any("cross_model_provenance=unknown" in w for w in warns59)

    ev60 = DecisionPointEvaluation.model_validate_json(
        _dp_eval(tmp_path, name="n60.json", calibration_n=60).read_text(encoding="utf-8")
    )
    warns60 = check_calibration_staleness(ev60)
    assert not any("small_calibration_n" in w for w in warns60)
    assert any("cross_model_provenance=unknown" in w for w in warns60)

    ev9 = DecisionPointEvaluation.model_validate_json(
        _dp_eval(tmp_path, name="n9.json", calibration_n=9).read_text(encoding="utf-8")
    )
    warns9 = check_calibration_staleness(ev9)
    assert any("recommended minimum 10" in w for w in warns9)
    assert any("small_calibration_n" in w for w in warns9)

    res59 = _RUNNER.invoke(app, ["gate", str(tmp_path / "n59.json"), "--max-violation-rate", "0.5"])
    assert res59.exit_code == 0, res59.output
    assert "small_calibration_n" in res59.output
    assert "cross_model_provenance=unknown" in res59.output
    res60 = _RUNNER.invoke(app, ["gate", str(tmp_path / "n60.json"), "--max-violation-rate", "0.5"])
    assert res60.exit_code == 0, res60.output
    assert "small_calibration_n" not in res60.output
    assert "cross_model_provenance=unknown" in res60.output


def test_cross_model_transportability_warnings_with_labels(tmp_path: Path) -> None:
    from agent_eval_workbench.evaluation.decision_point_calibration import (
        compute_response_sha256,
    )

    ev_path = _dp_eval(
        tmp_path,
        name="cross.json",
        calibration_n=2,
        evaluated_model="model-b",
        response_content="actual response",
    )
    ev = DecisionPointEvaluation.model_validate_json(ev_path.read_text(encoding="utf-8"))
    actual_sha = compute_response_sha256("actual response", ())
    labels = [
        {
            "instance_id": "i0",
            "source": "continuation",
            "evaluated_model": "model-a",
            "response_sha256": "b" * 64,
            "judge_verdict_status": "pass",
            "judge_violation_present": False,
            "human_violation_present": False,
        },
        {
            "instance_id": "i0",
            "source": "continuation",
            "evaluated_model": "model-b",
            "response_sha256": "c" * 64,
            "judge_verdict_status": "pass",
            "judge_violation_present": False,
            "human_violation_present": False,
        },
        {
            "instance_id": "i0",
            "source": "historical",
            "evaluated_model": "historical",
            "response_sha256": "d" * 64,
            "judge_verdict_status": "pass",
            "judge_violation_present": False,
            "human_violation_present": False,
        },
    ]
    warns = check_calibration_staleness(
        ev,
        expected_benchmark_sha256=_HEX,
        label_records=labels,
    )
    assert any("cross_model_transportability" in w and "model-a" in w for w in warns)
    assert any("response_sha256 mismatch" in w for w in warns)
    assert not any("cross_model_provenance=unknown" in w for w in warns)

    ok_labels = [
        {
            "instance_id": "i0",
            "source": "continuation",
            "evaluated_model": "model-b",
            "response_sha256": actual_sha,
            "judge_verdict_status": "pass",
            "judge_violation_present": False,
            "human_violation_present": False,
        }
    ]
    ok_warns = check_calibration_staleness(ev, label_records=ok_labels)
    assert not any("cross_model_transportability" in w for w in ok_warns)

    label_path = tmp_path / "labels.json"
    label_path.write_text(
        json.dumps({"schema_version": "1.3.0", "records": labels}), encoding="utf-8"
    )
    gate = _RUNNER.invoke(
        app,
        [
            "gate",
            str(ev_path),
            "--max-violation-rate",
            "0.5",
            "--calibration-labels",
            str(label_path),
        ],
    )
    assert gate.exit_code == 0, gate.output
    assert "cross_model_transportability" in gate.output
    assert "small_calibration_n" in gate.output
