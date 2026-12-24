"""T-030a tests for scripts/verify_v12_public_eval.py anti-forgery verifier."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from agent_eval_workbench.schemas import EvalBundle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "verify_v12_public_eval.py"
MODELS = {
    "deepseek/deepseek-v4.1-flash": {"eval_file": "deepseek.eval.json"},
    "gpt-6-luna": {"eval_file": "gpt6luna.eval.json"},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _trajectory(trace_id: str, steps: int) -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": trace_id,
        "task_id": f"task-{trace_id[:4]}",
        "benchmark": "custom",
        "domain": "test",
        "trial_index": 0,
        "seed": 42,
        "capabilities": {
            "has_environment_state": False,
            "has_step_checkpoints": False,
            "has_token_usage": False,
            "has_cost_ledger": False,
            "supports_replay": False,
            "supports_actor_attribution": True,
        },
        "agent_meta": {
            "adapter_type": "passive_messages",
            "agent_id": "agent-main",
            "model_name": "test-model",
        },
        "steps": [
            {
                "step_index": index,
                "span_id": f"span-{index:012d}",
                "actor_type": "agent",
                "actor_id": "agent-main",
                "role": "assistant",
                "content": f"step {index}",
            }
            for index in range(steps)
        ],
        "status": "completed",
    }


def _bundle_document(trace_specs: list[tuple[str, int]]) -> dict[str, Any]:
    bundle = EvalBundle.model_validate(
        {"trajectories": [_trajectory(tid, steps) for tid, steps in trace_specs]}
    )
    return bundle.model_dump(mode="json")


def _build_fixture(
    root: Path,
    *,
    trace_specs: list[tuple[str, int]] | None = None,
    summary_changes: dict[str, Any] | None = None,
    scanned_override: list[str] | None = None,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    trace_specs = trace_specs or [
        ("a" * 32, 2),
        ("b" * 32, 3),
        ("c" * 32, 2),
    ]
    eligible_ids = sorted(tid for tid, steps in trace_specs if steps >= 2)
    source_path = root / "source.eval.json"
    _write_json(source_path, _bundle_document(trace_specs))
    manifest = {
        "dataset": "synthetic-public-corpus",
        "eligibility_rule": "len(steps) >= 2 and valid non-empty trace_id",
        "files": [
            {
                "format": "eval_bundle",
                "path": str(source_path.resolve()),
                "sha256": _sha256(source_path),
            }
        ],
        "manifest_version": "1.0.0",
    }
    manifest_path = root / "v12_public_corpus_manifest.json"
    _write_json(manifest_path, manifest)
    manifest_sha = _sha256(manifest_path)
    sha_file = root / "v12_public_corpus_manifest.sha256"
    sha_file.write_text(f"{manifest_sha}  {manifest_path.name}\n", encoding="utf-8")
    acceptance_doc = root / "acceptance.md"
    acceptance_doc.write_text(
        f"| frozen | manifest sha256 |\n|---|---|\n| audit | `{manifest_sha}` |\n",
        encoding="utf-8",
    )
    instances = [
        {"instance_id": f"inst-{index}", "source_trace_id": eligible_ids[index % len(eligible_ids)]}
        for index in range(5)
    ]
    benchmark_path = root / "v12_dp_benchmark.json"
    _write_json(benchmark_path, {"schema_version": "1.0.0", "instances": instances})
    summary: dict[str, Any] = {
        "scanned_trace_ids": eligible_ids if scanned_override is None else scanned_override,
        "excluded_trace_count": len(trace_specs) - len(eligible_ids),
        "coverage_rate": 1.0,
        "models": MODELS,
        "overshoot_usd": 0.0,
        "total_spend_usd": 0.42,
    }
    if summary_changes:
        summary.update(summary_changes)
    summary_path = root / "v12_dp_eval_summary.json"
    _write_json(summary_path, summary)
    report_doc = root / "EVALUATION_REPORT.md"
    report_doc.write_text(
        "# Evaluation Report\n\nArchived artifact: `v12_dp_benchmark.json`.\n", encoding="utf-8"
    )
    return {
        "manifest": manifest_path,
        "sha": sha_file,
        "acceptance": acceptance_doc,
        "benchmark": benchmark_path,
        "summary": summary_path,
        "report": report_doc,
    }


def _run_verifier(paths, *, omit_sha=False):
    sha = paths["manifest"].parent / "missing.sha256" if omit_sha else paths["sha"]
    pairs = (
        ("--manifest", paths["manifest"]),
        ("--expected-manifest-sha256-file", sha),
        ("--acceptance-doc", paths["acceptance"]),
        ("--benchmark", paths["benchmark"]),
        ("--summary", paths["summary"]),
        ("--report-doc", paths["report"]),
    )
    cmd = [sys.executable, str(SCRIPT), *(str(part) for pair in pairs for part in pair)]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def test_verifier_passes_all_valid_fields(tmp_path: Path) -> None:
    paths = _build_fixture(tmp_path / "valid")
    result = _run_verifier(paths)
    assert result.returncode == 0, result.stderr
    assert "passed" in result.stdout


def test_missing_sha256_file_exits_2(tmp_path: Path) -> None:
    paths = _build_fixture(tmp_path / "missing")
    result = _run_verifier(paths, omit_sha=True)
    assert result.returncode == 2


def test_empty_or_malformed_sha256_value_exits_2(tmp_path: Path) -> None:
    for label, content in (
        ("empty", ""),
        ("blank", "   \n"),
        ("short", "abc123  manifest.json\n"),
        ("uppercase_nonhex", "A" * 64 + "  manifest.json\n"),
    ):
        paths = _build_fixture(tmp_path / label)
        paths["sha"].write_text(content, encoding="utf-8")
        result = _run_verifier(paths)
        assert result.returncode == 2, label


def test_tampered_manifest_exits_1(tmp_path: Path) -> None:
    paths = _build_fixture(tmp_path / "tampered")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    manifest["dataset"] = "tampered-dataset"
    _write_json(paths["manifest"], manifest)
    result = _run_verifier(paths)
    assert result.returncode == 1


def test_insufficient_coverage_exits_1(tmp_path: Path) -> None:
    trace_specs = [("a" * 32, 2), ("b" * 32, 2), ("d" * 32, 1)]
    paths = _build_fixture(
        tmp_path / "coverage",
        trace_specs=trace_specs,
        summary_changes={"excluded_trace_count": 1, "coverage_rate": 1.0},
    )
    result = _run_verifier(paths)
    assert result.returncode == 1
    paths2 = _build_fixture(
        tmp_path / "coverage2",
        trace_specs=trace_specs,
        summary_changes={"excluded_trace_count": 1, "coverage_rate": 2 / 3},
    )
    assert _run_verifier(paths2).returncode == 1


def test_wrong_excluded_trace_count_exits_1(tmp_path: Path) -> None:
    paths = _build_fixture(
        tmp_path / "excluded",
        summary_changes={"excluded_trace_count": 1, "coverage_rate": 1.0},
    )
    result = _run_verifier(paths)
    assert result.returncode == 1


def test_forged_summary_models_budget_and_overshoot_exit_1(tmp_path: Path) -> None:
    cases: list[tuple[str, dict[str, Any]]] = [
        ("wrong_models", {"models": {"deepseek/deepseek-v4.1-flash": {}}}),
        (
            "extra_model",
            {"models": {**MODELS, "other/model": {}}},
        ),
        ("overshoot", {"overshoot_usd": 0.01}),
        ("over_budget", {"total_spend_usd": 1.01}),
        ("write_overshoot", {"overshoot_usd": 0.01}),
    ]
    for label, changes in cases:
        paths = _build_fixture(tmp_path / label, summary_changes=changes)
        result = _run_verifier(paths)
        assert result.returncode == 1, (label, result.stdout, result.stderr)


def test_scanned_ids_and_benchmark_eligibility_are_recomputed(tmp_path: Path) -> None:
    paths = _build_fixture(
        tmp_path / "scanned",
        scanned_override=["a" * 32, "b" * 32],
    )
    assert _run_verifier(paths).returncode == 1
    paths2 = _build_fixture(tmp_path / "benchmark")
    benchmark = json.loads(paths2["benchmark"].read_text(encoding="utf-8"))
    benchmark["instances"][0]["source_trace_id"] = "z" * 32
    _write_json(paths2["benchmark"], benchmark)
    assert _run_verifier(paths2).returncode == 1
