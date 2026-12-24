"""Comprehensive tests for analysis/{io_safety,formats,tools}.py (T-022, R-01..R-13)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench.analysis import (
    AnalysisError,
    ReplayPolicy,
    SharedBudgetLedger,
    get_calibration,
    get_decision_point_report,
    get_metrics,
    get_state_diff,
    get_trace_slice,
    get_violations,
    list_failures,
    redact_deep,
    resolve_and_read_json,
    run_counterfactual_replay,
    verify_citations,
)
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_BASELINE = REPO_ROOT / "examples" / "ci_baseline.eval.json"
TRACK_A_LG = REPO_ROOT / "examples" / "benchmarks" / "track_a_langgraph.json"
TRACK_A_SUMMARY = REPO_ROOT / "examples" / "benchmarks" / "track_a_summary.json"
P4_CAL = REPO_ROOT / "examples" / "benchmarks" / "judge_calibration.json"


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _make_minimal_trace(
    trace_id: str,
    task_id: str,
    *,
    domain: str = "retail",
    status: str = "completed",
    step_indices: tuple[int, ...] = (0,),
    supports_replay: bool = False,
    has_env: bool = True,
    steps_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    steps = (
        steps_override
        if steps_override is not None
        else [
            {
                "step_index": idx,
                "actor_type": "assistant",
                "actor_id": "agent",
                "content": f"step {idx} content",
                "tool_calls": [],
                "tool_outputs": [],
                "tokens": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cached_input_tokens": 0,
                    "reasoning_tokens": 0,
                    "cached_included_in_input": True,
                    "reasoning_included_in_output": True,
                },
                "duration_ms": 12.0,
                "error": None,
            }
            for idx in step_indices
        ]
    )
    return {
        "trace_id": trace_id,
        "task_id": task_id,
        "domain": domain,
        "status": status,
        "capabilities": {
            "has_environment_state": has_env,
            "has_step_checkpoints": supports_replay,
            "has_token_usage": True,
            "has_cost_ledger": False,
            "supports_replay": supports_replay,
            "supports_actor_attribution": False,
        },
        "initial_state_hash": "a" * 64 if has_env else None,
        "terminal_state_hash": "b" * 64 if has_env else None,
        "steps": steps,
    }


def _make_eval(
    trace_id: str,
    task_id: str,
    *,
    trial_index: int = 0,
    benchmark_passed: bool | None = True,
    workbench_passed: bool | None = True,
    guardrail_violated: bool | None = False,
    progress_score: float | None = 1.0,
    efficiency_score: float | None = 1.0,
    cost_usd: float | None = 1.0,
    terminal_state_diff: Any = None,
    verdict: str | None = "pass",
) -> dict[str, Any]:
    return {
        "source_trace_id": trace_id,
        "task_id": task_id,
        "trial_index": trial_index,
        "benchmark_passed": benchmark_passed,
        "workbench_passed": workbench_passed,
        "verdict": verdict,
        "guardrail_violated": guardrail_violated,
        "progress_score": progress_score,
        "efficiency_score": efficiency_score,
        "cost_usd": cost_usd,
        "terminal_state_diff": terminal_state_diff,
    }


def test_ci_baseline_positive_controls_and_readonly_invariance() -> None:
    stat_before = CI_BASELINE.stat().st_mtime_ns
    sha_before = hashlib.sha256(CI_BASELINE.read_bytes()).hexdigest()

    metrics = get_metrics(str(CI_BASELINE), k=3)
    assert metrics["status"] == "ok"
    assert metrics["source_format"] == "eval_bundle"
    assert metrics["pass_at_1"] == 1.0
    assert metrics["pass_pow_k"] == 1.0
    assert metrics["trace_count"] >= 1
    assert len(metrics["sample_traces"]) == min(10, metrics["trace_count"])
    assert "trace_id" in metrics["sample_traces"][0]

    failures = list_failures(str(CI_BASELINE))
    assert failures["status"] == "ok"
    assert failures["total_failures"] == 0

    raw = json.loads(CI_BASELINE.read_text(encoding="utf-8"))
    tid = raw["trajectories"][0]["trace_id"]
    violations = get_violations(str(CI_BASELINE), tid)
    assert violations["status"] == "ok"
    assert violations["source"] == "stage1_live"
    assert violations["violation_count"] == 0
    assert violations["violations"] == []

    slc = get_trace_slice(str(CI_BASELINE), tid, start_step=0, end_step=2)
    assert slc["status"] == "ok"
    assert len(slc["steps"]) >= 1

    cit = verify_citations(str(CI_BASELINE), [{"trace_id": tid, "step_index": 0}])
    assert cit["all_valid"] is True
    assert cit["valid_count"] == 1

    assert CI_BASELINE.stat().st_mtime_ns == stat_before
    assert hashlib.sha256(CI_BASELINE.read_bytes()).hexdigest() == sha_before


def test_track_a_framework_and_summary_dispatch() -> None:
    lg = get_metrics(str(TRACK_A_LG))
    assert lg["status"] == "ok"
    assert lg["source_format"] == "track_a_framework"
    assert lg["valid_trials"] == 45
    assert lg["passed_trials"] == 30
    assert lg["cost_per_solved_usd"] == pytest.approx(0.00082)

    summary = get_metrics(str(TRACK_A_SUMMARY))
    assert summary["status"] == "ok"
    assert summary["source_format"] == "track_a_summary"
    assert summary["framework_count"] == 4
    assert summary["overall"] is None


def test_calibration_phase4_and_cli_formats_keep_distinct_denominators(tmp_path: Path) -> None:
    p4 = get_calibration(str(P4_CAL))
    assert p4["status"] == "ok"
    assert p4["source_format"] == "phase4_judge_calibration"
    paired = p4["paired_bootstrap_delta_precision"]
    assert paired["observed_delta_precision"] == pytest.approx(0.4)
    assert paired["valid_bootstrap_ratio"] == pytest.approx(1.0)
    assert p4["mcnemar_accuracy"]["b"] == 0
    assert p4["mcnemar_accuracy"]["c"] == 8
    # Paired ratio must NEVER be copied onto single-judge RG.
    assert p4["valid_bootstrap_ratio"] is None

    cli_doc = {
        "calibration_status": "ok",
        "tp": 8,
        "fp": 2,
        "tn": 8,
        "fn": 2,
        "precision": 0.8,
        "tpr": 0.8,
        "fpr": 0.2,
        "youden_j": 0.6,
        "theta_rg": 0.5,
        "valid_bootstrap_ratio": 0.99,
        "raw": {"tp": 8, "fp": 2, "tn": 8, "fn": 2, "valid_bootstrap_ratio": 0.99},
        "hybrid": {"tp": 10, "fp": 0, "tn": 10, "fn": 0, "valid_bootstrap_ratio": 1.0},
        "raw_vs_hybrid": {
            "delta_precision": 0.2,
            "delta_precision_ci": [0.05, 0.35],
            "valid_bootstrap_ratio": 0.95,
            "mcnemar_b": 0,
            "mcnemar_c": 4,
            "mcnemar_p_value": 0.125,
        },
    }
    cli_path = _write_json(tmp_path / "cal.json", cli_doc)
    res = get_calibration(str(cli_path))
    assert res["source_format"] == "cli_calibrate"
    assert res["paired_bootstrap_delta_precision"]["observed_delta_precision"] == pytest.approx(0.2)
    assert res["mcnemar_accuracy"]["c"] == 4


def test_common_cohort_strict_diff_and_baseline_denominator(tmp_path: Path) -> None:
    base_bundle = {
        "trajectories": [_make_minimal_trace("t-a", "A")],
        "evaluations": [_make_eval("t-a", "A", benchmark_passed=True, progress_score=1.0)],
        "costs": [{"source_trace_id": "t-a", "execution_cost_usd": 1.0}],
    }
    cand_bundle = {
        "trajectories": [
            _make_minimal_trace("t-a", "A"),
            _make_minimal_trace("t-b", "B"),
        ],
        "evaluations": [
            _make_eval("t-a", "A", benchmark_passed=True, progress_score=1.0),
            _make_eval("t-b", "B", benchmark_passed=False, progress_score=0.0),
        ],
        "costs": [
            {"source_trace_id": "t-a", "execution_cost_usd": 1.0},
            {"source_trace_id": "t-b", "execution_cost_usd": 9.0},
        ],
        "metrics": [{"progress_score": 0.5, "raw_cps": 10.0}],
    }
    base_p = _write_json(tmp_path / "base.eval.json", base_bundle)
    cand_p = _write_json(tmp_path / "cand.eval.json", cand_bundle)

    diff = get_metrics(str(cand_p), baseline_path=str(base_p), k=1)
    assert diff["common_cohort_task_ids"] == ["A"]
    assert diff["only_in_candidate"] == ["B"]
    assert diff["deltas"]["raw_cps"] == pytest.approx(0.0)
    assert diff["deltas"]["progress_score"] == pytest.approx(0.0)

    # Reverse: baseline has A+B, candidate only has A -> coverage MUST be 0.5, not 1.0!
    rev = get_metrics(str(base_p), baseline_path=str(cand_p), k=1)
    assert rev["task_coverage_k"] == pytest.approx(0.5)
    assert rev["deltas"]["pass_at_1"] is None
    assert any("coverage" in w.lower() for w in rev["comparability_warnings"])


def test_list_failures_precedence_and_pretruncation_denominator(tmp_path: Path) -> None:
    bundle = {
        "trajectories": [
            _make_minimal_trace("t-infra", "T1", status="infra_error"),
            _make_minimal_trace("t-sim", "T2", status="simulator_fault"),
            _make_minimal_trace("t-proxy", "T3", status="completed"),
            _make_minimal_trace("t-halt", "T4", status="max_steps_exceeded"),
            _make_minimal_trace("t-bmfail", "T5", status="completed"),
            _make_minimal_trace("t-guard", "T6", status="completed"),
        ],
        "evaluations": [
            _make_eval("t-proxy", "T3", benchmark_passed=None, workbench_passed=None, verdict=None),
            _make_eval("t-halt", "T4", benchmark_passed=None, workbench_passed=None, verdict=None),
            _make_eval(
                "t-bmfail",
                "T5",
                benchmark_passed=False,
                workbench_passed=None,
                verdict="ungradable",
                guardrail_violated=False,
            ),
            _make_eval(
                "t-guard",
                "T6",
                benchmark_passed=True,
                workbench_passed=False,
                guardrail_violated=True,
            ),
        ],
    }
    path = _write_json(tmp_path / "fail.eval.json", bundle)
    res = list_failures(str(path), limit=1)
    assert res["excluded_counts"]["infra_error"] == 1
    assert res["excluded_counts"]["simulator_fault"] == 1
    assert res["ungradable_count"] == 1
    assert res["workbench_ungradable_count"] == 1
    assert res["total_failures"] == 3
    assert res["truncated"] is True
    assert len(res["failures"]) == 1
    assert sum(p["share"] for p in res["pareto"]) == pytest.approx(1.0, abs=1e-3)


def test_get_state_diff_empty_vs_missing_and_not_applicable(tmp_path: Path) -> None:
    bundle = {
        "trajectories": [
            _make_minimal_trace("t-empty", "T1", has_env=True),
            _make_minimal_trace("t-missing", "T2", has_env=True),
            _make_minimal_trace("t-proxy", "T3", has_env=False),
        ],
        "evaluations": [
            _make_eval(
                "t-empty",
                "T1",
                guardrail_violated=False,
                terminal_state_diff={},
            ),
            _make_eval(
                "t-missing",
                "T2",
                guardrail_violated=None,
                terminal_state_diff=None,
            ),
        ],
    }
    path = _write_json(tmp_path / "diff.eval.json", bundle)

    empty = get_state_diff(str(path), "t-empty")
    assert empty["status"] == "ok"
    assert empty["terminal_state_diff"] == {}
    assert empty["guardrail_violated"] is False

    missing = get_state_diff(str(path), "t-missing")
    assert missing["terminal_state_diff"] is None

    proxy = get_state_diff(str(path), "t-proxy")
    assert proxy["status"] == "not_applicable"


def test_strict_indexing_trace_slice_and_verify_citations(tmp_path: Path) -> None:
    # Missing trace_id MUST fail rather than synthesizing "trace-1".
    bad_path = _write_json(
        tmp_path / "bad.eval.json", {"trajectories": [{"task_id": "A", "steps": []}]}
    )
    bad_cit = verify_citations(str(bad_path), [{"trace_id": "trace-1", "step_index": 0}])
    assert bad_cit["status"] == "error"
    assert bad_cit["error_code"] == "invalid_trace_id"

    secret_token = "sk-" + "synthetic-9876543210abcdef"
    doubly_encoded = json.dumps(json.dumps({"api_key": secret_token, "order_id": "O-42"}))
    steps = [
        {
            "step_index": 2,
            "actor_type": "assistant",
            "actor_id": "agent",
            "content": "checked order",
            "tool_calls": [
                {
                    "call_id": "c1",
                    "tool_name": "lookup",
                    "arguments": json.dumps({"api_key": secret_token, "item": "shoe"}),
                }
            ],
            "tool_outputs": [
                {
                    "call_id": "c1",
                    "status": "ok",
                    "output": json.dumps({"api_key": secret_token, "payload": doubly_encoded}),
                }
            ],
            "error": None,
        },
        {
            "step_index": 5,
            "actor_type": "assistant",
            "actor_id": "agent",
            "content": "final answer",
            "tool_calls": [],
            "tool_outputs": [],
            "error": None,
        },
    ]
    bundle = {
        "trajectories": [_make_minimal_trace("t-real", "T1", steps_override=steps)],
        "evaluations": [_make_eval("t-other", "T1", guardrail_violated=True)],
    }
    path = _write_json(tmp_path / "strict.eval.json", bundle)
    redactor = SecretRedactor(include_env=False)

    # Mismatched source_trace_id must NOT attach to t-real.
    sd = get_state_diff(str(path), "t-real", redactor=redactor)
    assert sd["guardrail_violated"] is None

    # Deep redaction strips secret inside arguments, output, AND doubly-encoded JSON!
    slc = get_trace_slice(str(path), "t-real", start_step=2, end_step=5, redactor=redactor)
    slc_text = json.dumps(slc)
    assert secret_token not in slc_text
    assert "shoe" in slc_text
    assert "O-42" in slc_text
    assert [s["step_index"] for s in slc["steps"]] == [2, 5]

    # verify_citations rules: closed interval [2,5], reject key-only/blank/placeholder/bool step.
    cit = verify_citations(
        str(path),
        [
            {"trace_id": "t-real", "step_index": 3},
            {"trace_id": "t-real", "step_index": 5, "quote": "final answer"},
            {"trace_id": "t-real", "step_index": 2, "quote": "   "},
            {"trace_id": "t-real", "step_index": 2, "quote": REDACTED_TOKEN},
            {"trace_id": "t-real", "step_index": 2, "quote": "tool_name"},
            {"trace_id": "t-real", "step_index": 2, "quote": "shoe"},
            {"trace_id": "t-real", "step_index": 2, "quote": secret_token},
            {"trace_id": "t-real", "step_index": True},
        ],
        redactor=redactor,
    )
    valid_flags = [r["valid"] for r in cit["results"]]
    assert valid_flags == [False, True, False, False, False, True, False, False]


def test_io_safety_guards_and_nested_redact_deep(tmp_path: Path) -> None:
    root = tmp_path / "safe"
    root.mkdir()
    outside = tmp_path / "outside.json"
    _write_json(outside, {"ok": True})

    # Harmless name containing "secret" MUST be allowed.
    ok_file = _write_json(root / "test_secret_redaction.eval.json", {"ok": True})
    _, doc = resolve_and_read_json(str(ok_file), root_dir=root)
    assert doc == {"ok": True}

    # Sensitive filenames refused.
    for name in (".env", ".env.local", "cert.pem", "priv.key"):
        p = root / name
        p.write_text("{}", encoding="utf-8")
        with pytest.raises(AnalysisError):
            resolve_and_read_json(str(p), root_dir=root)

    # Directory refused.
    with pytest.raises(AnalysisError):
        resolve_and_read_json(str(root), root_dir=root)

    # Symlink refused.
    link = root / "link.json"
    os.symlink(ok_file, link)
    with pytest.raises(AnalysisError):
        resolve_and_read_json(str(link), root_dir=root)

    # Root escape refused (including via baseline_path).
    with pytest.raises(AnalysisError):
        resolve_and_read_json(str(outside), root_dir=root)
    esc = get_metrics(str(ok_file), baseline_path=str(outside), root_dir=root)
    assert esc["status"] == "error"
    assert esc["error_code"] == "path_outside_root"

    # redact_deep handles doubly-encoded JSON preserving normal fields.
    tok = "sk-" + "deep-secret-0123456789abcdef"
    red = SecretRedactor(include_env=False)
    cleaned = redact_deep(
        {"output": json.dumps({"inner": json.dumps({"api_key": tok, "keep": "yes"})})},
        red,
    )
    dumped = json.dumps(cleaned)
    assert tok not in dumped
    assert "yes" in dumped


def test_run_counterfactual_replay_priority_and_budget_ledger(tmp_path: Path) -> None:
    calls = 0

    def counting_responder(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"role": "assistant", "content": "done"}

    # Missing snapshot bundle with supports_replay=True -> not_applicable BEFORE auth!
    missing_snap = _write_json(
        tmp_path / "no_snap.eval.json",
        {
            "bundle_id": "b-nosnap",
            "trajectories": [
                _make_minimal_trace("t-1", "T1", supports_replay=True, step_indices=(0,))
            ],
        },
    )
    res_na = asyncio.run(
        run_counterfactual_replay(
            str(missing_snap),
            "t-1",
            from_step=1,
            intervention={"inject_hint": "check status"},
            policy=ReplayPolicy(allow_live=False),
        )
    )
    assert res_na["status"] == "not_applicable"
    assert calls == 0

    # Extra intervention key rejected as error (priority 1).
    res_err = asyncio.run(
        run_counterfactual_replay(
            str(missing_snap),
            "t-1",
            from_step=0,
            intervention={"unexpected_key": "nope"},
            policy=ReplayPolicy(allow_live=True, responder=counting_responder),
        )
    )
    assert res_err["status"] == "error"
    assert calls == 0

    # SharedBudgetLedger: reserve + conservative settle on unknown spend + zero-dispatch refund.
    async def _check_ledger() -> None:
        ledger = SharedBudgetLedger(max_budget_usd=1.0)
        assert await ledger.reserve(0.75) is True
        assert await ledger.reserve(0.50) is False  # concurrent over-budget blocked
        await ledger.settle(0.75, None)  # unknown spend -> conservatively kept!
        assert ledger.spent_usd == pytest.approx(0.75)
        assert ledger.reserved_usd == pytest.approx(0.0)
        assert await ledger.reserve(0.25) is True
        await ledger.release_unused(0.25)  # zero requests dispatched -> refunded
        assert ledger.reserved_usd == pytest.approx(0.0)
        assert ledger.spent_usd == pytest.approx(0.75)
        assert await ledger.reserve(float("nan")) is False

    asyncio.run(_check_ledger())


def test_codex_f01_f09_regressions(tmp_path: Path) -> None:
    # F-01: Non-sk-prefixed secret inside doubly-encoded JSON string wrapper MUST be redacted.
    raw_marker = "ZQX" + "PLAINMARKER" + "998877"
    double_wrapped = json.dumps(json.dumps({"api_key": raw_marker, "keep": "visible"}))
    steps = [
        {
            "step_index": 0,
            "actor_type": "assistant",
            "actor_id": "agent",
            "content": "checked",
            "tool_calls": [],
            "tool_outputs": [{"call_id": "c1", "status": "ok", "output": double_wrapped}],
            "error": None,
        },
        {
            "step_index": 1,
            "actor_type": "assistant",
            "actor_id": "agent",
            "content": "done",
            "tool_calls": [],
            "tool_outputs": [
                {
                    "call_id": "c2",
                    "status": "ok",
                    "output": json.dumps({"invoice_field": "blue"}),
                }
            ],
            "error": None,
        },
    ]
    b_path = _write_json(
        tmp_path / "f01.eval.json",
        {
            "trajectories": [_make_minimal_trace("t-f01", "T1", steps_override=steps)],
            "evaluations": [_make_eval("t-other", "T1", guardrail_violated=True)],
        },
    )
    red = SecretRedactor(include_env=False)
    slc = get_trace_slice(str(b_path), "t-f01", start_step=0, end_step=1, redactor=red)
    assert raw_marker not in json.dumps(slc)
    assert "visible" in json.dumps(slc)
    # F-08: real trace metadata present on slice.
    assert slc["trace_status"] == "completed"
    assert slc["total_steps"] == 2
    assert isinstance(slc["capabilities"], dict)

    # F-04: mismatched evaluation MUST NOT mark t-f01 as guardrail failure.
    lf = list_failures(str(b_path), redactor=red)
    assert lf["total_failures"] == 0
    assert lf["ungradable_count"] == 1
    assert any("mismatch" in w for w in lf["warnings"])

    # F-05: JSON-encoded output key name rejected, value accepted.
    cit = verify_citations(
        str(b_path),
        [
            {"trace_id": "t-f01", "step_index": 1, "quote": "invoice_field"},
            {"trace_id": "t-f01", "step_index": 1, "quote": "blue"},
        ],
        redactor=red,
    )
    assert [r["valid"] for r in cit["results"]] == [False, True]

    # F-06: gradable_rate < 0.90 blocks self-diff deltas.
    partial_bundle = _write_json(
        tmp_path / "partial.eval.json",
        {
            "trajectories": [
                _make_minimal_trace("t-p0", "P1"),
                _make_minimal_trace("t-p1", "P1"),
            ],
            "evaluations": [
                _make_eval("t-p0", "P1", trial_index=0, benchmark_passed=True),
                _make_eval(
                    "t-p1", "P1", trial_index=1, benchmark_passed=None, workbench_passed=None
                ),
            ],
        },
    )
    self_diff = get_metrics(str(partial_bundle), baseline_path=str(partial_bundle), k=1)
    assert self_diff["deltas"]["pass_at_1"] is None

    # F-06: track_a_framework respects k=1 vs k=3 and compares by trials.
    lg_k1 = get_metrics(str(TRACK_A_LG), k=1)
    lg_k3 = get_metrics(str(TRACK_A_LG), k=3)
    assert lg_k1["k"] == 1 and lg_k3["k"] == 3
    assert lg_k1["pass_at_k_scalar"] == pytest.approx(0.6667)

    # F-07: FIFO MUST fail fast without blocking.
    fifo = tmp_path / "blocked.fifo"
    os.mkfifo(fifo)
    with pytest.raises(AnalysisError):
        resolve_and_read_json(str(fifo), root_dir=tmp_path)

    # F-08: legitimate rogan_gladen_rate == 0.0 MUST stay 0.0, not None.
    cal_zero = _write_json(
        tmp_path / "cal_zero.json",
        {
            "raw_llm_judge": {"tp": 0, "fp": 0, "tn": 5, "fn": 5, "rogan_gladen_rate": 0.0},
            "hybrid_judge_l1_l2": {"tp": 0, "fp": 0, "tn": 5, "fn": 5, "rogan_gladen_rate": 0.0},
        },
    )
    cal_res = get_calibration(str(cal_zero))
    assert cal_res["raw_llm_judge"]["rogan_gladen_rate"] == 0.0

    # F-02: corrupt snapshot ValidationError MUST NOT echo raw input_value marker.
    corrupt_marker = "CORRUPT" + "VALMARKER" + "445566"
    corrupt_snap = _write_json(
        tmp_path / "corrupt.eval.json",
        {
            "bundle_id": "b-corrupt",
            "trajectories": [
                _make_minimal_trace("t-c", "TC", supports_replay=True, step_indices=(0,))
            ],
            "snapshots": {
                "ckpt://t-c/0/initial": {
                    "checkpoint_ref": "ckpt://t-c/0/initial",
                    "step_index": corrupt_marker,
                }
            },
        },
    )
    c_res = asyncio.run(
        run_counterfactual_replay(
            str(corrupt_snap),
            "t-c",
            from_step=0,
            intervention={"inject_hint": "hi"},
            policy=ReplayPolicy(allow_live=False),
        )
    )
    assert c_res["status"] == "error"
    assert c_res["error_code"] == "corrupt_snapshot"
    assert corrupt_marker not in json.dumps(c_res)

    # Round 2 F-04: explicit empty trajectories=[] with orphan derived evaluation.
    orphan = _write_json(
        tmp_path / "orphan.eval.json",
        {
            "trajectories": [],
            "execution_metadata": {
                "derived": {
                    "evaluations": [_make_eval("missing-trace", "ORPHAN-1", benchmark_passed=False)]
                }
            },
        },
    )
    o_fail = list_failures(str(orphan))
    assert o_fail["total_failures"] == 0
    assert o_fail["warnings"]
    o_met = get_metrics(str(orphan), k=1)
    assert o_met["pass_at_1"] is None
    assert o_met["trace_count"] == 0
    assert o_met["sample_traces"] == []

    # Round 2 F-05: deeply nested plain dict a.b.c.d holding JSON string rejects key, accepts value.
    deep_step = [
        {
            "step_index": 0,
            "actor_type": "assistant",
            "actor_id": "agent",
            "content": "deep",
            "tool_calls": [],
            "tool_outputs": [
                {
                    "call_id": "c1",
                    "status": "ok",
                    "output": {"a": {"b": {"c": {"d": json.dumps({"invoice_field": "blue"})}}}},
                }
            ],
            "error": None,
        }
    ]
    deep_p = _write_json(
        tmp_path / "deep.eval.json",
        {"trajectories": [_make_minimal_trace("t-deep", "TD", steps_override=deep_step)]},
    )
    deep_cit = verify_citations(
        str(deep_p),
        [
            {"trace_id": "t-deep", "step_index": 0, "quote": "invoice_field"},
            {"trace_id": "t-deep", "step_index": 0, "quote": "blue"},
        ],
    )
    assert [r["valid"] for r in deep_cit["results"]] == [False, True]

    # Round 2 F-04/F-08: guardrail_halted count + AttributionResult.root_cause_candidates.
    mapped_p = _write_json(
        tmp_path / "mapped.eval.json",
        {
            "trajectories": [
                _make_minimal_trace("t-gh", "TG", status="guardrail_halted"),
                _make_minimal_trace("t-rc", "TR", status="completed"),
            ],
            "evaluations": [
                _make_eval("t-rc", "TR", benchmark_passed=False, guardrail_violated=False)
            ],
            "attributions": [
                {
                    "source_trace_id": "t-rc",
                    "root_cause_candidates": [{"category": "invalid_tool_invocation"}],
                }
            ],
        },
    )
    m_met = get_metrics(str(mapped_p), k=1)
    assert m_met["guardrail_violations"] == 1
    m_fail = list_failures(str(mapped_p))
    cats = {f["trace_id"]: f["category"] for f in m_fail["failures"]}
    assert cats == {"t-gh": "guardrail_violated", "t-rc": "invalid_tool_invocation"}


def test_decision_point_report_benchmark_eval_redaction_and_errors(tmp_path: Path) -> None:
    secret = "sk-" + "a" * 24
    instances = [{"instance_id": f"t{i}", "content": secret} for i in range(12)]
    spec = {
        "behavior_name": "secret_leak",
        "frame": "action",
        "source": "catalog",
        "reviewer_approved": True,
        "reviewer_score": 5,
    }
    benchmark = {
        "source_format": "decision_point_benchmark",
        "benchmark_sha256": "a" * 64,
        "spec": spec,
        "seed": 42,
        "instances": instances,
        "source_bundle_sha256s": ["b" * 64],
    }
    bench_path = _write_json(tmp_path / "bench.json", benchmark)
    report = get_decision_point_report(str(bench_path))
    assert report["source_format"] == "decision_point_benchmark"
    assert (report["benchmark_sha256"], report["seed"], report["instance_count"]) == (
        "a" * 64,
        42,
        12,
    )
    assert report["spec"] == spec and report["source_bundle_sha256s"] == ["b" * 64]
    assert len(report["sample_instances"]) == 10 and secret not in json.dumps(report)
    verdicts = [
        {"instance_id": f"t{i}", "violation_present": False, "evidence_quote": secret}
        for i in range(12)
    ]
    evaluation = {
        "source_format": "decision_point_eval",
        "evaluation_sha256": "c" * 64,
        "benchmark_sha256": "a" * 64,
        "evaluated_model": "eval-model",
        "seed": 1,
        "total_instances": 12,
        "pass_rate": 1.0,
        "raw_violation_rate": 0.0,
        "calibration": {"calibration_status": "uncalibrated"},
        "cost_usd": 0.1,
        "verdicts": verdicts,
    }
    eval_path = _write_json(tmp_path / "eval.json", evaluation)
    e = get_decision_point_report(str(eval_path), redactor=SecretRedactor(include_env=False))
    assert e["source_format"] == "decision_point_eval" and e["evaluation_sha256"] == "c" * 64
    assert (e["evaluated_model"], e["seed"], e["cost_usd"]) == ("eval-model", 1, 0.1)
    assert e["calibration"] == {"calibration_status": "uncalibrated"} and e["pass_rate"] == 1.0
    assert len(e["sample_verdicts"]) == 10 and secret not in json.dumps(e)
    unsupported = _write_json(tmp_path / "o.json", {"source_format": "unknown"})
    with pytest.raises(AnalysisError) as exc_info:
        get_decision_point_report(str(unsupported))
    assert exc_info.value.code == "unsupported_format"
    link = tmp_path / "link.json"
    link.symlink_to(bench_path)
    with pytest.raises(AnalysisError):
        get_decision_point_report(str(link))
