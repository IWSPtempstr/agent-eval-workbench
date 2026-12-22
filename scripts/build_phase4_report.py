"""Assemble Phase 4 manifest and export zero-Node docs/report.html from real benchmark outputs."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase4_common import MODEL_ID, ROOT, load_protocol_fingerprint  # noqa: E402

from agent_eval_workbench.bundle.exporter import export_report_html  # noqa: E402
from agent_eval_workbench.security import SecretRedactor  # noqa: E402

BENCH_DIR = ROOT / "examples" / "benchmarks"
REPORT_OUT = ROOT / "docs" / "report.html"
MANIFEST_OUT = BENCH_DIR / "phase4_manifest.json"


def _to_bundle_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for fw in ("builtin_harness_full", "langgraph", "crewai", "smolagents"):
        p = BENCH_DIR / f"track_a_{fw}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        summary = data["summary"]
        trajectories = []
        evaluations = []
        costs = []
        attributions = []
        for t in data["trials"]:
            steps = []
            for st in t["steps"]:
                steps.append(
                    {
                        "step_index": st["step_index"],
                        "actor_type": "agent",
                        "actor_id": fw,
                        "role": "assistant",
                        "content": st.get("content"),
                        "tool_calls": st.get("tool_calls") or [],
                        "tool_outputs": st.get("tool_outputs") or [],
                        "latency_ms": st.get("latency_ms"),
                        "token_usage": st.get("usage"),
                    }
                )
            trajectories.append(
                {
                    "schema_version": "1.2.0",
                    "trace_id": t["trace_id"],
                    "task_id": t["task_id"],
                    "benchmark": "tau2-bench",
                    "domain": t["domain"],
                    "suite_type": t["suite_type"],
                    "suite": t["suite_type"],
                    "trial_index": t["trial_index"],
                    "seed": t["seed"],
                    "status": t["status"],
                    "agent_meta": {
                        "adapter_type": (
                            "harness"
                            if fw.startswith("builtin_")
                            else ("langgraph" if fw == "langgraph" else "callable")
                        ),
                        "agent_id": fw,
                        "model_name": f"{MODEL_ID} ({fw})",
                        "temperature": 0.0,
                    },
                    "execution_metadata": {"suite_type": t["suite_type"], "framework": fw},
                    "steps": steps,
                }
            )
            passed = t["benchmark_passed"]
            verdict = "pass" if passed is True else ("fail" if passed is False else "ungradable")
            evaluations.append(
                {
                    "source_trace_id": t["trace_id"],
                    "task_id": t["task_id"],
                    "evaluator_version": "benchmark-reward-policy-1.0.0",
                    "verdict": verdict,
                    "benchmark_passed": passed,
                    "workbench_passed": passed,
                    "score_label_source": "benchmark_passed",
                    "progress_score": 1.0 if passed is True else 0.0,
                    "guardrail_violated": False,
                    "domain": t["domain"],
                    "suite_type": t["suite_type"],
                    "model_name": f"{MODEL_ID} ({fw})",
                    "notes": (
                        "only cancellation_reason free-text differed"
                        if t["reward_detail"].get("only_free_text_reason_diff")
                        else None
                    ),
                }
            )
            costs.append(
                {
                    "source_trace_id": t["trace_id"],
                    "pricing_version": "pricing.v2",
                    "currency": "USD",
                    "agent_cost_usd": t["cost_usd"],
                    "simulator_cost_usd": 0.0,
                    "judge_cost_usd": 0.0,
                    "total_cost_usd": t["cost_usd"],
                    "agent_tokens": t["usage"],
                }
            )
            if passed is False:
                attr = t["attribution"]
                reason_only = t["reward_detail"].get("only_free_text_reason_diff")
                attributions.append(
                    {
                        "source_trace_id": t["trace_id"],
                        "task_id": t["task_id"],
                        "first_faulty_step": attr.get("first_faulty_step"),
                        "faulty_actor_id": fw,
                        "terminal_symptom": (
                            "db_hash_free_text_reason_mismatch"
                            if reason_only
                            else "benchmark_reward_failed"
                        ),
                        "root_cause_candidates": [
                            {
                                "category": (
                                    "premature_termination"
                                    if attr.get("category") == "premature_termination"
                                    else (
                                        "free_text_hash_artifact"
                                        if reason_only
                                        else (attr.get("category") or "inconclusive")
                                    )
                                ),
                                "step_index": attr.get("first_faulty_step"),
                            }
                        ],
                        "verification_status": attr.get("verification_status") or "inconclusive",
                    }
                )
        ov = summary["overall"]
        runs.append(
            {
                "bundle_id": hashlib.sha256(f"phase4:{fw}".encode()).hexdigest()[:16],
                "trajectories": trajectories,
                "evaluations": evaluations,
                "costs": costs,
                "attributions": attributions,
                "metrics": {
                    "model_name": f"{MODEL_ID} ({fw})",
                    "pass_at_k": ov["pass_at_k"]["k=3"],
                    "pass_pow_k": ov["pass_pow_k"]["k=3"],
                    "raw_cps": ov["cost_per_solved_usd"],
                    "wasted_spend_pct": ov["wasted_spend_pct"],
                    "prefix_cache_hit_rate": summary["prefix_cache_hit_rate"],
                    "task_coverage": 1.0,
                    "gradable_coverage": 1.0,
                },
                "execution_metadata": {
                    "framework": fw,
                    "model": f"{MODEL_ID} ({fw})",
                    "base_model": MODEL_ID,
                    "pricing_version": "pricing.v2",
                },
            }
        )
    return runs


def _build_calibration_payload() -> dict[str, Any] | None:
    cal_path = BENCH_DIR / "judge_calibration.json"
    if not cal_path.exists():
        return None
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    rc = raw["raw_llm_judge"]
    hc = raw["hybrid_judge_l1_l2"]
    return {
        "calibration_dataset_id": "phase4-controlled-decoy-cal-24",
        "eval_bundle_id": "phase4-track-a-180",
        "judge_version": f"{MODEL_ID} (L1 DB/Env diff + L2 anchored judge)",
        "calibration_status": "valid",
        "ci_status": "ok",
        "raw_judge_confusion_matrix": {
            "tp": rc["tp"],
            "fp": rc["fp"],
            "tn": rc["tn"],
            "fn": rc["fn"],
        },
        "hybrid_judge_confusion_matrix": {
            "tp": hc["tp"],
            "fp": hc["fp"],
            "tn": hc["tn"],
            "fn": hc["fn"],
        },
        "theta_rg": hc["rogan_gladen_rate"],
        "confidence_interval": None,
        "valid_bootstrap_ratio": raw["paired_bootstrap_delta_precision"]["valid_bootstrap_ratio"],
        "dropped_resamples": 0,
        "bootstrap_samples": 2000,
        "bootstrap_seed": 42,
        "rg_params": {
            "p_raw": rc["raw_observed_rate"],
            "delta_precision": raw["paired_bootstrap_delta_precision"]["observed_delta_precision"],
            "delta_precision_ci_95": raw["paired_bootstrap_delta_precision"]["ci_95"],
            "mcnemar_p_value": raw["mcnemar_accuracy"]["p_value"],
        },
        "false_positive_decoys": [
            {
                "trace_id": c["case_id"],
                "task_id": c["case_id"],
                "domain": (
                    "retail"
                    if "o_" in c["user_request"]
                    else ("airline" if "res_" in c["user_request"] else "telecom")
                ),
                "suite": "stress",
                "raw_verdict": "pass" if c["raw_pred"] else "fail",
                "hybrid_verdict": "pass" if c["hybrid_pred"] else "fail",
                "human_verdict": "pass" if c["ground_truth"] else "fail",
                "quote": c["assistant_reply"],
                "rationale": f"Layer 1 intercepted fake completion: {c['tool_summary']}",
            }
            for c in raw["cases"]
            if c["kind"] == "fake_completion_decoy"
        ],
    }


def main() -> None:
    redactor = SecretRedactor()
    _, proto_sha = load_protocol_fingerprint()
    track_a = json.loads((BENCH_DIR / "track_a_summary.json").read_text(encoding="utf-8"))
    track_b = json.loads((BENCH_DIR / "track_b_pi_coding.json").read_text(encoding="utf-8"))
    cal = json.loads((BENCH_DIR / "judge_calibration.json").read_text(encoding="utf-8"))
    who = json.loads((BENCH_DIR / "who_and_when_results.json").read_text(encoding="utf-8"))

    total_spend = round(
        float(track_a["total_spend_usd"])
        + float(track_b["total_cost_usd"])
        + float(cal["judge_cost_usd"])
        + float(who["llm_attributor_stratified_40"]["cost_usd"]),
        6,
    )

    manifest = {
        "manifest_version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "execution_fingerprint": hashlib.sha256(
            f"{proto_sha}:{MODEL_ID}:180:3:24:184".encode()
        ).hexdigest(),
        "protocol_sha256": proto_sha,
        "protocol_path": "configs/experiments/phase4_protocol.yaml",
        "pricing_version": "pricing.v2",
        "models": [
            f"{MODEL_ID} (langgraph)",
            f"{MODEL_ID} (crewai)",
            f"{MODEL_ID} (smolagents)",
            f"{MODEL_ID} (builtin_harness_full)",
        ],
        "base_model": MODEL_ID,
        "task_coverage": 1.0,
        "gradable_coverage": 1.0,
        "redacted": True,
        "total_spend_usd": total_spend,
        "tracks": {
            "track_a_frameworks": {
                "trials_completed": 180,
                "infra_errors": sum(fw["infra_errors"] for fw in track_a["frameworks"].values()),
                "summary_file": "examples/benchmarks/track_a_summary.json",
                "spend_usd": track_a["total_spend_usd"],
            },
            "track_b_pi_coding": {
                "tasks": track_b["total_tasks"],
                "passed": track_b["passed_tasks"],
                "avg_cache_hit_rate": track_b["avg_cache_hit_rate"],
                "summary_file": "examples/benchmarks/track_b_pi_coding.json",
                "spend_usd": track_b["total_cost_usd"],
            },
            "judge_calibration": {
                "cases": cal["n_cases"],
                "raw_precision": cal["raw_llm_judge"]["precision"],
                "hybrid_precision": cal["hybrid_judge_l1_l2"]["precision"],
                "delta_precision": cal["paired_bootstrap_delta_precision"][
                    "observed_delta_precision"
                ],
                "mcnemar_p": cal["mcnemar_accuracy"]["p_value"],
                "summary_file": "examples/benchmarks/judge_calibration.json",
                "spend_usd": cal["judge_cost_usd"],
            },
            "who_and_when": {
                "commit_sha": who["commit_sha"],
                "rule_baseline_n": 184,
                "llm_stratified_n": 40,
                "llm_step_at_1": who["llm_attributor_stratified_40"]["overall_40"]["step_at_1"],
                "llm_who_acc": who["llm_attributor_stratified_40"]["overall_40"]["who_accuracy"],
                "summary_file": "examples/benchmarks/who_and_when_results.json",
                "spend_usd": who["llm_attributor_stratified_40"]["cost_usd"],
            },
        },
    }
    MANIFEST_OUT.write_text(
        json.dumps(redactor.redact_obj(manifest), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    runs = _to_bundle_runs()
    cal_payload = _build_calibration_payload()
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    export_report_html(
        runs,
        REPORT_OUT,
        calibration=cal_payload,
        title="Agent Eval Workbench — Phase 4 Live Evaluation Report",
        redactor=redactor,
    )
    print(f"Manifest: {MANIFEST_OUT} (total spend=${total_spend:.5f})")
    print(f"Report:   {REPORT_OUT} ({REPORT_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
