"""T-016 tests: Vue single-file report template and pure-Python bundle exporter."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from agent_eval_workbench.bundle import (
    ReportPayloadBuilder,
    export_report_dir,
    export_report_html,
)
from agent_eval_workbench.schemas import (
    AttributionResult,
    CalibrationResult,
    CostResult,
    EvalBundle,
    EvaluationResult,
    MetricsResult,
    ReplayRun,
    TrajectoryIR,
)
from agent_eval_workbench.security import REDACTED_TOKEN

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "src" / "agent_eval_workbench" / "_web_assets" / "report_template.html"
TOKENS_CSS = REPO_ROOT / "ui" / "src" / "styles" / "tokens.css"
UI_SRC = REPO_ROOT / "ui" / "src"
PLACEHOLDER = "__AGENTEVAL_PAYLOAD__"


def _fake_sk() -> str:
    return "s" + "k-" + "TESTONLY1234567890abcdef"


def _fake_bearer() -> str:
    return "Bearer " + "TESTONLYBEARER1234567890"


EVIL = "</script><script>alert(1)</script>"


def _base_trace_dict(
    *,
    trace_id: str = "0123456789abcdef0123456789abcdef",
    task_id: str = "task-base-1",
    domain: str = "retail",
    model: str = "model-a",
    suite: str = "base",
    status: str = "completed",
    content: str | None = None,
) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "task_id": task_id,
        "benchmark": "tau2-bench",
        "domain": domain,
        "suite": suite,
        "model": model,
        "trial_index": 0,
        "seed": 7,
        "status": status,
        "execution_fingerprint": "fingerprint-1",
        "agent_meta": {
            "adapter_type": "harness",
            "agent_id": "agent-1",
            "model_name": model,
        },
        "capabilities": {
            "has_environment_state": False,
            "has_step_checkpoints": False,
            "has_token_usage": False,
            "has_cost_ledger": False,
            "supports_replay": False,
            "supports_actor_attribution": True,
        },
        "steps": [
            {
                "step_index": 0,
                "span_id": "span-step-0000000",
                "actor_type": "agent",
                "actor_id": "agent-1",
                "role": "assistant",
                "content": content or f"call with {_fake_sk()} and {_fake_bearer()}",
                "tool_calls": [
                    {
                        "call_id": "call-1",
                        "tool_name": "lookup_order",
                        "arguments": {"query": EVIL},
                    }
                ],
                "tool_outputs": [
                    {
                        "call_id": "call-1",
                        "tool_name": "lookup_order",
                        "status": "ok",
                        "output": {"leak": _fake_sk(), "markup": EVIL},
                    }
                ],
                "duration_ms": 120,
                "tokens": {"input_tokens": 100, "output_tokens": 40},
                "pre_state_snapshot": {"snapshot_id": "s0", "summary": {"orders": 1}},
                "post_state_snapshot": {"snapshot_id": "s1", "summary": {"orders": 2}},
            },
            {
                "step_index": 1,
                "span_id": "span-step-0000001",
                "actor_type": "tool_env",
                "actor_id": "env",
                "role": "tool",
                "content": "terminal failure",
                "duration_ms": 30,
                "error": {
                    "category": "tool_execution_error",
                    "code": "commit_failed",
                    "message": "state diverged",
                },
            },
        ],
        "milestone_dag": {
            "nodes": [
                {"id": "m1", "label": "Lookup", "status": "pass", "step_index": 0},
                {"id": "m2", "label": "Commit", "status": "fail", "step_index": 1},
            ],
            "status": "fail",
        },
    }


def _sample_runs() -> list[dict[str, Any]]:
    base_trace = _base_trace_dict()
    stress_trace = _base_trace_dict(
        trace_id="fedcba9876543210fedcba9876543210",
        task_id="task-stress-1",
        domain="airline",
        model="model-b",
        suite="stress",
        status="simulator_fault",
    )
    return [
        {
            "suite": "base",
            "trajectory": base_trace,
            "evaluation": {
                "source_trace_id": base_trace["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "fail",
                "progress_score": 0.5,
                "efficiency_score": 0.25,
                "terminal_state_diff": {"orders": {"before": 1, "after": 0}},
            },
            "cost": {
                "source_trace_id": base_trace["trace_id"],
                "pricing_version": "pricing-1",
                "execution_cost_usd": 0.02,
                "raw_cps": 0.03,
                "calibrated_est_cps": 0.04,
                "wasted_spend_pct": 25.0,
                "cost_per_run": 0.02,
            },
            "attribution": {
                "source_trace_id": base_trace["trace_id"],
                "first_faulty_step": 1,
                "faulty_actor_id": "env",
                "terminal_symptom": "wrong_state",
                "verification_status": "rule_supported",
                "root_cause_candidates": [
                    {
                        "category": "invalid_tool_invocation",
                        "step_index": 1,
                        "faulty_actor_id": "env",
                        "confidence": 0.8,
                    }
                ],
            },
        },
        {
            "suite": "stress",
            "trajectory": stress_trace,
            "evaluation": {
                "source_trace_id": stress_trace["trace_id"],
                "evaluator_version": "eval-v2",
                "verdict": "ungradable",
                "ungradable_reason": "simulator_fault",
            },
            "attribution": {
                "source_trace_id": stress_trace["trace_id"],
                "first_faulty_step": 0,
                "faulty_actor_id": "env",
                "terminal_symptom": "tool_timeout",
                "verification_status": "inconclusive",
                "root_cause_candidates": [
                    {"category": "simulator_or_system_failure", "step_index": 0}
                ],
            },
        },
    ]


def _sample_calibration() -> dict[str, Any]:
    return {
        "calibration_dataset_id": "cal-dataset-1",
        "eval_bundle_id": "bundle-1",
        "judge_version": "judge-v1",
        "calibration_status": "calibrated",
        "ci_status": "valid",
        "raw_judge_confusion_matrix": {"tp": 35, "fp": 14, "tn": 36, "fn": 10},
        "hybrid_judge_confusion_matrix": {"tp": 41, "fp": 6, "tn": 44, "fn": 4},
        "confusion_matrix": {"tp": 40, "fp": 8, "tn": 42, "fn": 5},
        "rg_params": {"p_raw": 0.52},
        "theta_rg": 0.56,
        "ci_lower": 0.45,
        "ci_upper": 0.67,
        "valid_bootstrap_ratio": 0.96,
        "dropped_resamples": 80,
        "bootstrap_samples": 2000,
        "bootstrap_seed": 20261221,
        "false_positive_decoys": [
            {
                "trace_id": "0123456789abcdef0123456789abcdef",
                "task_id": "task-base-1",
                "domain": "retail",
                "model": "model-a",
                "suite": "base",
                "judge_verdict": "pass",
                "human_verdict": "fail",
                "step_index": 1,
                "quote": f"decoy leaked {_fake_sk()}",
                "rationale": "judge missed state divergence",
            }
        ],
    }


def _sample_who_and_when() -> dict[str, Any]:
    return {
        "algorithm_generated": {
            "column": "Algorithm-Generated",
            "sample_count": 10,
            "inconclusive_count": 1,
            "who_accuracy": 0.6,
            "step_at_1": 0.4,
            "step_at_3": 0.7,
            "step_pm_1": 0.5,
            "inconclusive_rate": 0.1,
        },
        "hand_crafted": {
            "column": "Hand-Crafted",
            "sample_count": 20,
            "inconclusive_count": 2,
            "who_accuracy": 0.5,
            "step_at_1": 0.35,
            "step_at_3": 0.65,
            "step_pm_1": 0.4,
            "inconclusive_rate": 0.1,
        },
        "overall": {
            "column": "Overall",
            "sample_count": 30,
            "inconclusive_count": 3,
            "who_accuracy": 0.533,
            "step_at_1": 0.367,
            "step_at_3": 0.667,
            "step_pm_1": 0.433,
            "inconclusive_rate": 0.1,
        },
    }


def _sample_replay() -> dict[str, Any]:
    return {
        "source_trace_id": "0123456789abcdef0123456789abcdef",
        "replay_trace_id": "abcdef0123456789abcdef0123456789",
        "replay_mode": "counterfactual_replay",
        "from_step": 1,
        "patch": {"inject_hint": "verify before commit"},
        "outcome": "improved",
        "control_success_rate": 0.2,
        "treatment_success_rate": 0.8,
        "delta_success_rate": 0.6,
        "control_runs": [
            {
                "trial_index": 0,
                "seed": 7,
                "passed": False,
                "terminal_status": "completed",
                "replay_trajectory": {
                    "steps": [
                        {
                            "step_index": 0,
                            "actor_id": "agent-1",
                            "role": "assistant",
                            "content": "control step",
                        }
                    ]
                },
            }
        ],
        "treatment_runs": [
            {
                "trial_index": 0,
                "seed": 7,
                "passed": True,
                "terminal_status": "completed",
                "replay_trajectory": {
                    "steps": [
                        {
                            "step_index": 0,
                            "actor_id": "agent-1",
                            "role": "assistant",
                            "content": "treatment step with hint",
                        }
                    ]
                },
            }
        ],
    }


def _extract_payload(html: str) -> tuple[str, dict[str, Any]]:
    match = re.search(
        r'<script id="agenteval-data" type="application/json">(.*?)</script>', html, re.S
    )
    assert match is not None, "injected payload script tag missing"
    raw = match.group(1)
    return raw, json.loads(raw)


def _walk_keys(value: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(str(key))
            keys.extend(_walk_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.extend(_walk_keys(item))
    return keys


def _assert_no_flag() -> None:
    raise AssertionError("subprocess/node invocation is forbidden in exporter")


def _minimal_trace(
    *,
    trace_id: str,
    task_id: str,
    model: str,
    domain: str,
    content: str = "hello",
) -> TrajectoryIR:
    return TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": trace_id,
            "task_id": task_id,
            "benchmark": "tau2-bench",
            "domain": domain,
            "trial_index": 0,
            "seed": 3,
            "capabilities": {
                "has_environment_state": False,
                "has_step_checkpoints": False,
                "has_token_usage": False,
                "has_cost_ledger": False,
                "supports_replay": False,
                "supports_actor_attribution": True,
            },
            "agent_meta": {
                "adapter_type": "reference",
                "agent_id": "agent-a",
                "model_name": model,
            },
            "steps": [
                {
                    "step_index": 0,
                    "span_id": "span-0000000000001",
                    "actor_type": "agent",
                    "actor_id": "agent-a",
                    "role": "assistant",
                    "content": content,
                }
            ],
            "status": "completed",
        }
    )


def test_report_template_exists_has_placeholder_and_no_external_cdn() -> None:
    assert TEMPLATE_PATH.is_file()
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert PLACEHOLDER in html
    assert html.count(PLACEHOLDER) == 1
    assert re.search(
        r'<script\s+id="agenteval-data"\s+type="application/json">\s*'
        + re.escape(PLACEHOLDER)
        + r"\s*</script>",
        html,
    )
    assert not re.search(
        r"<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=\s*['\"]https?://", html, re.I
    )
    assert not re.search(r"<(?:script|link|img)\b[^>]*https?://", html, re.I)
    assert '<script type="module" crossorigin>' in html
    assert "http://" not in html.lower().replace("http://www.w3.org", "")


def test_tokens_css_seed_188_and_anti_ai_slop_guardrails() -> None:
    tokens = TOKENS_CSS.read_text(encoding="utf-8")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    light_tokens = [
        "--bg: oklch(1.000 0.000 0);",
        "--surface-subtle: oklch(0.972 0.004 250.0);",
        "--surface-raised: oklch(0.988 0.002 250.0);",
        "--border-hairline: oklch(0.895 0.008 250.0);",
        "--border-strong: oklch(0.790 0.014 250.0);",
        "--ink: oklch(0.195 0.018 250.0);",
        "--ink-secondary: oklch(0.400 0.020 250.0);",
        "--ink-muted: oklch(0.485 0.016 250.0);",
        "--primary: oklch(0.420 0.125 250.0);",
        "--primary-ink-on-fill: oklch(1.000 0.000 0);",
        "--primary-tint: oklch(0.945 0.024 250.0);",
        "--accent: oklch(0.540 0.145 225.0);",
        "--status-pass: oklch(0.470 0.135 152.0);",
        "--status-pass-tint: oklch(0.950 0.030 152.0);",
        "--status-fail: oklch(0.500 0.185 25.0);",
        "--status-fail-tint: oklch(0.952 0.032 25.0);",
        "--status-warn: oklch(0.560 0.145 72.0);",
        "--status-warn-tint: oklch(0.958 0.035 72.0);",
        "--status-infra: oklch(0.480 0.095 290.0);",
        "--status-infra-tint: oklch(0.952 0.024 290.0);",
    ]
    dark_tokens = [
        "--bg: oklch(0.095 0.000 0);",
        "--surface-subtle: oklch(0.135 0.004 250.0);",
        "--surface-raised: oklch(0.165 0.006 250.0);",
        "--border-hairline: oklch(0.240 0.008 250.0);",
        "--border-strong: oklch(0.340 0.014 250.0);",
        "--ink: oklch(0.945 0.006 250.0);",
        "--ink-secondary: oklch(0.780 0.012 250.0);",
        "--ink-muted: oklch(0.670 0.012 250.0);",
        "--primary: oklch(0.640 0.140 250.0);",
        "--primary-ink-on-fill: oklch(0.095 0.000 0);",
        "--primary-tint: oklch(0.210 0.045 250.0);",
    ]
    for entry in light_tokens + dark_tokens:
        assert entry in tokens, f"missing seed-188 token: {entry}"
    assert '[data-theme="dark"]' in tokens
    assert '[data-theme="dark"]' in template
    assert "oklch(0.420 0.125 250.0)" in template
    assert "oklch(0.640 0.140 250.0)" in template

    css_sources = [tokens, template]
    for source in css_sources:
        assert not re.search(r"#[0-9a-fA-F]{6}\b", source), "hex color found"
        assert not re.search(r"background-clip\s*:\s*text", source, re.I)
        assert not re.search(r"-webkit-background-clip\s*:\s*text", source, re.I)
        assert not re.search(
            r"border-(?:left|right)(?:-width)?\s*:\s*(?:[2-9]|[1-9]\d+)px", source, re.I
        )
        assert not re.search(r"box-shadow\s*:[^;}]*(?:1[6-9]|[2-9]\d)\d*px", source, re.I), (
            "ghost card shadow found"
        )
        assert re.search(r":focus-visible", source)
        assert re.search(r"prefers-reduced-motion\s*:\s*reduce", source)
        assert "tabular-nums" in source
        assert re.search(r"outline\s*:\s*2px\s+solid\s+var\(--primary\)", source)
        assert re.search(r"outline-offset\s*:\s*2px", source)

    for pattern in ("background-clip", "box-shadow"):
        assert pattern not in tokens
    # Every Vue/TS/CSS source stays free of hex palette literals as well.
    for path in UI_SRC.rglob("*"):
        if path.suffix not in {".css", ".vue", ".ts"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"#[0-9a-fA-F]{6}\b", text), f"hex literal in {path}"
        assert not re.search(r"border-(?:left|right)\s*:\s*(?:[2-9]|[1-9]\d+)px", text)


def test_export_report_html_self_contained_redacted_and_escaped(
    tmp_path: Path, monkeypatch
) -> None:
    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, lambda *a, **k: _assert_no_flag())

    runs = _sample_runs()
    runs[0]["trajectory"]["steps"][0]["content"] += "\u2028marker\u2029line"
    calibration = _sample_calibration()
    output = tmp_path / "report.html"
    result = export_report_html(
        runs + [_sample_who_and_when(), _sample_replay()],
        output,
        calibration=calibration,
        title="T-016 Synthetic Report",
    )
    assert result == output
    assert output.is_file()
    html = output.read_text(encoding="utf-8")
    assert html.lower().startswith("<!doctype html>")
    assert PLACEHOLDER not in html
    assert not re.search(
        r"<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=\s*['\"]https?://", html, re.I
    )
    assert not re.search(r"<(?:script|link|img)\b[^>]*https?://", html, re.I)
    assert '<script type="module" crossorigin>' in html

    raw_script, payload = _extract_payload(html)
    assert "\\u2028" in raw_script and "\\u2029" in raw_script
    assert "\u2028" not in raw_script and "\u2029" not in raw_script
    assert "\\u003c/script>" in raw_script
    assert "<" not in raw_script
    assert EVIL not in html
    assert "</script><script>alert(1)" not in html

    for secret in (_fake_sk(), _fake_bearer()):
        assert secret not in html
        assert secret not in raw_script
        assert secret not in json.dumps(payload, ensure_ascii=False)
    assert REDACTED_TOKEN in json.dumps(payload, ensure_ascii=False)
    trace = payload["trajectories"][0]
    assert REDACTED_TOKEN in trace["steps"][0]["content"]
    assert REDACTED_TOKEN in trace["steps"][0]["tool_outputs"][0]["output"]["leak"]
    assert trace["steps"][0]["tool_outputs"][0]["output"]["markup"] == EVIL
    decoy_quote = payload["calibration"]["records"][0]["false_positive_decoys"][0]["quote"]
    assert REDACTED_TOKEN in decoy_quote
    assert _fake_sk() not in decoy_quote

    assert payload["title"] == "T-016 Synthetic Report"
    assert payload["schema_version"] == "agent-eval-report-v1"
    assert payload["suite_split"]["base"] == 1
    assert payload["suite_split"]["stress"] == 1
    assert {t["suite"] for t in payload["trajectories"]} == {"base", "stress"}
    assert {row["suite"] for row in payload["metrics"]} >= {"base", "stress"}

    # View 1 — overview / comparability / models / metrics.
    assert payload["comparability"]["checks"]
    assert {check["id"] for check in payload["comparability"]["checks"]} >= {
        "cohort_present",
        "suite_split",
        "secret_redaction",
    }
    assert [model["id"] for model in payload["models"]] == ["model-a", "model-b"]
    assert payload["metrics"]
    base_row = next(row for row in payload["metrics"] if row["model"] == "model-a")
    assert base_row["pass_at_1"] == 0.0
    assert base_row["raw_cps"] == 0.03
    assert base_row["rg_calibrated_rate"] == 0.56
    assert base_row["n_trajectories"] == 1

    # View 2 — calibration.
    cal_records = payload["calibration"]["records"]
    assert len(cal_records) == 1
    cal_record = cal_records[0]
    assert cal_record["raw"]["tp"] == 35
    assert cal_record["hybrid"]["tp"] == 41
    assert cal_record["raw"]["precision"] is not None
    assert cal_record["hybrid"]["youden_j"] is not None
    assert cal_record["debiased"]["rg_debiased_prevalence"] == 0.56
    assert cal_record["debiased"]["ci_lower"] == 0.45
    assert cal_record["false_positive_decoys"][0]["judge_verdict"] == "pass"

    # View 3 — attribution + Who&When dual subset.
    attribution = payload["attribution"]
    assert len(attribution["records"]) == 2
    assert attribution["cross_tab"]
    assert {entry["category"] for entry in attribution["cross_tab"]} >= {
        "invalid_tool_invocation",
        "simulator_or_system_failure",
    }
    assert attribution["categories"]
    assert attribution["symptoms"]
    assert trace["first_faulty_step"] == 1
    assert trace["root_cause_category"] == "invalid_tool_invocation"
    who = payload["who_and_when"]
    assert who["available"] is True
    assert who["subsets"]["Algorithm-Generated"]["step_at_1"] == 0.4
    assert who["subsets"]["Hand-Crafted"]["step_at_3"] == 0.65
    assert who["overall"]["who_accuracy"] == 0.533

    # View 4 — trajectories, steps, milestones and counterfactual replays.
    assert len(payload["trajectories"]) == 2
    assert trace["steps"][0]["tool_calls"][0]["arguments"]["query"] == EVIL
    assert trace["milestone_dag"]["status"] == "fail"
    assert trace["steps"][0]["pre_state_snapshot"]["summary"] == {"orders": 1}
    assert trace["state_diff"] == {"orders": {"before": 1, "after": 0}}
    assert payload["replays"]
    replay = payload["replays"][0]
    assert replay["outcome"] == "improved"
    assert replay["control"]["steps"][0]["content"] == "control step"
    assert replay["treatment"]["steps"][0]["content"] == "treatment step with hint"
    assert replay["control_success_rate"] == 0.2
    assert replay["treatment_success_rate"] == 0.8

    leaked_internal = {key for key in _walk_keys(payload) if key.startswith("_")}
    assert leaked_internal == set()


def test_export_report_dir_writes_index_and_redacted_payload(tmp_path: Path) -> None:
    runs = _sample_runs()
    runs[0]["trajectory"]["steps"][0]["content"] += f" {EVIL} {_fake_sk()}"
    out_dir = tmp_path / "exported"
    result = export_report_dir(
        runs + [_sample_who_and_when(), _sample_replay()],
        out_dir,
        calibration=_sample_calibration(),
        title="Dir Export",
    )
    assert result == out_dir
    assert (out_dir / "index.html").is_file()
    assert (out_dir / "payload.json").is_file()
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    payload_text = (out_dir / "payload.json").read_text(encoding="utf-8")
    assert PLACEHOLDER not in html
    assert PLACEHOLDER not in payload_text
    for secret in (_fake_sk(), _fake_bearer()):
        assert secret not in html
        assert secret not in payload_text
    assert EVIL not in html
    assert "\\u003c/script>" in html
    raw_script, html_payload = _extract_payload(html)
    file_payload = json.loads(payload_text)
    assert html_payload == file_payload
    assert file_payload["title"] == "Dir Export"
    assert file_payload["suite_split"] == {"base": 1, "stress": 1}
    assert raw_script.count("\\u003c/script>") >= 1
    assert REDACTED_TOKEN in html_payload["trajectories"][0]["steps"][0]["content"]


def test_export_report_accepts_eval_bundle_derived_models_and_files(
    tmp_path: Path,
) -> None:
    trace = _minimal_trace(
        trace_id="a" * 32,
        task_id="bundle-task",
        model="model-bundle",
        domain="retail",
        content=f"bundle trace {_fake_sk()}",
    )
    bundle = EvalBundle(
        trajectories=[trace],
        execution_metadata={"suite": "stress"},
    )
    calibration = CalibrationResult(
        calibration_dataset_id="cal-model",
        eval_bundle_id=bundle.bundle_id or "bundle",
        judge_version="judge-v2",
        calibration_status="calibrated",
        ci_status="valid",
        raw_judge_confusion_matrix={"tp": 3, "fp": 1, "tn": 5, "fn": 2},
        hybrid_judge_confusion_matrix={"tp": 4, "fp": 1, "tn": 6, "fn": 1},
        confusion_matrix={"tp": 4, "fp": 1, "tn": 6, "fn": 1},
        theta_rg=0.62,
        ci_lower=0.5,
        ci_upper=0.75,
    )
    evaluation = EvaluationResult(
        source_trace_id=trace.trace_id,
        evaluator_version="eval-v1",
        judge_model_id="judge-model-1",
        verdict="pass",
        progress_score=0.75,
    )
    cost = CostResult(
        source_trace_id=trace.trace_id,
        pricing_version="pricing-2",
        raw_cps=0.1,
        calibrated_est_cps=0.2,
        wasted_spend_pct=12.5,
        cost_per_run=0.05,
    )
    attribution = AttributionResult(
        source_trace_id=trace.trace_id,
        attributor_version="attr-v1",
        first_faulty_step=0,
        faulty_actor_id="agent-a",
        terminal_symptom="wrong_answer",
        verification_status="rule_supported",
        root_cause_candidates=[
            {
                "step_index": 0,
                "category": "disobey_task_or_role_spec",
                "confidence": 0.9,
            }
        ],
    )
    metrics = MetricsResult(
        eval_bundle_id=bundle.bundle_id or "bundle",
        cohort_id="cohort-1",
        cohort_mode="fixed_cohort",
        metric_version="metrics-v1",
        k=3,
        pass_at_k=0.5,
        pass_pow_k=0.25,
        cps_status="valid",
        raw_cps=0.1,
        calibrated_est_cps=0.2,
        progress_score=0.75,
    )
    replay = ReplayRun(
        source_trace_id=trace.trace_id,
        replay_trace_id="c" * 32,
        replay_mode="counterfactual_replay",
        replay_from_step=0,
        replay_trajectory=trace,
        passed=True,
        status="completed",
    )
    output = tmp_path / "models.html"
    export_report_html(
        bundle,
        output,
        calibration=calibration,
        title=f"Model export {_fake_sk()}",
    )
    # Direct records are accepted as list items on top of the bundle as well.
    export_report_html(
        [bundle, evaluation, cost, attribution, metrics, replay],
        tmp_path / "records.html",
        calibration=calibration,
    )
    html = (tmp_path / "records.html").read_text(encoding="utf-8")
    _, payload = _extract_payload(html)
    assert payload["trajectories"][0]["suite"] == "stress"
    assert payload["trajectories"][0]["model"] == "model-bundle"
    assert payload["trajectories"][0]["evaluation"]["verdict"] == "pass"
    assert payload["trajectories"][0]["cost"]["pricing_version"] == "pricing-2"
    assert payload["trajectories"][0]["root_cause_category"] == "disobey_task_or_role_spec"
    assert payload["calibration"]["records"][0]["judge_version"] == "judge-v2"
    assert payload["replays"]
    assert payload["replays"][0]["replay_trace_id"] == "c" * 32
    assert payload["replays"][0]["treatment"]["steps"]
    assert any(row["progress_score"] == 0.75 for row in payload["metrics"])
    bundle_html = output.read_text(encoding="utf-8")
    _, bundle_payload = _extract_payload(bundle_html)
    assert f"Model export {_fake_sk()}" not in bundle_html
    assert REDACTED_TOKEN in bundle_payload["title"]
    assert REDACTED_TOKEN in bundle_payload["trajectories"][0]["steps"][0]["content"]

    # File path inputs (.eval.json / .json).
    runs_payload = [
        {
            "suite": "base",
            "trajectory": _base_trace_dict(content=f"file path {_fake_sk()}"),
            "evaluation": {
                "source_trace_id": "0123456789abcdef0123456789abcdef",
                "evaluator_version": "eval-v1",
                "verdict": "fail",
            },
        },
        {
            "suite": "stress",
            "trajectory": _base_trace_dict(
                trace_id="fedcba9876543210fedcba9876543210",
                task_id="task-stress-1",
                suite="stress",
                model="model-b",
            ),
        },
    ]
    eval_file = tmp_path / "bundle.eval.json"
    eval_file.write_text(json.dumps({"runs": runs_payload}), encoding="utf-8")
    plain_file = tmp_path / "bundle.json"
    plain_file.write_text(json.dumps(runs_payload), encoding="utf-8")
    for source in (eval_file, plain_file):
        target = tmp_path / f"{source.stem}-path.html"
        export_report_html(source, target)
        html = target.read_text(encoding="utf-8")
        _, payload = _extract_payload(html)
        assert payload["suite_split"] == {"base": 1, "stress": 1}
        assert _fake_sk() not in html
        assert REDACTED_TOKEN in payload["trajectories"][0]["steps"][0]["content"]
    builder = ReportPayloadBuilder(title="Builder direct")
    builder.add_runs(bundle)
    built = builder.build()
    assert built["title"] == "Builder direct"
    assert built["suite_split"]["stress"] == 1
