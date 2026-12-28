"""Phase 3 Fix Batch 1 regression tests for bundle export, ingest, and UI (T-016)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench.analysis.bundles import expand_document_for_report
from agent_eval_workbench.bundle import (
    ReportPayloadBuilder,
    export_report_dir,
    export_report_html,
)
from agent_eval_workbench.schemas import EvalBundle, TrajectoryIR
from agent_eval_workbench.security import REDACTED_TOKEN

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERVIEW_VIEW = REPO_ROOT / "ui" / "src" / "views" / "OverviewView.vue"
OPAQUE_MARKER = "SYNTH_OPAQUE_MARKER"
PLACEHOLDER = "__AGENTEVAL_PAYLOAD__"


def _trace_dict(
    *,
    trace_id: str = "0123456789abcdef0123456789abcdef",
    task_id: str = "task-1",
    trial_index: int = 0,
    model: str = "model-a",
    domain: str = "retail",
    suite: str = "base",
    status: str = "completed",
    content: str = "hello",
    replay_mode: Any = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": trace_id,
        "replay_mode": replay_mode,
        "task_id": task_id,
        "trial_index": trial_index,
        "benchmark": "tau2-bench",
        "domain": domain,
        "suite": suite,
        "model": model,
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
                "content": content,
                "tool_calls": [
                    {
                        "call_id": "call-1",
                        "tool_name": "lookup",
                        "arguments": {},
                        "function": {
                            "name": "lookup",
                            "arguments": json.dumps({"api_key": OPAQUE_MARKER, "query": "hello"}),
                        },
                    }
                ],
            }
        ],
    }


def _minimal_trace(*, trace_id: str, task_id: str, model: str) -> TrajectoryIR:
    return TrajectoryIR.model_validate(
        {
            "schema_version": "1.2.0",
            "trace_id": trace_id,
            "task_id": task_id,
            "benchmark": "tau2-bench",
            "domain": "retail",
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
                    "content": "hello",
                }
            ],
            "status": "completed",
        }
    )


class _ScriptCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._capturing = False
        self._chunks: list[str] = []
        self.script_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "script":
            return
        self.script_count += 1
        attributes = dict(attrs)
        if attributes.get("id") == "agenteval-data":
            self._capturing = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._capturing = False

    def handle_data(self, data: str) -> None:
        if self._capturing:
            self._chunks.append(data)

    @property
    def payload_text(self) -> str:
        return "".join(self._chunks)


def test_exporter_escapes_all_less_than_markers_for_html_parser(tmp_path: Path) -> None:
    payload_marker = "<!--<script>alert(1)</script>"
    runs = [
        {
            "suite": "base",
            "trajectory": _trace_dict(content=payload_marker),
            "evaluation": {
                "source_trace_id": "0123456789abcdef0123456789abcdef",
                "evaluator_version": "eval-v1",
                "verdict": "pass",
            },
        }
    ]
    output = export_report_html(runs, tmp_path / "report.html")
    html = output.read_text(encoding="utf-8")
    raw_match = re.search(
        r'<script id="agenteval-data" type="application/json">(.*?)</script>', html, re.S
    )
    assert raw_match is not None
    raw_payload = raw_match.group(1)
    assert "<" not in raw_payload
    assert "<!--<script>" not in html
    assert "\\u003c!--\\u003cscript>" in raw_payload
    collector = _ScriptCollector()
    collector.feed(html)
    parsed = json.loads(collector.payload_text)
    assert payload_marker in parsed["trajectories"][0]["steps"][0]["content"]
    assert collector.script_count == 2
    assert PLACEHOLDER not in html


def test_export_report_dir_redacts_opaque_secret_in_function_arguments(tmp_path: Path) -> None:
    runs = [
        {
            "suite": "base",
            "trajectory": _trace_dict(),
            "evaluation": {
                "source_trace_id": "0123456789abcdef0123456789abcdef",
                "evaluator_version": "eval-v1",
            },
        }
    ]
    out_dir = export_report_dir(runs, tmp_path / "exported")
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    payload_text = (out_dir / "payload.json").read_text(encoding="utf-8")
    assert OPAQUE_MARKER not in html
    assert OPAQUE_MARKER not in payload_text
    payload = json.loads(payload_text)
    function = payload["trajectories"][0]["steps"][0]["tool_calls"][0]["function"]
    arguments = json.loads(function["arguments"])
    assert arguments["api_key"] == REDACTED_TOKEN
    assert arguments["query"] == "hello"
    assert REDACTED_TOKEN in payload_text


def test_raw_eval_bundle_dict_expands_derived_records_like_cli() -> None:
    trace_id = "0123456789abcdef0123456789abcdef"
    trace = _trace_dict(trace_id=trace_id, suite="stress", replay_mode=None)
    raw_bundle: dict[str, Any] = {
        "trajectories": [trace],
        "execution_metadata": {
            "suite": "stress",
            "derived": {
                "evaluations": [
                    {
                        "source_trace_id": trace_id,
                        "evaluator_version": "eval-v1",
                        "verdict": "pass",
                        "progress_score": 0.8,
                        "efficiency_score": 0.4,
                    }
                ],
                "costs": [
                    {
                        "source_trace_id": trace_id,
                        "pricing_version": "pricing-1",
                        "raw_cps": 0.12,
                        "calibrated_est_cps": 0.18,
                        "wasted_spend_pct": 5.0,
                        "cost_per_run": 0.03,
                    }
                ],
                "attributions": [
                    {
                        "source_trace_id": trace_id,
                        "first_faulty_step": 0,
                        "faulty_actor_id": "agent-1",
                        "terminal_symptom": "wrong_state",
                        "verification_status": "rule_supported",
                        "root_cause_candidates": [
                            {
                                "category": "invalid_tool_invocation",
                                "step_index": 0,
                                "confidence": 0.9,
                            }
                        ],
                    }
                ],
            },
        },
    }
    direct_builder = ReportPayloadBuilder(title="Bundle")
    direct_builder.add_runs(raw_bundle)
    direct = direct_builder.build()

    cli_builder = ReportPayloadBuilder(title="Bundle")
    for part in expand_document_for_report(raw_bundle):
        cli_builder.add_runs(part)
    cli = cli_builder.build()

    assert direct["replays"] == cli["replays"] == []
    assert direct["metrics"] == cli["metrics"]
    assert direct["attribution"] == cli["attribution"]
    trace_row = direct["trajectories"][0]
    assert trace_row["replay_mode"] is None
    assert trace_row["suite"] == "stress"
    assert trace_row["evaluation"]["verdict"] == "pass"
    assert trace_row["cost"]["raw_cps"] == 0.12
    assert trace_row["root_cause_category"] == "invalid_tool_invocation"
    assert len(direct["trajectories"]) == 1
    assert trace_row == cli["trajectories"][0]


def test_eval_bundle_model_expands_execution_metadata_derived_records() -> None:
    trace_id = "abcdef0123456789abcdef0123456789"
    trace = _minimal_trace(trace_id=trace_id, task_id="bundle-task", model="model-bundle")
    bundle = EvalBundle(
        trajectories=[trace],
        execution_metadata={
            "suite": "stress",
            "derived": {
                "evaluations": [
                    {
                        "source_trace_id": trace_id,
                        "evaluator_version": "eval-v1",
                        "verdict": "fail",
                        "progress_score": 0.5,
                    }
                ]
            },
        },
    )
    payload = ReportPayloadBuilder().add_runs(bundle).build()
    row = payload["trajectories"][0]
    assert row["suite"] == "stress"
    assert row["model"] == "model-bundle"
    assert row["replay_mode"] is None
    assert row["evaluation"]["verdict"] == "fail"
    metric = payload["metrics"][0]
    assert metric["progress_score"] == 0.5


def test_stability_curve_uses_exact_combinatorics_and_nulls_uncomputable_orders() -> None:
    trace_a = _trace_dict(
        trace_id="a" * 32, task_id="task-n2", trial_index=0, model="model-curve", suite="base"
    )
    trace_b = _trace_dict(
        trace_id="b" * 32, task_id="task-n2", trial_index=1, model="model-curve", suite="base"
    )
    runs = [
        {
            "suite": "base",
            "trajectory": trace_a,
            "evaluation": {
                "source_trace_id": trace_a["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "fail",
            },
        },
        {
            "suite": "base",
            "trajectory": trace_b,
            "evaluation": {
                "source_trace_id": trace_b["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "pass",
            },
        },
    ]
    payload = ReportPayloadBuilder().add_runs(runs).build()
    row = payload["metrics"][0]
    curve = {point["k"]: point for point in row["stability_curve"]}
    assert sorted(curve) == [1, 2, 3, 4, 5]
    assert curve[1]["pass_at_k"] == pytest.approx(0.5)
    assert curve[1]["pass_pow_k"] == pytest.approx(0.5)
    assert curve[2]["pass_at_k"] == pytest.approx(1.0)
    assert curve[2]["pass_pow_k"] == pytest.approx(0.0)
    for k in (3, 4, 5):
        assert curve[k]["pass_at_k"] is None
        assert curve[k]["pass_pow_k"] is None
    assert curve not in (None, [])


def test_efficiency_score_is_order_independent_arithmetic_mean() -> None:
    efficiencies = [0.1, 0.2, 0.6]
    runs = [
        {
            "suite": "base",
            "trajectory": _trace_dict(
                trace_id=f"{index + 1:032x}",
                task_id=f"task-eff-{index}",
                trial_index=index,
                model="model-eff",
            ),
            "evaluation": {
                "source_trace_id": f"{index + 1:032x}",
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "efficiency_score": efficiency,
            },
        }
        for index, efficiency in enumerate(efficiencies)
    ]
    forward = ReportPayloadBuilder().add_runs(runs).build()["metrics"][0]
    reversed_row = ReportPayloadBuilder().add_runs(list(reversed(runs))).build()["metrics"][0]
    assert forward["efficiency_score"] == pytest.approx(0.3)
    assert reversed_row["efficiency_score"] == pytest.approx(0.3)
    assert forward["efficiency_score"] == reversed_row["efficiency_score"]


def test_overview_view_uses_backend_curve_without_browser_extrapolation() -> None:
    source = OVERVIEW_VIEW.read_text(encoding="utf-8")
    assert "Math.pow" not in source
    assert "Math.pow(1 - base" not in source
    assert "stability_curve" in source


def test_export_report_html_allows_placeholder_literal_inside_trace_content(
    tmp_path: Path,
) -> None:
    trace = _trace_dict()
    trace["steps"][0]["content"] = f"Reading exporter template with {PLACEHOLDER} literal."
    out_file = export_report_html([{"trajectory": trace}], tmp_path / "self_ref.html")
    html = out_file.read_text(encoding="utf-8")
    assert PLACEHOLDER in html
    assert html.count(PLACEHOLDER) == 1
