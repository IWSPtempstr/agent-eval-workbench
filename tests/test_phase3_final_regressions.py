"""Phase 3 final fix-batch regression tests for the five Codex blockers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import agent_eval_workbench.cli_run as cli_run
from agent_eval_workbench.adapters import (
    StepRequest,
    SubprocessHttpAdapter,
    SubprocessStdioAdapter,
)
from agent_eval_workbench.bundle import ReportPayloadBuilder
from agent_eval_workbench.cli import app
from agent_eval_workbench.cli_bundles import extract_bundle_data, summarize_bundle
from agent_eval_workbench.cli_common import CassetteMismatchCliError
from agent_eval_workbench.cli_run import execute_run
from agent_eval_workbench.cli_run_exec import run_external_adapter_trial
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

REPO_ROOT = Path(__file__).resolve().parents[1]
CASSETTE_DIR = REPO_ROOT / "examples" / "ci_regression_cassette"
RETAIL_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "tau2_retail_sample.json"
runner = CliRunner()

_CAPABILITIES = {
    "has_environment_state": False,
    "has_step_checkpoints": False,
    "has_token_usage": False,
    "has_cost_ledger": False,
    "supports_replay": False,
    "supports_actor_attribution": True,
}


def _invoke(args: list[str]) -> Any:
    return runner.invoke(app, args)


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _trajectory_doc(
    trace_id: str,
    task_id: str,
    trial_index: int = 0,
    *,
    model: str = "model-a",
) -> dict[str, Any]:
    return {
        "schema_version": "1.2.0",
        "trace_id": trace_id,
        "task_id": task_id,
        "benchmark": "custom",
        "domain": "retail",
        "trial_index": trial_index,
        "seed": 1,
        "capabilities": dict(_CAPABILITIES),
        "agent_meta": {"adapter_type": "reference", "agent_id": "a", "model_name": model},
        "steps": [
            {
                "step_index": 0,
                "span_id": "span-00000001",
                "actor_type": "agent",
                "actor_id": "a",
                "role": "assistant",
                "content": "ok",
            }
        ],
        "status": "completed",
    }


def _cost_bundle(*, include_costs: bool) -> dict[str, Any]:
    trajectories: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    for task_index in range(3):
        task_id = f"task-{task_index}"
        for trial_index in range(3):
            trace_id = f"{task_id}-t{trial_index}-" + "0" * 16
            trajectories.append(_trajectory_doc(trace_id, task_id, trial_index))
            evaluations.append(
                {
                    "source_trace_id": trace_id,
                    "evaluator_version": "eval-v1",
                    "verdict": "pass",
                    "benchmark_passed": True,
                    "workbench_passed": True,
                }
            )
            if include_costs:
                costs.append(
                    {
                        "source_trace_id": trace_id,
                        "pricing_version": "pricing-1",
                        "execution_cost_usd": 0.30,
                    }
                )
    document: dict[str, Any] = {
        "trajectories": trajectories,
        "evaluations": evaluations,
        "metrics": [{"k": 3, "raw_cps": 0.001, "cost_per_solved": 0.001}],
    }
    if include_costs:
        document["costs"] = costs
    return document


def test_p0_r1_nested_json_arguments_redacted_for_http_and_stdio() -> None:
    secret = "SYNTH_P0R1_SECRET"
    request = StepRequest.model_validate(
        {
            "task_id": "task-1",
            "step_index": 0,
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-nested-1",
                            "type": "function",
                            "function": {
                                "name": "t",
                                "arguments": json.dumps({"api_key": secret}),
                            },
                        }
                    ],
                }
            ],
            "tools": [],
        }
    )
    seen_http: list[str] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        seen_http.append(http_request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"type": "step_response", "content": "ok", "tool_calls": []},
        )

    http_adapter = SubprocessHttpAdapter(
        "http://agent.test",
        transport=httpx.MockTransport(handler),
        timeout_s=2.0,
        redactor=SecretRedactor(),
    )
    try:
        http_response = http_adapter.step(request)
    finally:
        http_adapter.close()
    assert http_response.content == "ok"
    assert secret not in seen_http[0]
    assert REDACTED_TOKEN in seen_http[0]

    child_code = (
        "import json, sys\n"
        "line = sys.stdin.readline()\n"
        "print(json.dumps({'type': 'step_response', 'content': line.strip(), "
        "'tool_calls': []}), flush=True)\n"
    )
    stdio_adapter = SubprocessStdioAdapter(
        [sys.executable, "-c", child_code],
        timeout_s=10.0,
        redactor=SecretRedactor(),
    )
    try:
        stdio_response = stdio_adapter.step(request)
    finally:
        stdio_adapter.close()
    assert secret not in (stdio_response.content or "")
    assert REDACTED_TOKEN in (stdio_response.content or "")


def test_p1_r1_cassette_mismatch_before_external_adapter_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out.eval.json"
    result = _invoke(
        [
            "run",
            "--adapter",
            "http",
            "--cassette",
            str(CASSETTE_DIR),
            "--offline",
            "--out",
            str(out),
        ]
    )
    assert result.exit_code == 1, result.output
    assert "cassette_mismatch" in result.output
    assert not out.exists()

    constructed: list[dict[str, Any]] = []

    def fail_build(**kwargs: Any) -> Any:
        constructed.append(kwargs)
        raise AssertionError("external adapter must not be constructed")

    monkeypatch.setattr(cli_run, "build_external_adapter", fail_build)
    second = _invoke(
        [
            "run",
            "--adapter",
            "http",
            "--adapter-url",
            "http://127.0.0.1:9",
            "--cassette",
            str(CASSETTE_DIR),
            "--offline",
            "--out",
            str(out),
        ]
    )
    assert second.exit_code == 1, second.output
    assert "cassette_mismatch" in second.output
    assert constructed == []

    for adapter_name, extra in (
        ("callable", {"adapter_target": "missing_target:fn"}),
        ("langgraph", {"adapter_target": "missing_target:fn"}),
        ("openai_agents", {"adapter_target": "missing_target:fn"}),
        ("stdio", {"adapter_cmd": f"{sys.executable} -c pass"}),
    ):
        with pytest.raises(CassetteMismatchCliError):
            execute_run(
                adapter=adapter_name,
                cassette=CASSETTE_DIR,
                offline=True,
                out=tmp_path / f"{adapter_name}.eval.json",
                **extra,
            )
    assert constructed == []


def test_p1_r2_recomputed_cost_overrides_stale_summary(tmp_path: Path) -> None:
    costly_path = _write_json(tmp_path / "costly.eval.json", _cost_bundle(include_costs=True))
    costly_data = extract_bundle_data(costly_path)
    costly_summary = summarize_bundle(costly_data, k=3)
    assert costly_summary.cost_per_solved == pytest.approx(0.30)
    assert costly_summary.raw_cps == pytest.approx(0.30)
    gate = _invoke(["gate", str(costly_path), "--k", "3", "--markdown"])
    assert gate.exit_code == 1, gate.output
    assert "0.3000" in gate.output

    missing_path = _write_json(tmp_path / "missing.eval.json", _cost_bundle(include_costs=False))
    missing_data = extract_bundle_data(missing_path)
    missing_summary = summarize_bundle(missing_data, k=3)
    assert missing_summary.cost_per_solved is None
    assert missing_summary.raw_cps is None
    missing_gate = _invoke(["gate", str(missing_path), "--k", "3", "--markdown"])
    assert missing_gate.exit_code == 1, missing_gate.output
    assert "UNCOMPUTABLE" in missing_gate.output


def test_p1_r3_null_labels_and_dual_labels_and_duplicate_trials(tmp_path: Path) -> None:
    null_trace = _trajectory_doc("a" * 32, "task-null", 0)
    null_doc = {
        "trajectories": [null_trace],
        "evaluations": [
            {
                "source_trace_id": "a" * 32,
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": None,
                "workbench_passed": None,
                "score_label_source": None,
            }
        ],
    }
    null_path = _write_json(tmp_path / "null-labels.eval.json", null_doc)
    null_data = extract_bundle_data(null_path)
    rec = null_data.records[0]
    assert rec.verdict is None
    assert rec.passed is None
    assert rec.benchmark_passed is None
    assert rec.workbench_passed is None
    null_summary = summarize_bundle(null_data, k=1)
    assert null_summary.solved_count == 0
    null_gate = _invoke(["gate", str(null_path), "--k", "1"])
    assert null_gate.exit_code == 1, null_gate.output

    dual_trajectories = [
        _trajectory_doc(f"{chr(ord('b') + i)}" * 32, "task-dual", i) for i in range(3)
    ]
    dual_runs = [
        {
            "suite": "base",
            "trajectory": trace,
            "evaluation": {
                "source_trace_id": trace["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": False,
                "workbench_passed": True,
                "score_label_source": "workbench_passed",
            },
        }
        for trace in dual_trajectories
    ]
    payload = ReportPayloadBuilder().add_runs(dual_runs).build()
    metric_row = payload["metrics"][0]
    curve = {point["k"]: point for point in metric_row["stability_curve"]}
    assert curve[3]["pass_pow_k"] == pytest.approx(0.0)
    assert metric_row["n_pass"] == 0

    null_report_runs = [
        {
            "suite": "base",
            "trajectory": null_trace,
            "evaluation": {
                "source_trace_id": null_trace["trace_id"],
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": None,
                "workbench_passed": None,
                "score_label_source": None,
            },
        }
    ]
    null_report = ReportPayloadBuilder().add_runs(null_report_runs).build()
    null_row = null_report["metrics"][0]
    assert null_row["n_pass"] == 0
    assert null_row["pass_at_1"] is None

    duplicate_runs = [
        {
            "suite": "base",
            "trajectory": _trajectory_doc("c" * 32, "task-dup", 0),
            "evaluation": {
                "source_trace_id": "c" * 32,
                "evaluator_version": "eval-v1",
                "verdict": "pass",
            },
        },
        {
            "suite": "base",
            "trajectory": _trajectory_doc("d" * 32, "task-dup", 0),
            "evaluation": {
                "source_trace_id": "d" * 32,
                "evaluator_version": "eval-v1",
                "verdict": "pass",
            },
        },
    ]
    with pytest.raises(ValueError, match="duplicate"):
        ReportPayloadBuilder().add_runs(duplicate_runs).build()


def test_p1_r4_cli_tools_and_assistant_tool_calls_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "final_cli_callable_target"
    module = tmp_path / f"{module_name}.py"
    module.write_text(
        "import json\n"
        "REQUESTS = []\n"
        "def agent(request):\n"
        "    REQUESTS.append(request)\n"
        "    if request.step_index == 0:\n"
        "        return {\n"
        "            'content': None,\n"
        "            'tool_calls': [{\n"
        "                'id': 'call-history-1',\n"
        "                'type': 'function',\n"
        "                'function': {\n"
        "                    'name': 'cancel_pending_order',\n"
        "                    'arguments': json.dumps({'order_id': 'o_1001', "
        "'reason': 'customer_request'}),\n"
        "                },\n"
        "            }],\n"
        "        }\n"
        "    return {'content': 'done', 'tool_calls': []}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        out = tmp_path / "callable.eval.json"
        execute_run(
            benchmark="tau2",
            adapter="callable",
            adapter_target=f"{module_name}:agent",
            model="m",
            dataset_path=RETAIL_FIXTURE,
            domain="retail",
            trials=1,
            seed=1,
            max_steps=3,
            out=out,
        )
        target = sys.modules[module_name]
    finally:
        sys.modules.pop(module_name, None)
    requests = target.REQUESTS
    assert len(requests) >= 2
    step0 = next(r for r in requests if r.step_index == 0)
    step1 = next(r for r in requests if r.step_index == 1 and r.task_id == step0.task_id)
    tool_names = [tool["function"]["name"] for tool in step0.tools]
    assert "cancel_pending_order" in tool_names
    history = step1.messages
    assistant = [item for item in history if item.get("role") == "assistant"]
    tool_messages = [item for item in history if item.get("role") == "tool"]
    assert assistant and assistant[0].get("tool_calls")
    assistant_call = assistant[0]["tool_calls"][0]
    assert assistant_call["id"] == "call-history-1"
    assert assistant_call["call_id"] == "call-history-1"
    assert assistant_call["function"]["name"] == "cancel_pending_order"
    assert tool_messages and tool_messages[0]["tool_call_id"] == assistant_call["id"]

    task = json.loads(RETAIL_FIXTURE.read_text(encoding="utf-8"))["tasks"][0]
    payloads: list[dict[str, Any]] = []

    def http_handler(http_request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(http_request.content.decode("utf-8")))
        if len(payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "type": "step_response",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-http-1",
                            "type": "function",
                            "function": {
                                "name": "cancel_pending_order",
                                "arguments": json.dumps({"order_id": "o_1001"}),
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200, json={"type": "step_response", "content": "done", "tool_calls": []}
        )

    client = httpx.Client(transport=httpx.MockTransport(http_handler), timeout=2.0)
    adapter = SubprocessHttpAdapter(
        "http://agent.test",
        client=client,
        timeout_s=2.0,
        redactor=SecretRedactor(),
    )
    try:
        run_external_adapter_trial(
            adapter=adapter,
            task=task,
            trial_index=0,
            benchmark="tau2-bench",
            adapter_name="http",
            model="m",
            seed=1,
            max_steps=3,
            no_cache=False,
            redactor=SecretRedactor(),
        )
    finally:
        adapter.close()
        client.close()
    assert len(payloads) == 2
    http_tools = payloads[0]["tools"]
    assert any(
        tool.get("function", {}).get("name") == "cancel_pending_order" for tool in http_tools
    )
    http_history = payloads[1]["messages"]
    http_assistant = [item for item in http_history if item.get("role") == "assistant"]
    http_tool_messages = [item for item in http_history if item.get("role") == "tool"]
    assert http_assistant and http_assistant[-1].get("tool_calls")
    assert http_assistant[-1]["tool_calls"][0]["id"] == "call-http-1"
    assert http_tool_messages and http_tool_messages[0]["tool_call_id"] == "call-http-1"
