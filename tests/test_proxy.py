"""Tests for zero-code-change OpenAI-compatible recording proxy (`agenteval proxy`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_eval_workbench.cli import app as cli_app
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.server.proxy import ProxyConfig, create_proxy_app


def _sse_stream(chunks: list[dict[str, Any]], *, done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_proxy_passthrough_strips_reasoning_effort_and_redacts_secrets(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    client_secret = "SYNTH_CLIENT_BEARER_KEY_99887766"
    nested_secret = "SYNTH_OPAQUE_TOOL_SECRET_112233"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "deepseek/deepseek-v4.1-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"echo {client_secret}",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": json.dumps(
                                            {"api_key": nested_secret, "order_id": "o_42"}
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 40},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            },
        )

    out_json = tmp_path / "proxy.eval.json"
    out_html = tmp_path / "proxy_report.html"
    cfg = ProxyConfig(
        upstream_url="https://upstream.example/v1",
        out_path=out_json,
        html_out=out_html,
    )
    proxy_app, _ = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(proxy_app)

    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {client_secret}"},
        json={
            "model": "deepseek/deepseek-v4.1-flash",
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "check o_42"}],
        },
    )
    assert resp.status_code == 200
    assert captured["auth"] == f"Bearer {client_secret}"
    assert "reasoning_effort" not in captured["body"]

    raw_json = out_json.read_text(encoding="utf-8")
    raw_html = out_html.read_text(encoding="utf-8")
    assert client_secret not in raw_json
    assert nested_secret not in raw_json
    assert client_secret not in raw_html
    assert nested_secret not in raw_html
    assert "o_42" in raw_json

    bundle = EvalBundle.model_validate_json(raw_json)
    assert len(bundle.trajectories) == 1
    step = bundle.trajectories[0].steps[0]
    assert step.tokens is not None
    assert step.tokens.cached_input_tokens == 40
    assert step.tokens.reasoning_tokens == 5
    assert step.tool_calls[0].tool_name == "lookup"


def test_proxy_multiturn_auto_grouping_and_tool_output_stitching(tmp_path: Path) -> None:
    turn = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        turn["n"] += 1
        if turn["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "model": "deepseek/deepseek-v4.1-flash",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc_100",
                                        "type": "function",
                                        "function": {
                                            "name": "get_order",
                                            "arguments": '{"order_id": "o_1"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "deepseek/deepseek-v4.1-flash",
                "choices": [{"message": {"role": "assistant", "content": "Order o_1 failed."}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 8},
            },
        )

    out_json = tmp_path / "mt.eval.json"
    cfg = ProxyConfig(upstream_url="https://upstream.example/v1", out_path=out_json)
    proxy_app, _ = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(proxy_app)

    base_msgs = [
        {"role": "system", "content": "You are a helpful agent."},
        {"role": "user", "content": "Check order o_1 please."},
    ]
    r1 = client.post(
        "/v1/chat/completions",
        json={"model": "deepseek/deepseek-v4.1-flash", "messages": base_msgs},
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/v1/chat/completions",
        json={
            "model": "deepseek/deepseek-v4.1-flash",
            "messages": base_msgs
            + [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_100",
                            "type": "function",
                            "function": {"name": "get_order", "arguments": '{"order_id": "o_1"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tc_100",
                    "name": "get_order",
                    "content": '{"error": "order not found"}',
                },
            ],
        },
    )
    assert r2.status_code == 200

    bundle = EvalBundle.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert len(bundle.trajectories) == 1
    traj = bundle.trajectories[0]
    assert len(traj.steps) == 2
    stitched = traj.steps[0].tool_outputs
    assert len(stitched) == 1
    assert stitched[0].call_id == "tc_100"
    assert stitched[0].status == "tool_error"


def test_proxy_streaming_sse_reassembles_tool_calls_and_ttft(tmp_path: Path) -> None:
    stream_bytes = _sse_stream(
        [
            {"choices": [{"delta": {"reasoning_content": "thinking..."}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_s1",
                                    "function": {"name": "cancel_", "arguments": '{"id":'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"name": "order", "arguments": ' "o_9"}'}}
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {"content": "Cancelled o_9."}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "prompt_tokens_details": {"cached_tokens": 60},
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            },
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=stream_bytes,
        )

    out_json = tmp_path / "sse.eval.json"
    cfg = ProxyConfig(upstream_url="https://upstream.example/v1", out_path=out_json)
    proxy_app, _ = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(proxy_app)

    resp = client.post(
        "/v1/chat/completions",
        headers={"X-AgentEval-Trace-Id": "trace-sse-custom"},
        json={
            "model": "deepseek/deepseek-v4.1-flash",
            "stream": True,
            "messages": [{"role": "user", "content": "cancel o_9"}],
        },
    )
    assert resp.status_code == 200
    assert "Cancelled o_9." in resp.text
    assert resp.headers.get("x-agenteval-trace-id") == "trace-sse-custom"

    bundle = EvalBundle.model_validate_json(out_json.read_text(encoding="utf-8"))
    traj = bundle.trajectories[0]
    assert traj.trace_id == "trace-sse-custom"
    step = traj.steps[0]
    assert step.content == "Cancelled o_9."
    assert step.reasoning_summary == "thinking..."
    assert step.tool_calls[0].call_id == "call_s1"
    assert step.tool_calls[0].tool_name == "cancel_order"
    assert step.tool_calls[0].arguments == {"id": "o_9"}
    timings = bundle.execution_metadata["step_timings"]["trace-sse-custom"][step.span_id]
    assert timings["ttft_ms"] is not None and timings["ttft_ms"] >= 0.0
    assert timings["tpot_ms"] is not None and timings["tpot_ms"] >= 0.0
    assert step.tokens is not None and step.tokens.output_tokens == 30


def test_proxy_inject_key_mode_and_budget_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_key = "SYNTH_REAL_UPSTREAM_HOST_SECRET_554433"
    placeholder = "agv-proxy-test-placeholder"
    monkeypatch.setenv("TEST_AGV_REAL_KEY", real_key)
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(
            200,
            json={
                "model": "deepseek/deepseek-v4.1-flash",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000},
            },
        )

    out_json = tmp_path / "inject.eval.json"
    cfg = ProxyConfig(
        upstream_url="https://upstream.example/v1",
        out_path=out_json,
        inject_key_env="TEST_AGV_REAL_KEY",
        placeholder_token=placeholder,
        max_budget_usd=0.05,
    )
    proxy_app, _ = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(proxy_app)

    # Wrong token -> 401, zero upstream call
    bad = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong-token"},
        json={
            "model": "deepseek/deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert bad.status_code == 401
    assert seen_auth == []

    # Valid placeholder -> injects real key upstream
    ok = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {placeholder}"},
        json={
            "model": "deepseek/deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert ok.status_code == 200
    assert seen_auth == [f"Bearer {real_key}"]
    assert real_key not in out_json.read_text(encoding="utf-8")

    # Exceeded budget -> 429 hard circuit break
    over = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {placeholder}"},
        json={
            "model": "deepseek/deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi2"}],
        },
    )
    assert over.status_code == 429
    assert len(seen_auth) == 1

    # Flush endpoint works cleanly
    flushed = client.post("/_agenteval/flush")
    assert flushed.status_code == 200
    assert flushed.json()["traces"] == 1
    assert os.path.exists(flushed.json()["out_path"])


def test_proxy_cli_rejects_non_loopback_host() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["proxy", "--host", "0.0.0.0"])
    assert res.exit_code == 2
