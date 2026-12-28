"""T-039 tests: multi-protocol proxy (/v1/messages, /v1/responses, null propagation, auth)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor
from agent_eval_workbench.server.proxy import ProxyConfig, create_proxy_app
from agent_eval_workbench.server.proxy_protocols import resolve_upstream_url


class _ByteChunksStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _make_pricing(tmp_path: Path) -> Path:
    p = tmp_path / "pricing.yaml"
    p.write_text(
        "pricing_version: test-v1\n"
        "models:\n"
        "  claude-test:\n"
        "    input: 3.0\n"
        "    cached_input: 0.3\n"
        "    output: 15.0\n"
        "    reasoning: 0.0\n"
        "    cached_included_in_input: false\n"
        "    reasoning_included_in_output: true\n"
        "  gpt-resp-test:\n"
        "    input: 2.0\n"
        "    cached_input: 0.5\n"
        "    output: 8.0\n"
        "    reasoning: 8.0\n"
        "    cached_included_in_input: true\n"
        "    reasoning_included_in_output: true\n",
        encoding="utf-8",
    )
    return p


def test_resolve_upstream_url_and_single_protocol_pinning() -> None:
    assert (
        resolve_upstream_url("https://api.anthropic.com", "messages")
        == "https://api.anthropic.com/v1/messages"
    )
    assert (
        resolve_upstream_url("https://api.openai.com/v1", "responses")
        == "https://api.openai.com/v1/responses"
    )
    assert (
        resolve_upstream_url("https://api.openai.com/v1/chat/completions", "chat")
        == "https://api.openai.com/v1/chat/completions"
    )
    with pytest.raises(ValueError, match="pinned"):
        resolve_upstream_url("https://api.anthropic.com/v1/messages", "responses")
    with pytest.raises(ValueError, match="pinned"):
        resolve_upstream_url("https://api.openai.com/v1/responses", "chat")


def test_proxy_pinned_endpoint_returns_400_on_mismatch(tmp_path: Path) -> None:
    called: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        called.append(str(req.url))
        return httpx.Response(200, json={})

    cfg = ProxyConfig(
        upstream_url="https://api.anthropic.com/v1/messages",
        out_path=tmp_path / "proxy.eval.json",
        pricing_path=_make_pricing(tmp_path),
    )
    app, _state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(app)
    res = client.post("/v1/responses", json={"model": "gpt-resp-test", "input": "hi"})
    assert res.status_code == 400
    assert called == []


def test_anthropic_auth_placeholder_conflict_and_cross_turn_is_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_secret = "sk-ant-" + "realkey1234567890abcdef"
    monkeypatch.setenv("TEST_ANTH_KEY", real_secret)
    seen_requests: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_requests.append(req)
        if len(seen_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "text", "text": "Checking file."},
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "Read",
                            "input": {"path": "a.py", "token": real_secret},
                        },
                    ],
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "cache_read_input_tokens": 10,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_2",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Handled tool error."}],
                "usage": {"input_tokens": 120, "output_tokens": 10},
            },
        )

    cfg = ProxyConfig(
        upstream_url="https://api.anthropic.com",
        out_path=tmp_path / "anth.eval.json",
        inject_key_env="TEST_ANTH_KEY",
        placeholder_token="ph-token-123",
        pricing_path=_make_pricing(tmp_path),
    )
    app, state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(app)

    # Conflicting credentials -> 401, zero upstream call
    r_conflict = client.post(
        "/v1/messages",
        headers={"x-api-key": "ph-token-123", "Authorization": "Bearer other"},
        json={"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_conflict.status_code == 401
    # Invalid placeholder -> 401, zero upstream call
    r_bad = client.post(
        "/v1/messages",
        headers={"x-api-key": "wrong-placeholder"},
        json={"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_bad.status_code == 401
    assert seen_requests == []

    # Turn 1
    r1 = client.post(
        "/v1/messages",
        headers={"x-api-key": "ph-token-123", "anthropic-version": "2023-06-01"},
        json={"model": "claude-test", "messages": [{"role": "user", "content": "Read a.py"}]},
    )
    assert r1.status_code == 200
    assert str(seen_requests[0].url) == "https://api.anthropic.com/v1/messages"
    assert seen_requests[0].headers["x-api-key"] == real_secret
    assert seen_requests[0].headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in seen_requests[0].headers

    # Turn 2 with tool_result is_error=True paired via tool_use_id
    r2 = client.post(
        "/v1/messages",
        headers={"x-api-key": "ph-token-123"},
        json={
            "model": "claude-test",
            "messages": [
                {"role": "user", "content": "Read a.py"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01",
                            "is_error": True,
                            "content": "permission denied",
                        }
                    ],
                },
            ],
        },
    )
    assert r2.status_code == 200

    bundle = state.build_bundle()
    assert len(bundle.trajectories) == 1
    traj = bundle.trajectories[0]
    assert traj.steps[0].tool_calls[0].call_id == "toolu_01"
    assert traj.steps[0].tool_outputs[0].status == "tool_error"
    # Secret redacted inside nested tool JSON
    raw_json = bundle.model_dump_json()
    assert real_secret not in raw_json
    assert REDACTED_TOKEN in raw_json
    assert not SecretRedactor().contains_secret(raw_json)
    # Turn 1 cache_read=10, Turn 2 cache_read=None -> ledger cached_input_tokens MUST be None
    assert traj.capabilities.has_token_usage is True
    assert traj.usage_ledgers is not None
    assert traj.usage_ledgers.agent.input_tokens == 220
    assert traj.usage_ledgers.agent.output_tokens == 30
    assert traj.usage_ledgers.agent.cached_input_tokens is None


def test_anthropic_cache_write_without_price_keeps_usage_ledger_but_null_cost(
    tmp_path: Path,
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_cw",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 25,
                },
            },
        )

    cfg = ProxyConfig(
        upstream_url="https://api.anthropic.com/v1",
        out_path=tmp_path / "cw.eval.json",
        pricing_path=_make_pricing(tmp_path),
        max_budget_usd=1.0,
    )
    app, state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(app)
    r1 = client.post(
        "/v1/messages",
        json={"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r1.status_code == 200
    bundle = state.build_bundle()
    traj = bundle.trajectories[0]
    assert traj.capabilities.has_token_usage is True
    assert traj.usage_ledgers is not None
    assert traj.usage_ledgers.agent.cached_input_tokens == 0
    assert traj.capabilities.has_cost_ledger is False
    assert traj.runtime_cost_snapshot is None
    assert bundle.execution_metadata["total_spend_usd"] is None

    # Budget enabled + unknown cost -> fail-closed 429 on next call
    r2 = client.post(
        "/v1/messages",
        json={"model": "claude-test", "messages": [{"role": "user", "content": "next"}]},
    )
    assert r2.status_code == 429


def test_responses_previous_response_id_streaming_utf8_and_dedup(tmp_path: Path) -> None:
    turn_counter = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn_counter
        turn_counter += 1
        if turn_counter == 1:
            zh_bytes = "中文响应".encode()
            mid = len(zh_bytes) // 2 + 1
            c1 = b'data: {"type":"response.output_text.delta","delta":"' + zh_bytes[:mid]
            c2 = zh_bytes[mid:] + b'"}\n\n'
            c3 = (
                b'data: {"type":"response.output_item.added","item":'
                b'{"type":"function_call","id":"fc_item_1","call_id":"call_abc",'
                b'"name":"lookup"}}\n\n'
            )
            final = {
                "type": "response.completed",
                "response": {
                    "id": "resp_001",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "中文响应"}],
                        },
                        {
                            "type": "function_call",
                            "id": "fc_item_1",
                            "call_id": "call_abc",
                            "name": "lookup",
                            "arguments": '{"q":"x"}',
                        },
                    ],
                    "usage": {
                        "input_tokens": 20,
                        "output_tokens": 10,
                        "input_tokens_details": {"cached_tokens": 5},
                        "output_tokens_details": {"reasoning_tokens": 2},
                    },
                },
            }
            c4 = f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode()
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ByteChunksStream([c1, c2, c3, c4]),
            )
        return httpx.Response(
            200,
            json={
                "id": "resp_002",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Done"}],
                    }
                ],
                "usage": {
                    "input_tokens": 30,
                    "output_tokens": 5,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 3},
                },
            },
        )

    cfg = ProxyConfig(
        upstream_url="https://api.openai.com",
        out_path=tmp_path / "resp.eval.json",
        pricing_path=_make_pricing(tmp_path),
    )
    app, state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(app)

    r1 = client.post(
        "/v1/responses",
        json={"model": "gpt-resp-test", "input": "你好", "stream": True},
    )
    assert r1.status_code == 200
    _ = r1.content

    # Turn 2 links ONLY via previous_response_id (top-level resp_001) + call_id=call_abc
    r2 = client.post(
        "/v1/responses",
        json={
            "model": "gpt-resp-test",
            "previous_response_id": "resp_001",
            "input": [{"type": "function_call_output", "call_id": "call_abc", "output": "ok"}],
        },
    )
    assert r2.status_code == 200
    bundle = EvalBundle.model_validate_json((tmp_path / "resp.eval.json").read_text())
    assert len(bundle.trajectories) == 1
    traj = bundle.trajectories[0]
    assert traj.steps[0].content == "中文响应"
    assert traj.steps[0].tool_calls[0].call_id == "call_abc"
    assert traj.steps[0].tool_outputs[0].call_id == "call_abc"
    assert traj.usage_ledgers is not None
    assert traj.usage_ledgers.agent.cached_input_tokens == 5
    assert traj.usage_ledgers.agent.reasoning_tokens == 5


def test_incomplete_sse_marked_infra_error_and_identical_sessions_isolated(
    tmp_path: Path,
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ByteChunksStream(
                    [
                        b"event: content_block_delta\n"
                        b'data: {"type":"content_block_delta",'
                        b'"delta":{"type":"text_delta","text":"hi"}}\n\n'
                    ]
                ),
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_x",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "isolated"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    cfg = ProxyConfig(
        upstream_url="https://api.anthropic.com",
        out_path=tmp_path / "iso.eval.json",
        pricing_path=_make_pricing(tmp_path),
    )
    app, state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(app)

    # Incomplete SSE (no message_stop) -> status must NOT be completed
    rs = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "messages": [{"role": "user", "content": "same"}],
            "stream": True,
        },
    )
    assert rs.status_code == 200
    _ = rs.content

    # Independent turn-0 session with identical first user message -> separate trace
    r2 = client.post(
        "/v1/messages",
        json={"model": "claude-test", "messages": [{"role": "user", "content": "same"}]},
    )
    assert r2.status_code == 200
    bundle = state.build_bundle()
    assert len(bundle.trajectories) == 2
    statuses = {t.status for t in bundle.trajectories}
    assert "infra_error" in statuses
    assert "completed" in statuses


def test_optional_token_null_propagation_matrix(tmp_path: Path) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        samples = [
            (10, 5, None, 0),
            (10, 5, 0, 2),
            (10, 5, 5, 3),
        ]
        inp, out, cached, reas = samples[calls - 1]
        return httpx.Response(
            200,
            json={
                "id": f"resp_{calls}",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                "usage": {
                    "input_tokens": inp,
                    "output_tokens": out,
                    "input_tokens_details": {} if cached is None else {"cached_tokens": cached},
                    "output_tokens_details": {"reasoning_tokens": reas},
                },
            },
        )

    cfg = ProxyConfig(
        upstream_url="https://api.openai.com",
        out_path=tmp_path / "null_prop.eval.json",
        pricing_path=_make_pricing(tmp_path),
    )
    app, state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
    client = TestClient(app)
    for i in range(3):
        prev = f"resp_{i}" if i > 0 else None
        payload: dict[str, Any] = {"model": "gpt-resp-test", "input": f"step {i}"}
        if prev:
            payload["previous_response_id"] = prev
        assert client.post("/v1/responses", json=payload).status_code == 200

    traj = state.build_bundle().trajectories[0]
    assert traj.usage_ledgers is not None
    # [None, 0, 5] -> None; [0, 2, 3] -> 5
    assert traj.usage_ledgers.agent.cached_input_tokens is None
    assert traj.usage_ledgers.agent.reasoning_tokens == 5


def test_concurrent_identical_first_turns_are_isolated(tmp_path: Path) -> None:
    import asyncio

    async def _run() -> None:
        arrived = 0
        both_in_flight = asyncio.Event()

        async def handler(req: httpx.Request) -> httpx.Response:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                both_in_flight.set()
            await asyncio.wait_for(both_in_flight.wait(), timeout=2.0)
            return httpx.Response(
                200,
                json={
                    "id": f"resp_conc_{arrived}",
                    "status": "completed",
                    "output": [
                        {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
                    ],
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                },
            )

        cfg = ProxyConfig(
            upstream_url="https://api.openai.com",
            out_path=tmp_path / "conc.eval.json",
            pricing_path=_make_pricing(tmp_path),
        )
        app, state = create_proxy_app(cfg, transport=httpx.MockTransport(handler))
        payload = {"model": "gpt-resp-test", "input": "identical opening prompt"}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            r1, r2 = await asyncio.gather(
                client.post("/v1/responses", json=payload),
                client.post("/v1/responses", json=payload),
            )
        assert r1.status_code == 200 and r2.status_code == 200
        bundle = state.build_bundle()
        assert len(bundle.trajectories) == 2
        assert len({t.trace_id for t in bundle.trajectories}) == 2

    asyncio.run(_run())
