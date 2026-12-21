"""Phase 1B Fix Batch 1 regressions covering B-02, B-04..B-13."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from typing import Any

import httpx
import pytest

from agent_eval_workbench.gateway import (
    CassetteMismatchError,
    GatewayConfig,
    GatewayLLMClient,
    InfraGatewayError,
)
from agent_eval_workbench.sandbox import (
    ChaosCase,
    DeterministicFaultInjector,
    DeterministicUserSimulator,
    FaultType,
    SimulatorConfig,
    SnapshotStore,
    compute_state_diff,
)
from agent_eval_workbench.schemas.primitives import canonical_json


def _key() -> str:
    return "s" + "k-" + "phase1b" + "fakekey123456"


def _ok(content: str = "ok") -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 1}}


def _client(handler: Any, **overrides: Any) -> tuple[GatewayLLMClient, httpx.AsyncClient]:
    config = GatewayConfig(
        model="m",
        base_url="https://gateway.test/v1",
        api_key=_key(),
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        **overrides,
    )
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    return GatewayLLMClient(config, http_client=http_client), http_client


async def test_b02_key_repr_retry_usage_and_error_body_redaction() -> None:
    key = _key()
    assert key not in repr(GatewayConfig(api_key=key))

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                503,
                json={"usage": {"completion_tokens": 1, "note": f"leaked {key}"}},
            )
        return httpx.Response(200, json=_ok("recovered"))

    client, http_client = _client(handler, max_retries=1)
    async with http_client:
        result = await client.complete([{"role": "user", "content": "hi"}])
    assert result.content == "recovered" and result.attempts == 2
    assert result.retry_usage[0]["completion_tokens"] == 1
    assert key not in repr(result.retry_usage)
    assert "[REDACTED_SECRET]" in result.retry_usage[0]["note"]

    secret = _key()
    body = "x" * 480 + " " + secret + " trailing"
    assert body.index(secret) < 500 < body.index(secret) + len(secret)
    boundary_client, boundary_http = _client(
        lambda request: httpx.Response(503, content=body.encode("utf-8")),
        max_retries=0,
    )
    async with boundary_http:
        with pytest.raises(InfraGatewayError) as exc_info:
            await boundary_client.complete([{"role": "user", "content": "hi"}])
    message = str(exc_info.value)
    assert secret not in message and secret[:12] not in message
    assert "[REDACTED_SECRET]" in message


async def test_b08_stream_missing_usage_keeps_ttft_but_not_tpot() -> None:
    events = [
        {"choices": [{"delta": {"content": "A"}}]},
        {"choices": [{"delta": {"content": "B"}}], "usage": {}},
    ]
    sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    client, http_client = _client(lambda request: httpx.Response(200, content=sse.encode()))
    async with http_client:
        response = await client.complete([{"role": "user", "content": "hi"}], stream=True)
    assert response.content == "AB"
    assert response.ttft_ms is not None and response.tpot_ms is None


async def test_b13_stream_errors_and_empty_stream_raise_gateway_error() -> None:
    payloads = [
        'data: {"error": {"message": "upstream failure", "status": 500}}\n\n',
        'data: {"not-json"\n\n',
        'event: error\ndata: {"message": "event failure"}\n\n',
    ]
    for payload in payloads:
        client, http_client = _client(
            lambda request, p=payload: httpx.Response(200, content=p.encode()),
            max_retries=0,
        )
        async with http_client:
            with pytest.raises(InfraGatewayError):
                await client.complete([{"role": "user", "content": "hi"}], stream=True)


async def test_b13_offline_empty_or_invalid_mapping_is_mismatch() -> None:
    for outcome in ({}, {"unknown_field": 1}, {"choices": []}):
        config = GatewayConfig(
            model="m",
            offline=True,
            cassette_responder=lambda payload, value=outcome: value,
        )
        async with GatewayLLMClient(config) as client:
            with pytest.raises(CassetteMismatchError):
                await client.complete([{"role": "user", "content": "hi"}])


def test_b04_golden_hmac_probability_and_explicit_attempt_rules() -> None:
    injector = DeterministicFaultInjector(
        "42", fault_probability=0.5, default_fault_type=FaultType.TIMEOUT
    )
    assert injector.before_tool_call("t", 0, "get_order_details") is None
    hit = injector.before_tool_call("t", 1, "get_order_details")
    assert hit is not None and hit.fault_type is FaultType.TIMEOUT

    for attempt in (1, 2):
        probe = DeterministicFaultInjector("42", fault_probability=0.5)
        assert probe.before_tool_call("t", 0, "get_order_details", attempt=attempt) is None
    case = ChaosCase(
        fault_type=FaultType.HTTP_503,
        task_id="t",
        tool_name="get_order_details",
        attempt=1,
        probability=1.0,
    )
    scoped = DeterministicFaultInjector("42", chaos_cases=[case])
    assert scoped.before_tool_call("t", 0, "get_order_details", attempt=2) is None
    assert scoped.before_tool_call("t", 0, "get_order_details", attempt=1) is not None


def test_b05_after_hook_receives_commit_status_and_error_context() -> None:
    injector = DeterministicFaultInjector(
        "b05",
        chaos_cases=[
            ChaosCase(fault_type=FaultType.CORRUPTED_PAYLOAD, tool_name="t", phase="after")
        ],
    )
    hook = injector.after_hook
    not_mutating = hook("task", 0, "t", result={"ok": True}, commit_status="not_mutating")
    assert not_mutating is not None and not_mutating.commit_status == "not_mutating"
    failed = hook(
        "task",
        1,
        "t",
        result={"error": "insufficient stock"},
        commit_status="not_committed",
        error_context={"code": "E_STOCK"},
    )
    assert failed is not None and failed.commit_status == "not_committed"
    assert failed.error_context == {"code": "E_STOCK"}
    inferred = hook("task", 2, "t", result={"error": "boom"})
    assert inferred is not None and inferred.commit_status == "not_committed"
    assert inferred.error_context == "boom"
    committed = hook("task", 3, "t", result={"rows": [1]})
    assert committed is not None and committed.commit_status == "committed"


def test_b06_cursor_restores_on_fresh_injector_instance() -> None:
    cases = [ChaosCase(fault_type=FaultType.HTTP_503, tool_name="fetch", phase="before")]
    original = DeterministicFaultInjector("cursor-seed", chaos_cases=cases)
    assert original.before_tool_call("t", 0, "fetch") is not None
    cursor = original.snapshot_cursor()
    assert cursor["event_count"] == 1

    fresh = DeterministicFaultInjector("cursor-seed", chaos_cases=cases)
    fresh.restore_cursor(json.loads(json.dumps(cursor)))
    assert fresh.events == original.events
    assert fresh.before_tool_call("t", 0, "fetch") == original.before_tool_call("t", 0, "fetch")
    assert fresh.events == original.events


def test_b07_snapshot_auto_ids_never_overwrite_explicit_ids() -> None:
    state = {"users": {"u1": {"name": "alice"}}}
    auto_id = SnapshotStore().create_snapshot(state).snapshot_id
    store = SnapshotStore()
    store.create_snapshot({"marker": "explicit"}, snapshot_id=auto_id)
    second = store.create_snapshot(state)
    assert second.snapshot_id != auto_id
    assert second.snapshot_id.startswith("step-auto-0002-")
    assert store.restore(auto_id) == {"marker": "explicit"}
    assert store.restore(second.snapshot_id) == state
    assert len(store) == 2
    assert [record.snapshot_id for record in store.list_records()] == [
        auto_id,
        second.snapshot_id,
    ]
    assert (
        store.get_record(auto_id).state_hash
        == hashlib.sha256(canonical_json({"marker": "explicit"}).encode("utf-8")).hexdigest()
    )
    with pytest.raises(ValueError):
        store.create_snapshot({"marker": "overwrite"}, snapshot_id=auto_id)
    assert store.restore(auto_id) == {"marker": "explicit"} and len(store) == 2


def test_b09_b10_state_diff_is_deep_frozen_and_tracks_missing_fields() -> None:
    expected = {"orders": {"o1": {"reason": None, "items": [{"id": 1}]}}}
    actual = {"orders": {"o1": {}}}
    diff = compute_state_diff(expected, actual)
    assert len(diff) == 1
    entry = diff.changed[0]
    assert entry.changed_fields == ("items", "reason")
    with pytest.raises(TypeError):
        entry.expected["items"][0]["id"] = 2
    with pytest.raises(TypeError):
        entry.expected["reason"] = "changed"
    with pytest.raises(TypeError):
        entry.actual["new"] = 1
    assert compute_state_diff(expected, copy.deepcopy(expected)).is_empty
    reverse = compute_state_diff(actual, expected)
    assert "reason" in reverse.changed[0].changed_fields


def test_b12_mixed_usage_conventions_normalize_or_stay_unknown() -> None:
    config = SimulatorConfig(model_name="sim", prompt_version="v1")
    turns = [
        {
            "content": "one",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cached_input_tokens": 20,
                "reasoning_tokens": 10,
                "cached_included_in_input": True,
                "reasoning_included_in_output": True,
            },
        },
        {
            "content": "two",
            "usage": {
                "input_tokens": 80,
                "output_tokens": 30,
                "cached_input_tokens": 40,
                "reasoning_tokens": 5,
                "cached_included_in_input": False,
                "reasoning_included_in_output": False,
            },
        },
    ]
    simulator = DeterministicUserSimulator(config, scripted_turns=turns)
    asyncio.run(simulator.next_turn())
    asyncio.run(simulator.next_turn())
    usage = simulator.simulator_usage
    assert (usage.input_tokens, usage.output_tokens) == (220, 85)
    assert (usage.cached_input_tokens, usage.reasoning_tokens) == (60, 15)
    assert usage.cached_included_in_input is True
    assert usage.reasoning_included_in_output is True

    unknown = DeterministicUserSimulator(
        config,
        scripted_turns=[
            {"content": "a", "usage": {"input_tokens": 10, "output_tokens": 10}},
            {
                "content": "b",
                "usage": {
                    "input_tokens": 20,
                    "output_tokens": 20,
                    "cached_included_in_input": False,
                    "reasoning_included_in_output": False,
                },
            },
        ],
    )
    asyncio.run(unknown.next_turn())
    asyncio.run(unknown.next_turn())
    assert unknown.simulator_usage.input_tokens is None
    assert unknown.simulator_usage.output_tokens is None


def test_b12_restore_state_rejects_contradictory_snapshots() -> None:
    config = SimulatorConfig(model_name="sim", prompt_version="v1")
    simulator = DeterministicUserSimulator(
        config,
        scripted_turns=[
            {"content": "a", "usage": {"input_tokens": 1, "output_tokens": 1}},
            {"content": "b", "usage": {"input_tokens": 1, "output_tokens": 1}},
        ],
    )
    asyncio.run(simulator.next_turn())
    asyncio.run(simulator.next_turn())
    snapshot = simulator.snapshot_state()
    simulator.restore_state(copy.deepcopy(snapshot))
    assert simulator.snapshot_state() == snapshot

    mutations = [
        lambda data: data.update({"turn_index": 1}),
        lambda data: data.update({"script_cursor": 1}),
        lambda data: data.update({"history": data["history"][:-1]}),
        lambda data: data.update({"usage_history": data["usage_history"][:-1]}),
        lambda data: data.update(
            {
                "history": [
                    {"role": "user", "content": "x"},
                    {"role": "user", "content": "y"},
                    {"role": "assistant", "content": "a"},
                    {"role": "assistant", "content": "b"},
                ]
            }
        ),
    ]
    for mutate in mutations:
        broken = copy.deepcopy(snapshot)
        mutate(broken)
        with pytest.raises(ValueError):
            simulator.restore_state(broken)
        assert simulator.snapshot_state() == snapshot
