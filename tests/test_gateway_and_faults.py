"""Zero-network tests for gateway resilience and deterministic sandbox faults."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agent_eval_workbench.gateway import (
    CassetteMismatchError,
    GatewayConfig,
    GatewayLLMClient,
    GatewayResponse,
    InfraGatewayError,
)
from agent_eval_workbench.sandbox import (
    AfterToolCallHook,
    BeforeToolCallHook,
    ChaosCase,
    DeterministicFaultInjector,
    FaultType,
    SnapshotRecord,
    SnapshotStore,
    StateDiffEntry,
    StatefulSandbox,
    compute_state_diff,
)


def _fake_api_key() -> str:
    return "".join(["s", "k-", "testkey", "0123456789abcdef"])


def _success_body(content: str = "hello") -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": content,
                    "reasoning_content": "thinking",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "add", "arguments": "{}"},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }


def _client(handler: Any, **config_overrides: Any) -> tuple[GatewayLLMClient, httpx.AsyncClient]:
    key = _fake_api_key()
    config = GatewayConfig(
        model="test-model",
        base_url="https://gateway.test/v1",
        api_key=key,
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        **config_overrides,
    )
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    return GatewayLLMClient(config, http_client=http_client), http_client


async def test_reasoning_effort_stripped_by_default_and_kept_when_allowed() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_success_body())

    client, http_client = _client(handler)
    async with http_client:
        response = await client.complete(
            [{"role": "user", "content": "hi"}],
            reasoning_effort="high",
            extra_body={"reasoning_effort": "low", "reasoning": {"effort": "low"}, "top_p": 0.5},
        )
    assert response.content == "hello"
    assert response.reasoning_content == "thinking"
    assert response.tool_calls[0]["id"] == "call-1"
    assert response.ttft_ms is None and response.tpot_ms is None
    payload = captured[0]
    assert "reasoning_effort" not in payload
    assert "reasoning" not in payload
    assert payload["top_p"] == 0.5
    assert payload["model"] == "test-model"
    assert payload["stream"] is False

    allowed, allowed_http = _client(handler, allow_reasoning_effort=True)
    async with allowed_http:
        await allowed.complete(
            [{"role": "user", "content": "hi"}],
            reasoning_effort="high",
            extra_body={"reasoning": {"effort": "medium"}},
        )
    assert captured[1]["reasoning_effort"] == "high"
    assert captured[1]["reasoning"] == {"effort": "medium"}


async def test_retries_429_and_503_with_redacted_exhaustion_error() -> None:
    key = _fake_api_key()
    responses = [
        httpx.Response(
            429,
            json={"error": f"rate limited for {key}", "usage": {"completion_tokens": 1}},
        ),
        httpx.Response(503, json={"error": "unavailable", "usage": {"completion_tokens": 2}}),
        httpx.Response(200, json=_success_body("recovered")),
    ]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return responses[calls - 1]

    client, http_client = _client(handler)
    async with http_client:
        result = await client.complete([{"role": "user", "content": "go"}])
    assert result.content == "recovered"
    assert result.attempts == 3
    assert len(result.retry_usage) == 2
    assert result.retry_usage[0] == {"completion_tokens": 1}
    assert result.retry_usage[1] == {"completion_tokens": 2}
    assert calls == 3

    exhausted_key = _fake_api_key()

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={
                "error": f"secret leak attempt {exhausted_key}",
                "usage": {"completion_tokens": 1, "api_key": exhausted_key},
            },
        )

    failing, failing_http = _client(failing_handler, max_retries=2)
    async with failing_http:
        with pytest.raises(InfraGatewayError) as exc_info:
            await failing.complete([{"role": "user", "content": "go"}])
    exc = exc_info.value
    assert exc.attempts == 3
    assert exc.retry_count == 2
    assert exc.status_code == 503
    assert len(exc.retry_usage) == 3
    assert exhausted_key not in str(exc)
    assert exhausted_key not in repr(exc.retry_usage)
    assert "[REDACTED_SECRET]" in str(exc)


async def test_timeout_and_network_errors_retry_then_succeed() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        if attempts == 2:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json=_success_body("ok"))

    client, http_client = _client(handler, max_retries=2)
    async with http_client:
        result = await client.complete([{"role": "user", "content": "go"}])
    assert result.content == "ok"
    assert result.attempts == 3
    assert result.retry_usage == (None, None)


async def test_streaming_collects_ttft_tpot_and_singleton_token_has_no_tpot() -> None:
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "A"}}]},
        {"choices": [{"delta": {"content": "B"}}]},
        {
            "choices": [{"delta": {"content": "C"}}],
            "usage": {"completion_tokens": 3},
        },
    ]
    sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(200, content=sse.encode("utf-8"))

    client, http_client = _client(handler)
    async with http_client:
        streamed = await client.complete([{"role": "user", "content": "go"}], stream=True)
    assert streamed.content == "ABC"
    assert streamed.usage == {"completion_tokens": 3}
    assert streamed.ttft_ms is not None and streamed.ttft_ms >= 0.0
    assert streamed.tpot_ms is not None and streamed.tpot_ms >= 0.0

    single = [{"choices": [{"delta": {"content": "only"}}], "usage": {"completion_tokens": 1}}]
    single_sse = "".join(f"data: {json.dumps(event)}\n\n" for event in single)
    client2, http_client2 = _client(lambda request: httpx.Response(200, content=single_sse))
    async with http_client2:
        one = await client2.complete([{"role": "user", "content": "go"}], stream=True)
    assert one.ttft_ms is not None
    assert one.tpot_ms is None


async def test_offline_cassette_replay_and_mismatch() -> None:
    seen: list[dict[str, Any]] = []

    def responder(payload: dict[str, Any]) -> Any:
        seen.append(payload)
        if payload["messages"][0]["content"] == "replay":
            return _success_body("from-cassette")
        return None

    key = _fake_api_key()
    config = GatewayConfig(
        model="test-model",
        api_key=key,
        offline=True,
        cassette_responder=responder,
    )
    client = GatewayLLMClient(config)
    replayed = await client.complete([{"role": "user", "content": "replay"}])
    assert isinstance(replayed, GatewayResponse)
    assert replayed.content == "from-cassette"
    assert replayed.ttft_ms is None and replayed.tpot_ms is None
    assert seen[0]["model"] == "test-model"

    with pytest.raises(CassetteMismatchError):
        await client.complete([{"role": "user", "content": "missing"}])

    missing_client = GatewayLLMClient(GatewayConfig(offline=True))
    with pytest.raises(CassetteMismatchError):
        await missing_client.complete([{"role": "user", "content": "nothing"}])
    await client.aclose()
    await missing_client.aclose()


def test_snapshot_store_deep_isolation_and_restore() -> None:
    sandbox = StatefulSandbox({"users": [{"id": 1, "name": "alice"}]})
    initial_hash = sandbox.get_data_hash()
    record = sandbox.snapshot(step_index=0)
    assert isinstance(record, SnapshotRecord)
    assert record.step_index == 0
    assert record.state_hash == initial_hash
    assert sandbox.get_data_hash() == initial_hash

    sandbox.state["users"].append({"id": 2, "name": "bob"})
    sandbox.state["users"][0]["name"] = "mutated"
    assert sandbox.get_data_hash() != initial_hash

    restored = sandbox.restore(record.snapshot_id)
    assert restored == {"users": [{"id": 1, "name": "alice"}]}
    assert sandbox.get_data_hash() == initial_hash
    restored["users"][0]["name"] = "after-restore-mutation"
    sandbox.state["users"].append({"id": 9, "name": "temp"})
    assert sandbox.store.restore(record.snapshot_id) == {"users": [{"id": 1, "name": "alice"}]}

    store = SnapshotStore()
    mutable = {"items": [{"id": "a", "value": 1}]}
    stored = store.create_snapshot(mutable, snapshot_id="manual")
    mutable["items"][0]["value"] = 999
    assert stored.snapshot_id == "manual"
    assert store.restore("manual")["items"][0]["value"] == 1
    assert len(store) == 1 and "manual" in store
    assert store.latest() == stored
    with pytest.raises(KeyError):
        store.restore("missing")


def test_compute_state_diff_is_row_level_and_deterministic() -> None:
    expected = {
        "users": [
            {"id": 1, "name": "alice", "role": "member"},
            {"id": 2, "name": "bob", "role": "member"},
        ],
        "orders": [{"order_id": "o1", "total": 10}],
    }
    actual = {
        "users": [
            {"id": 1, "name": "alice", "role": "admin"},
            {"id": 3, "name": "carol", "role": "member"},
        ],
        "orders": [{"order_id": "o1", "total": 10}],
    }
    diff = compute_state_diff(expected, actual)
    assert len(diff) == 3
    assert [(entry.kind, entry.table, entry.row_id) for entry in diff.entries] == [
        ("changed", "users", "1"),
        ("removed", "users", "2"),
        ("added", "users", "3"),
    ]
    changed = diff.changed[0]
    assert isinstance(changed, StateDiffEntry)
    assert changed.changed_fields == ("role",)
    assert changed.expected["role"] == "member"
    assert changed.actual["role"] == "admin"
    assert diff.removed[0].expected["name"] == "bob"
    assert diff.added[0].actual["name"] == "carol"
    assert compute_state_diff(actual, actual).is_empty
    assert diff == compute_state_diff(expected, actual)


def test_deterministic_fault_reproducibility_and_hooks() -> None:
    cases = [
        ChaosCase(fault_type=FaultType.TIMEOUT, tool_name="search", phase="before"),
        ChaosCase(
            fault_type=FaultType.CORRUPTED_PAYLOAD,
            tool_name="write_db",
            phase="after",
        ),
    ]
    payload = {"rows": [{"id": 1, "status": "committed"}], "count": 1}

    def run(seed: str) -> tuple[DeterministicFaultInjector, tuple[Any, ...]]:
        injector = DeterministicFaultInjector(seed, chaos_cases=cases)
        before_hook = injector.before_hook
        after_hook = injector.after_hook
        assert isinstance(before_hook, BeforeToolCallHook)
        assert isinstance(after_hook, AfterToolCallHook)
        first = before_hook("task-1", 0, "search")
        second = after_hook("task-1", 1, "write_db", result=payload)
        return injector, (first, second)

    injector_one, events_one = run("seed-alpha")
    injector_two, events_two = run("seed-alpha")
    assert events_one == events_two
    before_event, after_event = events_one
    assert before_event is not None and after_event is not None
    assert before_event.fault_type is FaultType.TIMEOUT
    assert before_event.attempt == 1
    assert before_event.commit_status == "not_committed"
    assert before_event.http_status is None and before_event.retryable is True
    assert after_event.fault_type is FaultType.CORRUPTED_PAYLOAD
    assert after_event.commit_status == "committed"
    assert after_event.retryable is False
    assert after_event.corrupted_payload != payload
    assert after_event.corrupted_payload == injector_one.events[1].corrupted_payload
    assert payload == {"rows": [{"id": 1, "status": "committed"}], "count": 1}

    other_injector = DeterministicFaultInjector(
        "seed-beta",
        chaos_cases=[
            ChaosCase(
                fault_type=FaultType.RATE_LIMIT_429,
                tool_name="search",
                phase="before",
                probability=0.0,
            )
        ],
    )
    assert other_injector.before_tool_call("task-1", 0, "search") is None


def test_fault_injector_cursor_restore_replays_identical_sequence() -> None:
    cases = [
        ChaosCase(fault_type=FaultType.HTTP_503, tool_name="fetch", phase="before"),
        ChaosCase(
            fault_type=FaultType.CORRUPTED_PAYLOAD,
            tool_name="commit",
            phase="after",
        ),
    ]
    injector = DeterministicFaultInjector("replay-seed", chaos_cases=cases)
    cursor_text = injector.cursor_json()
    assert json.loads(cursor_text) == injector.snapshot_cursor()
    first_before = injector.before_tool_call("t", 0, "fetch")
    first_after = injector.after_tool_call("t", 1, "commit", result={"ok": "value"})
    assert first_before is not None and first_after is not None
    expected_events = injector.events
    assert len(expected_events) == 2

    injector.restore_cursor(json.loads(cursor_text))
    assert injector.events == ()
    replayed_before = injector.before_tool_call("t", 0, "fetch")
    replayed_after = injector.after_tool_call("t", 1, "commit", result={"ok": "value"})
    assert replayed_before == first_before
    assert replayed_after == first_after
    assert injector.events == expected_events


def test_fault_injector_default_probability_and_other_fault_types() -> None:
    always = DeterministicFaultInjector(
        "always-seed",
        fault_probability=1.0,
        default_fault_type=FaultType.RATE_LIMIT_429,
    )
    event = always.before_tool_call("t", 3, "tool")
    assert event is not None
    assert event.fault_type is FaultType.RATE_LIMIT_429
    assert event.http_status == 429
    assert event.retryable is True

    after_only = DeterministicFaultInjector(
        "after-seed",
        chaos_cases=[
            ChaosCase(
                fault_type=FaultType.CORRUPTED_PAYLOAD,
                tool_name="db",
                phase="after",
            )
        ],
    )
    assert after_only.before_tool_call("t", 0, "db") is None
    after = after_only.after_tool_call("t", 0, "db", result={"status": "saved"})
    assert after is not None and after.commit_status == "committed"
    assert after.corrupted_payload != {"status": "saved"}
