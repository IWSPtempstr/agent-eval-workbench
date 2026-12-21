"""Phase 1B final targeted regressions covering B-02a, B-13a, B-08a, B-05a, B-11a."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import traceback
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_eval_workbench import datasets as ds
from agent_eval_workbench.gateway import (
    CassetteMismatchError,
    GatewayConfig,
    GatewayLLMClient,
    GatewayResponse,
    InfraGatewayError,
)
from agent_eval_workbench.sandbox import (
    ChaosCase,
    DeterministicFaultInjector,
    FaultType,
)
from agent_eval_workbench.schemas.primitives import canonical_json

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tau2_retail_sample.json"
SENSITIVE_MARKER = "SYNTH-SENSITIVE-MARKER-b02a-DO-NOT-LEAK"


async def _offline_complete(outcome: Any) -> GatewayResponse:
    config = GatewayConfig(
        model="m",
        offline=True,
        cassette_responder=lambda payload: outcome,
    )
    async with GatewayLLMClient(config) as client:
        return await client.complete([{"role": "user", "content": "hi"}])


def _stream_client(
    responses: list[str], *, max_retries: int = 0
) -> tuple[GatewayLLMClient, httpx.AsyncClient, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        body = responses[min(len(calls) - 1, len(responses) - 1)]
        return httpx.Response(200, content=body.encode("utf-8"))

    config = GatewayConfig(
        model="m",
        base_url="https://gateway.test/v1",
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        max_retries=max_retries,
    )
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GatewayLLMClient(config, http_client=http_client), http_client, calls


def _partial_sse(content: str = "partial") -> str:
    event = {"choices": [{"delta": {"content": content}}]}
    return f"data: {json.dumps(event)}\n\n"


def _manifest_hash(entries: list[dict[str, Any]]) -> str:
    ordered = sorted(entries, key=lambda item: str(item.get("task_id", "")))
    return hashlib.sha256(canonical_json(ordered).encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    "outcome",
    [
        {"content": 123, "sensitive": SENSITIVE_MARKER},
        {"content": "ok", "tool_calls": [SENSITIVE_MARKER]},
        {
            "choices": [
                {
                    "message": {
                        "content": "ok",
                        "tool_calls": 5,
                        "sensitive": SENSITIVE_MARKER,
                    }
                }
            ]
        },
    ],
)
def test_b02a_invalid_offline_cassette_exception_hides_input_and_chain(
    outcome: dict[str, Any],
) -> None:
    with pytest.raises(CassetteMismatchError) as exc_info:
        asyncio.run(_offline_complete(outcome))
    exc = exc_info.value
    assert SENSITIVE_MARKER not in str(exc)
    rendered = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    assert SENSITIVE_MARKER not in rendered
    assert exc.__cause__ is None and exc.__context__ is None


@pytest.mark.parametrize(
    "outcome",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"role": "assistant"}}]},
        {"choices": [{"message": {"content": "ok", "tool_calls": 5}}]},
        {"choices": [{"message": {"content": "ok", "tool_calls": "not-list"}}]},
        {"choices": [{"message": {"tool_calls": [5]}}]},
        {"choices": [{"message": {"content": 123}}]},
        {"content": "", "tool_calls": []},
        GatewayResponse(content=None, reasoning_content=None),
    ],
)
def test_b13a_illegal_offline_cassette_structures_are_cassette_mismatch(
    outcome: Any,
) -> None:
    with pytest.raises(CassetteMismatchError):
        asyncio.run(_offline_complete(outcome))


def test_b13a_valid_text_reasoning_and_tool_only_cassette_responses() -> None:
    text = asyncio.run(_offline_complete({"choices": [{"message": {"content": "hello"}}]}))
    assert text.content == "hello" and text.tool_calls == ()
    direct = asyncio.run(_offline_complete({"content": "plain"}))
    assert direct.content == "plain"
    reasoning = asyncio.run(
        _offline_complete({"choices": [{"message": {"reasoning_content": "thought"}}]})
    )
    assert reasoning.reasoning_content == "thought" and reasoning.content is None

    calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
    ]
    tool_only = asyncio.run(
        _offline_complete({"choices": [{"message": {"content": None, "tool_calls": calls}}]})
    )
    assert tool_only.content is None and tool_only.reasoning_content is None
    assert len(tool_only.tool_calls) == 1
    assert tool_only.tool_calls[0]["id"] == "call-1"
    direct_tool = asyncio.run(_offline_complete({"tool_calls": calls}))
    assert direct_tool.content is None and direct_tool.tool_calls[0]["id"] == "call-1"


@pytest.mark.parametrize(
    "outcome",
    [
        {"tool_calls": [{}]},
        GatewayResponse(tool_calls=({},)),
        {"choices": [{"message": {"content": None, "tool_calls": [{}]}}]},
    ],
)
def test_b13a_empty_tool_call_items_rejected(outcome: Any) -> None:
    with pytest.raises(CassetteMismatchError):
        asyncio.run(_offline_complete(outcome))


@pytest.mark.parametrize(
    "error_payload",
    [
        "upstream exploded",
        '{"broken"',
        '["not", "an", "object"]',
        '"plain-string"',
        "42",
    ],
)
def test_b08a_event_error_after_partial_raises_explicit_gateway_error(
    error_payload: str,
) -> None:
    sse = _partial_sse() + f"event: error\ndata: {error_payload}\n\n"
    client, http_client, calls = _stream_client([sse], max_retries=0)
    with pytest.raises(InfraGatewayError) as exc_info:
        asyncio.run(client.complete([{"role": "user", "content": "hi"}], stream=True))
    assert "stream error event" in str(exc_info.value)
    assert exc_info.value.attempts == 1
    assert calls == [1]
    asyncio.run(http_client.aclose())


@pytest.mark.parametrize("data_payload", ["{", "[5]"])
def test_b08a_malformed_data_after_partial_without_event_error_fails(
    data_payload: str,
) -> None:
    sse = _partial_sse() + f"data: {data_payload}\n\ndata: [DONE]\n\n"
    client, http_client, calls = _stream_client([sse], max_retries=0)
    with pytest.raises(InfraGatewayError) as exc_info:
        asyncio.run(client.complete([{"role": "user", "content": "hi"}], stream=True))
    assert "malformed stream event" in str(exc_info.value)
    assert exc_info.value.attempts == 1
    assert calls == [1]
    asyncio.run(http_client.aclose())


def test_b08a_event_error_with_done_payload_after_partial_fails() -> None:
    sse = _partial_sse() + "event: error\ndata: [DONE]\n\n"
    client, http_client, calls = _stream_client([sse], max_retries=0)
    with pytest.raises(InfraGatewayError) as exc_info:
        asyncio.run(client.complete([{"role": "user", "content": "hi"}], stream=True))
    assert "stream error event" in str(exc_info.value)
    assert exc_info.value.attempts == 1
    assert calls == [1]
    asyncio.run(http_client.aclose())


@pytest.mark.parametrize("status", [429, 503])
def test_b08a_json_error_429_and_5xx_still_retry_after_partial(status: int) -> None:
    first = _partial_sse() + (
        f'event: error\ndata: {{"error": {{"message": "retry me", "status": {status}}}}}\n\n'
    )
    second = _partial_sse("recovered") + "data: [DONE]\n\n"
    client, http_client, calls = _stream_client([first, second], max_retries=1)
    result = asyncio.run(client.complete([{"role": "user", "content": "hi"}], stream=True))
    assert result.content == "recovered" and result.attempts == 2
    assert len(calls) == 2
    asyncio.run(http_client.aclose())


def test_b08a_valid_stream_still_succeeds() -> None:
    sse = (
        _partial_sse("A")
        + 'data: {"choices": [{"delta": {"content": "B"}}], "usage": {"completion_tokens": 2}}\n\n'
        + "data: [DONE]\n\n"
    )
    client, http_client, calls = _stream_client([sse], max_retries=0)
    result = asyncio.run(client.complete([{"role": "user", "content": "hi"}], stream=True))
    assert result.content == "AB" and result.attempts == 1
    assert result.ttft_ms is not None and result.tpot_ms is not None
    assert calls == [1]
    asyncio.run(http_client.aclose())


@pytest.mark.parametrize(
    ("commit_status", "expected_phrase"),
    [
        ("not_mutating", "after read-only call"),
        ("not_committed", "after failed call without commit"),
    ],
)
def test_b05a_corrupted_payload_after_message_avoids_false_after_commit(
    commit_status: str, expected_phrase: str
) -> None:
    event = DeterministicFaultInjector(
        "b05a-seed",
        chaos_cases=[
            ChaosCase(
                fault_type=FaultType.CORRUPTED_PAYLOAD,
                tool_name="tool",
                phase="after",
            )
        ],
    ).after_tool_call(
        "task",
        0,
        "tool",
        result={"ok": True},
        commit_status=commit_status,
        error_context="boom" if commit_status == "not_committed" else None,
    )
    assert event is not None
    assert "after commit" not in event.message
    assert expected_phrase in event.message


def test_b05a_corrupted_payload_after_committed_message_keeps_after_commit() -> None:
    event = DeterministicFaultInjector(
        "b05a-commit-seed",
        chaos_cases=[
            ChaosCase(
                fault_type=FaultType.CORRUPTED_PAYLOAD,
                tool_name="tool",
                phase="after",
            )
        ],
    ).after_tool_call("task", 0, "tool", result={"ok": True}, commit_status="committed")
    assert event is not None
    assert "after committed" not in event.message
    assert "after commit" in event.message


def test_b11a_roundtrip_and_repeated_subset_manifest_stability() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    by_id = {task["task_id"]: task for task in raw["tasks"]}
    base_ids = ["retail-db-cancel-modify-001", "retail-communicate-policy-002"]
    stress_id = "retail-stress-unauthorized-decoy-003"
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    base = dataset.filter_by_suite(ds.SuiteType.BASE)
    stress = dataset.filter_by_suite(ds.SuiteType.STRESS)
    expected_base = _manifest_hash([by_id[task_id] for task_id in base_ids])
    expected_stress = _manifest_hash([by_id[stress_id]])

    assert dataset.metadata.task_manifest_sha256 == _manifest_hash(raw["tasks"])
    assert base.metadata.task_manifest_sha256 == expected_base
    assert stress.metadata.task_manifest_sha256 == expected_stress
    assert [task.task_id for task in base.filter_by_suite("base").tasks] == base_ids
    assert base.filter_by_suite("base").metadata == base.metadata
    assert base.select(task_ids=base_ids).metadata == base.metadata

    roundtrips = [
        ds.Tau2Dataset.model_validate(dataset.model_dump()),
        ds.Tau2Dataset.model_validate(json.loads(dataset.model_dump_json())),
        ds.Tau2Dataset.model_validate_json(dataset.model_dump_json()),
    ]
    for roundtripped in roundtrips:
        round_base = roundtripped.filter_by_suite(ds.SuiteType.BASE)
        round_stress = roundtripped.select(suite_type="stress")
        assert round_base.metadata == base.metadata
        assert round_stress.metadata == stress.metadata
        assert round_base.metadata.task_manifest_sha256 == expected_base
        assert round_stress.metadata.task_manifest_sha256 == expected_stress
        assert round_base.filter_by_suite("base").metadata == base.metadata
        assert round_base.select(task_ids=base_ids).metadata == base.metadata
        assert [task.task_id for task in round_stress.tasks] == [stress_id]

    base_json = ds.Tau2Dataset.model_validate(json.loads(base.model_dump_json()))
    assert base_json.filter_by_suite("base").metadata == base.metadata
    assert base_json.select(task_ids=base_ids).metadata == base.metadata


def test_b11a_tampered_manifest_roundtrip_is_rejected() -> None:
    dataset = ds.Tau2DatasetLoader.load(FIXTURE)
    original = json.loads(dataset.model_dump_json())
    mutations = [
        lambda data: data["tasks"][0].__setitem__("user_instructions", "tampered"),
        lambda data: data["task_manifest"][0].__setitem__("user_instructions", "tampered"),
        lambda data: data["task_manifest"][0].__setitem__("task_id", "ghost"),
        lambda data: data["task_manifest"].pop(),
        lambda data: data["tasks"].append(copy.deepcopy(data["tasks"][0])),
        lambda data: data["metadata"].__setitem__("task_manifest_sha256", "0" * 64),
        lambda data: data["tasks"][0]["initial_state"]["orders"]["o_1001"]["items"][0].__setitem__(
            "quantity", True
        ),
    ]
    for mutate in mutations:
        candidate = copy.deepcopy(original)
        mutate(candidate)
        with pytest.raises(ValueError):
            ds.Tau2Dataset.model_validate(candidate)


@pytest.mark.parametrize("manifest", [[], None])
def test_b11a_explicit_empty_or_null_manifest_is_rejected_with_three_tasks(
    manifest: Any,
) -> None:
    data = json.loads(ds.Tau2DatasetLoader.load(FIXTURE).model_dump_json())
    assert len(data["tasks"]) == 3
    data["task_manifest"] = manifest
    with pytest.raises(ValueError):
        ds.Tau2Dataset.model_validate(data)


def test_b11a_omitted_manifest_legacy_data_roundtrips_without_explicit_empty() -> None:
    data = json.loads(ds.Tau2DatasetLoader.load(FIXTURE).model_dump_json())
    data.pop("task_manifest")
    legacy = ds.Tau2Dataset.model_validate(data)
    assert legacy.task_manifest == ()
    dumped = legacy.model_dump()
    dumped_json = json.loads(legacy.model_dump_json())
    assert "task_manifest" not in dumped and "task_manifest" not in dumped_json
    assert ds.Tau2Dataset.model_validate(dumped).model_dump() == dumped
    assert ds.Tau2Dataset.model_validate(dumped_json).model_dump() == dumped
    assert ds.Tau2Dataset.model_validate_json(legacy.model_dump_json()).model_dump() == dumped
