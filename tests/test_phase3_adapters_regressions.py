"""Phase 3 Fix Batch 1 regression tests for adapters (T-015)."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import traceback
from typing import Any

import httpx
import pytest

from agent_eval_workbench import adapters as ad
from agent_eval_workbench.adapters.base import normalize_tool_call
from agent_eval_workbench.security import REDACTED_TOKEN

OPAQUE_MARKER = "SYNTH_OPAQUE_MARKER"


def _request(**overrides: Any) -> ad.StepRequest:
    data: dict[str, Any] = {
        "type": "step_request",
        "task_id": "task-1",
        "step_index": 0,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [],
        "metadata": {},
    }
    data.update(overrides)
    return ad.StepRequest.model_validate(data)


def _assert_traceback_redacted(exc: BaseException) -> None:
    rendered = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    assert OPAQUE_MARKER not in rendered
    assert REDACTED_TOKEN in str(exc)


def test_http_error_structured_redaction_for_step_and_healthz() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"api_key": OPAQUE_MARKER}})

    adapter = ad.SubprocessHttpAdapter(
        "http://agent.local", transport=httpx.MockTransport(handler), timeout_s=1.0
    )
    with pytest.raises(ad.AdapterHTTPError) as step_error:
        adapter.step(_request())
    _assert_traceback_redacted(step_error.value)
    assert "HTTP 503" in str(step_error.value)
    assert step_error.value.__cause__ is None
    assert step_error.value.__context__ is None

    with pytest.raises(ad.AdapterHTTPError) as health_error:
        adapter.healthz()
    _assert_traceback_redacted(health_error.value)
    assert "GET /healthz failed with HTTP 503" in str(health_error.value)
    assert health_error.value.__cause__ is None
    assert health_error.value.__context__ is None
    adapter.close()


def test_normalize_tool_call_prefers_call_id_and_redacts_arguments() -> None:
    call = {
        "id": "fc_item",
        "call_id": "call_exchange",
        "type": "function",
        "function": {
            "name": "lookup",
            "arguments": json.dumps({"api_key": OPAQUE_MARKER, "query": "ok"}),
        },
    }
    normalized = normalize_tool_call(call)
    assert normalized is not None
    assert normalized["id"] == "call_exchange"
    assert normalized["call_id"] == "call_exchange"
    assert OPAQUE_MARKER not in normalized["function"]["arguments"]
    function_args = json.loads(normalized["function"]["arguments"])
    assert function_args["api_key"] == REDACTED_TOKEN
    assert function_args["query"] == "ok"
    assert normalized["arguments"]["api_key"] == REDACTED_TOKEN
    assert normalized["args"]["api_key"] == REDACTED_TOKEN

    dict_call = {
        "call_id": "call_dict",
        "id": "fc_ignored",
        "function": {"name": "lookup", "arguments": {"api_key": OPAQUE_MARKER}},
    }
    dict_normalized = normalize_tool_call(dict_call)
    assert dict_normalized is not None
    assert dict_normalized["call_id"] == "call_dict"
    assert OPAQUE_MARKER not in dict_normalized["function"]["arguments"]
    assert json.loads(dict_normalized["function"]["arguments"])["api_key"] == REDACTED_TOKEN

    invalid_call = {
        "id": "fc_old",
        "function": {"name": "lookup", "arguments": "not-json {broken"},
    }
    invalid_normalized = normalize_tool_call(invalid_call)
    assert invalid_normalized is not None
    assert invalid_normalized["call_id"] == "fc_old"
    assert OPAQUE_MARKER not in invalid_normalized["function"]["arguments"]
    assert invalid_normalized["function"]["arguments"] == "not-json {broken"


ECHO_CHILD = r"""
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    request = json.loads(line)
    response = {"type": "step_response", "content": json.dumps(request)}
    sys.stdout.write(json.dumps(response) + "\n")
    sys.stdout.flush()
"""


def test_stdio_and_http_strip_reasoning_effort_and_redact_request_payload() -> None:
    metadata = {
        "reasoning_effort": "high",
        "temperature": 0.0,
        "nested": {"reasoning_effort": "low", "keep": True},
        "api_key": OPAQUE_MARKER,
    }
    stdio = ad.SubprocessStdioAdapter(
        [sys.executable, "-c", ECHO_CHILD], timeout_s=2.0, model_name="echo-child"
    )
    response = stdio.step(_request(metadata=metadata))
    echoed_raw = response.content or "{}"
    assert OPAQUE_MARKER not in echoed_raw
    echoed = json.loads(echoed_raw)
    assert "reasoning_effort" not in echoed["metadata"]
    assert "reasoning_effort" not in echoed["metadata"]["nested"]
    assert echoed["metadata"]["nested"] == {"keep": True}
    assert echoed["metadata"]["temperature"] == 0.0
    assert echoed["metadata"]["api_key"] == REDACTED_TOKEN
    stdio.close()

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"type": "step_response", "content": "ok"})

    http_adapter = ad.SubprocessHttpAdapter(
        "http://agent.local", transport=httpx.MockTransport(handler), timeout_s=1.0
    )
    assert http_adapter.step(_request(metadata=metadata)).content == "ok"
    body = captured[0]
    assert "reasoning_effort" not in body["metadata"]
    assert "reasoning_effort" not in body["metadata"]["nested"]
    assert body["metadata"]["nested"] == {"keep": True}
    assert body["metadata"]["api_key"] == REDACTED_TOKEN
    assert OPAQUE_MARKER not in json.dumps(body)
    http_adapter.close()


def test_callable_and_openai_agents_invoke_side_effect_once_on_key_error() -> None:
    callable_calls: list[str] = []

    def callable_agent(request: ad.StepRequest) -> dict[str, Any]:
        callable_calls.append(request.task_id)
        raise KeyError("missing-key-after-mutation")

    callable_adapter = ad.CallableAgentAdapter(callable_agent, model_name="side-callable")
    with pytest.raises(ad.AdapterError) as sync_error:
        callable_adapter.step(_request())
    assert "missing-key-after-mutation" in str(sync_error.value)
    assert callable_calls == ["task-1"]

    callable_calls.clear()
    with pytest.raises(ad.AdapterError):
        asyncio.run(callable_adapter.astep(_request()))
    assert callable_calls == ["task-1"]

    runner_calls: list[str] = []

    def runner(request: ad.StepRequest) -> dict[str, Any]:
        runner_calls.append(request.task_id)
        raise KeyError("runner-mutation-key-error")

    agents_adapter = ad.OpenAIAgentsAdapter(runner, model_name="side-agents")
    with pytest.raises(ad.AdapterError) as agents_error:
        agents_adapter.step(_request())
    assert "runner-mutation-key-error" in str(agents_error.value)
    assert runner_calls == ["task-1"]

    runner_calls.clear()
    with pytest.raises(ad.AdapterError):
        asyncio.run(agents_adapter.astep(_request()))
    assert runner_calls == ["task-1"]


def test_stdio_large_write_to_sleeping_child_times_out_promptly() -> None:
    adapter = ad.SubprocessStdioAdapter(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_s=0.05,
        model_name="sleep-child",
    )
    big_request = _request(messages=[{"role": "user", "content": "x" * 1_000_000}])
    started = time.monotonic()
    with pytest.raises(TimeoutError) as error:
        adapter.step(big_request)
    elapsed = time.monotonic() - started
    assert "timed out" in str(error.value)
    assert elapsed < 0.35
    assert adapter._process is None


def test_stdio_drains_large_stderr_without_deadlock() -> None:
    script = r"""
import json, sys
sys.stderr.write("e" * 200000)
sys.stderr.flush()
line = sys.stdin.readline()
json.loads(line)
sys.stdout.write(json.dumps({"type": "step_response", "content": "after-stderr"}) + "\n")
sys.stdout.flush()
"""
    adapter = ad.SubprocessStdioAdapter(
        [sys.executable, "-c", script], timeout_s=2.0, model_name="stderr-child"
    )
    started = time.monotonic()
    response = adapter.step(_request())
    assert response.content == "after-stderr"
    assert time.monotonic() - started < 1.5
    adapter.close()
