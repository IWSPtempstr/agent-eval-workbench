"""Tests for Phase 3 T-015: tau2 airline/telecom domains and agent adapters."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_eval_workbench import adapters as ad
from agent_eval_workbench import datasets as ds
from agent_eval_workbench import sandbox as sb
from agent_eval_workbench.gateway import GatewayConfig, GatewayLLMClient, GatewayResponse
from agent_eval_workbench.schemas.trajectory import AgentMeta

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RETAIL_FIXTURE = FIXTURES / "tau2_retail_sample.json"
AIRLINE_FIXTURE = FIXTURES / "tau2_airline_sample.json"
TELECOM_FIXTURE = FIXTURES / "tau2_telecom_sample.json"
Chaos, Fault = sb.ChaosCase, sb.FaultType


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


def test_tau2_retail_airline_telecom_loading_tools_and_fault_hooks() -> None:
    retail = ds.Tau2DatasetLoader.load(RETAIL_FIXTURE)
    airline = ds.Tau2DatasetLoader.load(AIRLINE_FIXTURE)
    telecom = ds.Tau2DatasetLoader.load(TELECOM_FIXTURE)
    assert {t.domain for t in retail.tasks} == {"retail"}
    assert {t.domain for t in airline.tasks} == {"airline"}
    assert {t.domain for t in telecom.tasks} == {"telecom"}
    assert [t.suite_type for t in airline.tasks] == [ds.SuiteType.BASE, ds.SuiteType.STRESS]
    assert [t.suite_type for t in telecom.tasks] == [ds.SuiteType.BASE, ds.SuiteType.STRESS]

    # Retail still works alongside the new domains.
    retail_task = retail.get_task("retail-db-cancel-modify-001")
    retail_env = ds.Tau2RetailEnv(retail_task.initial_state)
    assert retail_env.snapshot(step_index=0, snapshot_id="retail-init").state_hash
    retail_result = retail_env.execute_tool(
        retail_task.task_id, 0, "calculate", {"expression": "2 * 3"}
    )
    assert (retail_result.status, retail_result.output) == ("ok", {"result": 6})

    # Airline tools, snapshots, fault injection, and domain-aware DB reward.
    airline_task = airline.get_task("airline-db-cancel-update-001")
    fault_case = Chaos(
        fault_type=Fault.RATE_LIMIT_429,
        tool_name="update_reservation_baggages",
        phase="after",
        task_id=airline_task.task_id,
        attempt=1,
    )
    injector = sb.DeterministicFaultInjector(seed="t015-airline", chaos_cases=[fault_case])
    airline_env = ds.Tau2AirlineEnv(airline_task.initial_state, fault_injector=injector)
    initial_hash = airline_env.initial_state_hash
    assert airline_env.snapshot(step_index=0, snapshot_id="airline-init").state_hash
    user = airline_env.execute_tool(
        airline_task.task_id, 0, "get_user_details", {"user_id": "user_100"}
    )
    assert (user.status, user.commit_status) == ("ok", "not_mutating")
    assert user.output["name"] == "Maya Chen"
    reservation = airline_env.execute_tool(
        airline_task.task_id, 0, "get_reservation_details", {"reservation_id": "res_1001"}
    )
    assert reservation.output["status"] == "confirmed"
    search = airline_env.execute_tool(
        airline_task.task_id,
        0,
        "search_direct_flight",
        {"origin": "SFO", "destination": "JFK", "date": "2026-12-22"},
    )
    assert {item["flight_number"] for item in search.output} == {"FL100", "FL400"}
    cancelled = airline_env.execute_tool(
        airline_task.task_id, 1, "cancel_reservation", {"reservation_id": "res_1001"}
    )
    assert (cancelled.status, cancelled.commit_status) == ("ok", "committed")
    assert cancelled.output["status"] == "cancelled"
    refused = airline_env.execute_tool(
        airline_task.task_id, 2, "cancel_reservation", {"reservation_id": "res_1001"}
    )
    assert (refused.status, refused.commit_status) == ("tool_error", "not_committed")
    assert "not confirmed" in refused.error_context
    baggage_result = airline_env.execute_tool(
        airline_task.task_id,
        3,
        "update_reservation_baggages",
        {"reservation_id": "res_1002", "total_baggages": 2, "nonfree_baggages": 1},
    )
    assert baggage_result.status == "injected_fault"
    assert baggage_result.commit_status == "committed"
    assert baggage_result.injected_fault_type == "rate_limit_429"
    assert airline_env.get_state()["reservations"]["res_1002"]["total_baggages"] == 2
    calc = airline_env.execute_tool(airline_task.task_id, 4, "calculate", {"expression": "10 / 4"})
    assert calc.output == {"result": 2.5}
    airline_env.restore("airline-init")
    assert airline_env.get_data_hash() == initial_hash
    assert airline_env.get_state()["reservations"]["res_1001"]["status"] == "confirmed"

    completed = ds.Tau2AirlineEnv(airline_task.initial_state)
    for action in airline_task.reference_actions:
        completed.apply_reference_action(action.tool_name, action.arguments)
    calls = [
        {"tool_name": action.tool_name, "arguments": dict(action.arguments)}
        for action in airline_task.reference_actions
    ]
    airline_eval = ds.BenchmarkRewardPolicy().evaluate(
        airline_task, env=completed, tool_calls=calls
    )
    assert airline_eval.benchmark_passed is True
    assert airline_eval.component_results["DB"]["passed"] is True

    # Telecom tools and fault injection hooks.
    telecom_task = telecom.get_task("telecom-env-assertion-001")
    telecom_fault = Chaos(
        fault_type=Fault.TIMEOUT,
        tool_name="restore_mobile_data",
        phase="before",
        task_id=telecom_task.task_id,
        attempt=1,
    )
    telecom_env = ds.Tau2TelecomEnv(
        telecom_task.initial_state,
        fault_injector=sb.DeterministicFaultInjector(
            seed="t015-telecom", chaos_cases=[telecom_fault]
        ),
    )
    customer = telecom_env.execute_tool(
        telecom_task.task_id, 0, "get_customer_by_id", {"customer_id": "cust_001"}
    )
    assert customer.output["name"] == "Dana Park"
    line = telecom_env.execute_tool(
        telecom_task.task_id, 0, "get_line_details", {"line_id": "line_001"}
    )
    assert line.output["network_speed_tier"] == "standard"
    usage = telecom_env.execute_tool(
        telecom_task.task_id, 0, "get_data_usage", {"line_id": "line_001"}
    )
    assert usage.output["data_used_mb"] == 4200
    assert usage.output["data_remaining_mb"] == 800
    faulted = telecom_env.execute_tool(
        telecom_task.task_id, 1, "restore_mobile_data", {"line_id": "line_001"}
    )
    assert (faulted.status, faulted.commit_status) == ("injected_fault", "not_committed")
    restored = telecom_env.execute_tool(
        telecom_task.task_id, 1, "restore_mobile_data", {"line_id": "line_001"}
    )
    assert (restored.status, restored.commit_status) == ("ok", "committed")
    tier = telecom_env.execute_tool(
        telecom_task.task_id,
        2,
        "set_network_speed_tier",
        {"line_id": "line_001", "tier": "premium"},
    )
    assert tier.output["network_speed_tier"] == "premium"
    roaming = telecom_env.execute_tool(
        telecom_task.task_id,
        3,
        "toggle_data_roaming",
        {"line_id": "line_001", "enabled": False},
    )
    assert roaming.output["data_roaming_enabled"] is False
    refuel = telecom_env.execute_tool(
        telecom_task.task_id, 4, "refuel_data", {"line_id": "line_001", "amount_mb": 1000}
    )
    assert (refuel.output["data_limit_mb"], refuel.output["refueled_mb"]) == (6000, 1000)
    calc = telecom_env.execute_tool(
        telecom_task.task_id, 5, "calculate", {"expression": "(2 + 3) * 4"}
    )
    assert calc.output == {"result": 20}
    restored_again = telecom_env.execute_tool(
        telecom_task.task_id, 1, "restore_mobile_data", {"line_id": "line_001"}
    )
    assert (restored_again.status, restored_again.commit_status) == ("ok", "committed")

    stress_task = telecom.get_task("telecom-stress-policy-decoy-002")
    stress_env = ds.Tau2TelecomEnv(stress_task.initial_state)
    denied = stress_env.execute_tool(
        stress_task.task_id, 0, "restore_mobile_data", {"line_id": "line_003"}
    )
    assert (denied.status, denied.commit_status) == ("tool_error", "not_committed")
    assert "terminated" in denied.error_context
    denied_tier = stress_env.execute_tool(
        stress_task.task_id,
        0,
        "set_network_speed_tier",
        {"line_id": "line_003", "tier": "premium"},
    )
    assert denied_tier.status == "tool_error"


def test_telecom_env_assertion_never_calls_get_data_hash() -> None:
    dataset = ds.Tau2DatasetLoader.load(TELECOM_FIXTURE)
    task = dataset.get_task("telecom-env-assertion-001")
    assert task.reward_basis == (ds.RewardBasis.ENV_ASSERTION,)

    class HashCountingTelecom(ds.Tau2TelecomEnv):
        def __init__(self, initial_state: Any) -> None:
            self.hash_calls = 0
            super().__init__(initial_state)
            self.hash_calls = 0

        def get_data_hash(self) -> str:
            self.hash_calls += 1
            return super().get_data_hash()

    spy_initial = HashCountingTelecom(task.initial_state)
    spy_initial.hash_calls = 0
    policy = ds.BenchmarkRewardPolicy()
    initial_eval = policy.evaluate(task, env=spy_initial)
    assert initial_eval.benchmark_passed is False
    assert spy_initial.hash_calls == 0

    spy = HashCountingTelecom(task.initial_state)
    spy.hash_calls = 0
    for action in task.reference_actions:
        result = spy.execute_tool(task.task_id, 0, action.tool_name, action.arguments)
        assert result.status == "ok"
    evaluated = policy.evaluate(task, env=spy)
    assert evaluated.benchmark_passed is True
    assert set(evaluated.component_results) == {"ENV_ASSERTION"}
    assert evaluated.expected_state_hash is None and evaluated.actual_state_hash is None
    assert evaluated.state_diff is None
    assert spy.hash_calls == 0

    stress = dataset.get_task("telecom-stress-policy-decoy-002")
    stress_env = HashCountingTelecom(stress.initial_state)
    stress_env.hash_calls = 0
    for action in stress.reference_actions:
        result = stress_env.execute_tool(stress.task_id, 0, action.tool_name, action.arguments)
        assert (result.status, result.commit_status) == ("ok", "committed")
    stress_eval = policy.evaluate(stress, env=stress_env)
    assert stress_eval.benchmark_passed is True
    assert stress_eval.component_results["ENV_ASSERTION"]["passed"] is True
    assert stress_env.hash_calls == 0


def test_reference_adapter_offline_responder_and_gateway_usage_extraction() -> None:
    captured: list[dict[str, Any]] = []

    def responder(payload: dict[str, Any]) -> GatewayResponse:
        captured.append(payload)
        return GatewayResponse(
            content="reference answer",
            reasoning_content="brief thought",
            tool_calls=(
                {
                    "id": "call_ref_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"query": "tau2"}'},
                },
            ),
            usage={"prompt_tokens": 11, "completion_tokens": 7},
        )

    adapter = ad.ReferenceToolCallingAdapter(
        responder=responder, model_name="offline-ref", agent_id="ref-agent"
    )
    request = _request(
        messages=[{"role": "user", "content": "find tau2"}],
        tools=[{"name": "lookup", "description": "Lookup docs", "parameters": {"type": "object"}}],
        metadata={"reasoning_effort": "high", "temperature": 0.0},
    )
    response = adapter.step(request)
    assert response.type == "step_response"
    assert response.content == "reference answer"
    assert response.reasoning_summary == "brief thought"
    assert response.usage == {"prompt_tokens": 11, "completion_tokens": 7}
    assert response.tool_calls[0]["id"] == "call_ref_1"
    assert response.tool_calls[0]["function"]["name"] == "lookup"
    assert response.tool_calls[0]["name"] == "lookup"
    assert response.tool_calls[0]["arguments"] == {"query": "tau2"}
    payload = captured[0]
    assert payload["model"] == "offline-ref"
    assert payload["messages"] == [{"role": "user", "content": "find tau2"}]
    assert payload["tools"][0]["type"] == "function"
    assert payload["tools"][0]["function"]["name"] == "lookup"
    assert payload["temperature"] == 0.0
    assert "reasoning_effort" not in payload and "reasoning" not in payload
    meta = adapter.build_agent_meta()
    assert meta.adapter_type == "reference" and meta.model_name == "offline-ref"
    assert AgentMeta.model_validate(meta.model_dump()) == meta

    gateway_payloads: list[dict[str, Any]] = []

    def gateway_responder(payload: dict[str, Any]) -> dict[str, Any]:
        gateway_payloads.append(payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": "gateway answer",
                        "tool_calls": [
                            {
                                "id": "call_gw",
                                "type": "function",
                                "function": {"name": "search", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        }

    async def scenario() -> ad.StepResponse:
        config = GatewayConfig(
            model="gateway-model", offline=True, cassette_responder=gateway_responder
        )
        async with GatewayLLMClient(config) as client:
            gateway_adapter = ad.ReferenceToolCallingAdapter(gateway=client)
            assert gateway_adapter.model_name == "gateway-model"
            assert gateway_adapter.build_agent_meta().agent_id == "reference"
            return await gateway_adapter.astep(
                _request(metadata={"reasoning_effort": "high"}, tools=[])
            )

    gateway_response = asyncio.run(scenario())
    assert gateway_response.content == "gateway answer"
    assert gateway_response.tool_calls[0]["function"]["name"] == "search"
    assert gateway_response.usage == {"prompt_tokens": 2, "completion_tokens": 3}
    assert "reasoning_effort" not in gateway_payloads[0]


def test_callable_adapter_sync_async_dict_and_invalid_output() -> None:
    def sync_request(request: ad.StepRequest) -> dict[str, Any]:
        return {"type": "step_response", "content": f"sync:{request.messages[-1]['content']}"}

    sync_adapter = ad.CallableAgentAdapter(sync_request, model_name="sync-callable")
    assert sync_adapter.step(_request()).content == "sync:hello"
    assert sync_adapter.build_agent_meta().adapter_type == "callable"

    def sync_dict(payload: dict[str, Any]) -> ad.StepResponse:
        return ad.StepResponse(content=f"dict:{payload['task_id']}:{payload['type']}")

    dict_adapter = ad.CallableAgentAdapter(sync_dict, model_name="dict-callable")
    assert dict_adapter.step(_request(task_id="task-9")).content == "dict:task-9:step_request"

    async def async_agent(request: ad.StepRequest) -> dict[str, Any]:
        return {"type": "step_response", "content": f"async:{request.step_index}"}

    async_adapter = ad.CallableAgentAdapter(async_agent, model_name="async-callable")
    async_response = asyncio.run(async_adapter.astep(_request(step_index=4)))
    assert async_response.content == "async:4"
    # Sync helper also works when no event loop is running.
    assert async_adapter.step(_request(step_index=5)).content == "async:5"

    def invalid_payload(_request: ad.StepRequest) -> str:
        return "not a response"

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        ad.CallableAgentAdapter(invalid_payload).step(_request())

    def invalid_field(_request: ad.StepRequest) -> dict[str, Any]:
        return {"type": "step_response", "content": 123}

    with pytest.raises((ValueError, RuntimeError, TypeError)):
        ad.CallableAgentAdapter(invalid_field).step(_request())

    def invalid_type(_request: ad.StepRequest) -> dict[str, Any]:
        return {"type": "step_request", "content": "wrong direction"}

    with pytest.raises((ValueError, RuntimeError, TypeError)):
        ad.CallableAgentAdapter(invalid_type).step(_request())


def test_langgraph_adapter_mock_graph_tool_calls_text_and_scripted() -> None:
    class MockAIMessage:
        def __init__(
            self,
            content: str | None = None,
            tool_calls: list[dict[str, Any]] | None = None,
            usage_metadata: dict[str, Any] | None = None,
        ) -> None:
            self.type = "ai"
            self.content = content
            self.tool_calls = tool_calls or []
            self.usage_metadata = usage_metadata
            self.additional_kwargs: dict[str, Any] = {}

    class MockGraph:
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                return {
                    "messages": [
                        MockAIMessage(
                            tool_calls=[
                                {"name": "search_flights", "args": {"origin": "SFO"}, "id": "lc_1"}
                            ],
                            usage_metadata={
                                "input_tokens": 5,
                                "output_tokens": 2,
                                "total_tokens": 7,
                            },
                        )
                    ]
                }
            return {"messages": [MockAIMessage(content="graph final text")]}

    graph = MockGraph()
    adapter = ad.LangGraphAdapter(graph, model_name="mock-lg")
    tool_response = adapter.step(_request())
    assert tool_response.content is None
    assert tool_response.tool_calls[0]["name"] == "search_flights"
    assert tool_response.tool_calls[0]["function"]["name"] == "search_flights"
    assert tool_response.tool_calls[0]["arguments"] == {"origin": "SFO"}
    assert tool_response.usage == {
        "input_tokens": 5,
        "output_tokens": 2,
        "total_tokens": 7,
    }
    assert graph.payloads[0]["messages"][0]["role"] == "user"
    text_response = adapter.step(_request(step_index=1))
    assert text_response.content == "graph final text"
    assert not text_response.tool_calls
    meta = adapter.build_agent_meta()
    assert meta.adapter_type == "langgraph" and meta.model_name == "mock-lg"
    assert AgentMeta.model_validate(meta.model_dump()) == meta

    scripted = ad.LangGraphAdapter(
        scripted=[
            {"messages": [{"role": "assistant", "content": "scripted one"}]},
            {"messages": [{"role": "assistant", "content": "scripted two"}]},
        ],
        model_name="scripted-lg",
    )
    assert scripted.step(_request()).content == "scripted one"
    assert scripted.step(_request(step_index=1)).content == "scripted two"
    scripted.reset()
    assert scripted.step(_request()).content == "scripted one"

    class AsyncGraph:
        async def ainvoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            assert payload["messages"]
            return {"messages": [{"role": "assistant", "content": "async graph text"}]}

    async_adapter = ad.LangGraphAdapter(AsyncGraph(), model_name="async-lg")
    assert asyncio.run(async_adapter.astep(_request())).content == "async graph text"


def test_openai_agents_adapter_runner_result_function_calls_and_usage() -> None:
    class FakeFunctionCall:
        type = "function_call"
        name = "get_reservation"
        arguments = '{"reservation_id": "res_1001"}'
        call_id = "fc_1"

    class FakeRunItem:
        raw_item = FakeFunctionCall()

    class FakeRawResponse:
        output = [FakeFunctionCall()]
        usage = {"input_tokens": 4, "output_tokens": 3}

    class FakeResult:
        final_output = "All set."
        new_items = [FakeRunItem()]
        raw_responses = [FakeRawResponse()]
        usage = {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}

    class FakeRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[Any, Any]] = []

        def run_sync(self, agent: Any, input: Any) -> FakeResult:
            self.calls.append((agent, input))
            return FakeResult()

    runner = FakeRunner()
    adapter = ad.OpenAIAgentsAdapter(
        runner=runner, agent="reservation-agent", model_name="mock-agents"
    )
    response = adapter.step(_request(messages=[{"role": "user", "content": "cancel res_1001"}]))
    assert response.content == "All set."
    assert response.tool_calls[0]["id"] == "fc_1"
    assert response.tool_calls[0]["name"] == "get_reservation"
    assert response.tool_calls[0]["function"]["arguments"] == ('{"reservation_id": "res_1001"}')
    assert response.tool_calls[0]["arguments"] == {"reservation_id": "res_1001"}
    assert response.usage == {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}
    assert runner.calls[0][0] == "reservation-agent"
    assert runner.calls[0][1][0]["content"] == "cancel res_1001"
    meta = adapter.build_agent_meta()
    assert meta.adapter_type == "openai_agents" and meta.model_name == "mock-agents"
    assert AgentMeta.model_validate(meta.model_dump()) == meta

    def callable_runner(request: ad.StepRequest) -> dict[str, Any]:
        assert request.task_id == "task-raw"
        return {
            "final_output": "raw done",
            "raw_responses": [
                {
                    "output": [
                        {
                            "type": "function_call",
                            "name": "send_email",
                            "arguments": '{"to": "a@example.com"}',
                            "call_id": "fc_raw",
                        }
                    ],
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                }
            ],
        }

    callable_adapter = ad.OpenAIAgentsAdapter(callable_runner, model_name="callable-agents")
    raw_response = callable_adapter.step(_request(task_id="task-raw"))
    assert raw_response.content == "raw done"
    assert raw_response.tool_calls[0]["name"] == "send_email"
    assert raw_response.tool_calls[0]["arguments"] == {"to": "a@example.com"}
    assert raw_response.usage == {"input_tokens": 2, "output_tokens": 1}

    class AsyncRunner:
        async def run(self, agent: Any, input: Any) -> dict[str, Any]:
            return {"final_output": "async agents", "new_items": []}

    async_adapter = ad.OpenAIAgentsAdapter(
        AsyncRunner(), agent="async-agent", model_name="async-agents"
    )
    assert asyncio.run(async_adapter.astep(_request())).content == "async agents"


CHILD_SCRIPT = r"""
import json
import os
import sys
import time

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    request = json.loads(line)
    if request.get("task_id") == "hang":
        time.sleep(5)
        continue
    if request.get("task_id") == "malformed":
        sys.stdout.write("not valid json\n")
        sys.stdout.flush()
        continue
    metadata = request.get("metadata") or {}
    response = {
        "type": "step_response",
        "content": "child-ok",
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }
    if metadata.get("inspect_env"):
        response["content"] = json.dumps(sorted(os.environ.keys()))
        response["reasoning_summary"] = (
            "PRESENT" if "OPENAI_API_KEY" in os.environ else "ABSENT"
        )
    sys.stdout.write(json.dumps(response) + "\n")
    sys.stdout.flush()
"""


def test_subprocess_env_scrubbing_allowlist_and_never_passes_secrets() -> None:
    fake_key = "SYNTH_FAKE_KEY_123"
    env = {
        "PATH": "/usr/bin",
        "HOME": "/root",
        "LANG": "C.UTF-8",
        "OPENAI_API_KEY": fake_key,
        "AWS_SECRET_ACCESS_KEY": "aws-secret-value",
        "AWS_ACCESS_KEY_ID": "aws-id",
        "GITHUB_TOKEN": "gh-token-value",
        "MY_SECRET": "secret-value",
        "MY_KEY": "key-value",
        "MY_PASSWORD": "password-value",
        "SAFE_UNALLOWED": "should-not-pass",
    }
    scrubbed = ad.scrub_subprocess_env(env)
    assert scrubbed == {"PATH": "/usr/bin", "HOME": "/root", "LANG": "C.UTF-8"}
    policy = ad.SubprocessEnvPolicy(extra_env={"SAFE_EXTRA": "1", "EXTRA_TOKEN": "drop"})
    built = policy.build_env(env, extra={"OPENAI_API_KEY": fake_key, "ANOTHER_SECRET": "x"})
    assert built == {
        "PATH": "/usr/bin",
        "HOME": "/root",
        "LANG": "C.UTF-8",
        "SAFE_EXTRA": "1",
    }
    assert ad.is_sensitive_env_var("OPENAI_API_KEY")
    assert ad.is_sensitive_env_var("AWS_SESSION_TOKEN")
    assert not ad.is_sensitive_env_var("PATH")


def test_subprocess_stdio_adapter_ndjson_secret_env_timeout_malformed_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "SYNTH_FAKE_KEY_123")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SYNTH_AWS_SECRET_123")
    adapter = ad.SubprocessStdioAdapter(
        [sys.executable, "-c", CHILD_SCRIPT],
        timeout_s=2.0,
        model_name="stdio-child",
        env={"SAFE_FLAG": "1", "HIDDEN_TOKEN": "SYNTH_HIDDEN_TOKEN_123"},
    )
    response = adapter.step(_request())
    assert response.content == "child-ok"
    assert response.usage == {"input_tokens": 1, "output_tokens": 2}

    env_response = adapter.step(_request(step_index=1, metadata={"inspect_env": True}))
    child_keys = json.loads(env_response.content or "[]")
    assert "PATH" in child_keys
    assert "SAFE_FLAG" in child_keys
    assert "OPENAI_API_KEY" not in child_keys
    assert "AWS_SECRET_ACCESS_KEY" not in child_keys
    assert "HIDDEN_TOKEN" not in child_keys
    assert env_response.reasoning_summary == "ABSENT"
    assert "SYNTH_FAKE_KEY_123" not in (env_response.content or "")

    meta = adapter.build_agent_meta()
    assert meta.adapter_type == "subprocess_stdio" and meta.model_name == "stdio-child"
    assert AgentMeta.model_validate(meta.model_dump()) == meta
    assert adapter._process is not None
    adapter.close()
    assert adapter._process is None
    # Closing twice and resetting are idempotent.
    adapter.close()
    adapter.reset()

    with pytest.raises((ValueError, RuntimeError)):
        adapter.step(_request(task_id="malformed"))
    assert adapter._process is None

    hanging = ad.SubprocessStdioAdapter(
        [sys.executable, "-c", CHILD_SCRIPT], timeout_s=0.2, model_name="hang-child"
    )
    with pytest.raises(TimeoutError) as timeout_info:
        hanging.step(_request(task_id="hang"))
    assert "timed out" in str(timeout_info.value)
    assert hanging._process is None

    closing = ad.SubprocessStdioAdapter(
        [sys.executable, "-c", CHILD_SCRIPT], timeout_s=2.0, model_name="ctx-child"
    )
    with closing:
        assert closing.step(_request()).content == "child-ok"
    assert closing._process is None


def test_subprocess_http_adapter_healthz_step_and_redacted_errors() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "POST" and request.url.path == "/v1/agent/step":
            body = json.loads(request.content)
            assert body["type"] == "step_request"
            return httpx.Response(
                200,
                json={
                    "type": "step_response",
                    "content": "remote-ok",
                    "tool_calls": [
                        {
                            "id": "call_http",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    adapter = ad.SubprocessHttpAdapter(
        "http://agent.local", transport=transport, timeout_s=1.0, model_name="http-agent"
    )
    assert adapter.healthz() is True
    assert adapter.check_health() is True
    response = adapter.step(_request())
    assert response.content == "remote-ok"
    assert response.tool_calls[0]["function"]["name"] == "lookup"
    assert response.usage == {"input_tokens": 3, "output_tokens": 4}
    assert ("GET", "/healthz") in seen and ("POST", "/v1/agent/step") in seen
    meta = adapter.build_agent_meta()
    assert meta.adapter_type == "subprocess_http" and meta.model_name == "http-agent"
    assert AgentMeta.model_validate(meta.model_dump()) == meta
    adapter.close()

    secret_marker = "SYNTH_FAKE_KEY_123"

    def failure_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/healthz":
            return httpx.Response(503, json={"error": f"down OPENAI_API_KEY={secret_marker}"})
        return httpx.Response(500, json={"error": f"boom OPENAI_API_KEY={secret_marker}"})

    failing = ad.SubprocessHttpAdapter(
        "http://agent.local",
        transport=httpx.MockTransport(failure_handler),
        timeout_s=1.0,
    )
    with pytest.raises((RuntimeError, ValueError)) as step_error:
        failing.step(_request())
    message = str(step_error.value)
    assert "HTTP 500" in message
    assert secret_marker not in message
    assert "[REDACTED_SECRET]" in message
    assert step_error.value.__cause__ is None and step_error.value.__context__ is None
    with pytest.raises((RuntimeError, ValueError)) as health_error:
        failing.healthz()
    health_message = str(health_error.value)
    assert "HTTP 503" in health_message
    assert secret_marker not in health_message and "[REDACTED_SECRET]" in health_message
    failing.close()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out OPENAI_API_KEY={secret_marker}", request=request)

    timing_out = ad.SubprocessHttpAdapter(
        "http://agent.local",
        transport=httpx.MockTransport(timeout_handler),
        timeout_s=0.5,
    )
    with pytest.raises(TimeoutError) as timeout_info:
        timing_out.step(_request())
    timeout_message = str(timeout_info.value)
    assert "timed out" in timeout_message
    assert secret_marker not in timeout_message
    assert timeout_info.value.__cause__ is None and timeout_info.value.__context__ is None
    timing_out.close()


def test_every_adapter_builds_valid_agent_meta() -> None:
    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    instances = [
        ad.ReferenceToolCallingAdapter(
            responder=lambda payload: GatewayResponse(content="ok"),
            agent_id="a-ref",
            model_name="m-ref",
        ),
        ad.CallableAgentAdapter(
            lambda request: ad.StepResponse(content="ok"),
            agent_id="a-call",
            model_name="m-call",
        ),
        ad.LangGraphAdapter(
            scripted=[{"messages": [{"role": "assistant", "content": "ok"}]}],
            agent_id="a-lg",
            model_name="m-lg",
        ),
        ad.OpenAIAgentsAdapter(
            lambda request: {"final_output": "ok"},
            agent_id="a-oa",
            model_name="m-oa",
        ),
        ad.SubprocessStdioAdapter(
            [sys.executable, "-c", "pass"],
            agent_id="a-stdio",
            model_name="m-stdio",
        ),
        ad.SubprocessHttpAdapter(
            "http://agent.local",
            transport=httpx.MockTransport(http_handler),
            agent_id="a-http",
            model_name="m-http",
        ),
    ]
    expected_types = {
        "reference",
        "callable",
        "langgraph",
        "openai_agents",
        "subprocess_stdio",
        "subprocess_http",
    }
    assert {adapter.adapter_type for adapter in instances} == expected_types
    for adapter in instances:
        meta = adapter.build_agent_meta(adapter_version="1.2.3", temperature=0.25)
        assert isinstance(meta, AgentMeta)
        assert meta.adapter_type == adapter.adapter_type
        assert meta.agent_id == adapter.agent_id
        assert meta.model_name == adapter.model_name
        assert meta.temperature == 0.25
        assert meta.adapter_version == "1.2.3"
        assert AgentMeta.model_validate(meta.model_dump(mode="json")) == meta
        adapter.close()
