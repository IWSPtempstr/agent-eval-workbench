"""Reference tool-calling adapter wrapping the gateway client or an offline responder."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agent_eval_workbench.adapters.base import (
    AdapterError,
    AdapterProtocolError,
    AgentAdapter,
    StepRequest,
    StepResponse,
    await_sync,
    coerce_step_request,
    message_to_mapping,
    normalize_tool_call,
    normalize_usage,
)
from agent_eval_workbench.gateway import GatewayLLMClient, GatewayResponse
from agent_eval_workbench.security import SecretRedactor

_REASONING_CONTROL_FIELDS = frozenset(
    {
        "reasoning",
        "reasoning_budget",
        "reasoning_effort",
        "reasoning_summary",
        "include_reasoning",
        "thinking",
    }
)
_ALLOWED_METADATA_OVERRIDES = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "extra_body",
)


def _strip_reasoning_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_reasoning_fields(item)
            for key, item in value.items()
            if str(key) not in _REASONING_CONTROL_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return type(value)(_strip_reasoning_fields(item) for item in value)
    return value


def _openai_messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for message in messages:
        mapping = message_to_mapping(message)
        cleaned = _strip_reasoning_fields(mapping)
        normalized.append(dict(cleaned))
    return normalized


def _openai_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            raise AdapterProtocolError("tool definitions must be mappings")
        item = copy.deepcopy(dict(tool))
        if "function" in item and isinstance(item["function"], Mapping):
            normalized.append(item)
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AdapterProtocolError("tool definition requires a function name")
        function: dict[str, Any] = {"name": name}
        for key in ("description", "parameters", "strict"):
            if key in item and item[key] is not None:
                function[key] = item[key]
        tool_type = item.get("type") if isinstance(item.get("type"), str) else "function"
        normalized.append({"type": tool_type, "function": function})
    return normalized


class ReferenceToolCallingAdapter(AgentAdapter):
    """Adapter that sends StepRequest via GatewayLLMClient or an offline responder."""

    adapter_type = "reference"

    def __init__(
        self,
        gateway: GatewayLLMClient | None = None,
        *,
        client: GatewayLLMClient | None = None,
        gateway_client: GatewayLLMClient | None = None,
        responder: Callable[[dict[str, Any]], Any] | None = None,
        offline_responder: Callable[[dict[str, Any]], Any] | None = None,
        model_name: str | None = None,
        agent_id: str = "reference",
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if sum(item is not None for item in (gateway, client, gateway_client)) > 1:
            raise ValueError("pass only one of gateway, client, or gateway_client")
        if responder is not None and offline_responder is not None:
            raise ValueError("pass either responder or offline_responder, not both")
        responder = responder if responder is not None else offline_responder
        active_gateway = next(
            (item for item in (gateway, client, gateway_client) if item is not None), None
        )
        if (
            active_gateway is not None
            and responder is None
            and callable(active_gateway)
            and not callable(getattr(active_gateway, "complete", None))
        ):
            responder = active_gateway
            active_gateway = None
        if active_gateway is None and responder is None:
            raise ValueError("ReferenceToolCallingAdapter requires gateway or responder")
        resolved_model = model_name or (
            active_gateway.config.model if active_gateway is not None else "reference-model"
        )
        super().__init__(
            agent_id=agent_id,
            model_name=resolved_model,
            adapter_version=adapter_version,
            temperature=temperature,
            system_prompt=system_prompt,
            redactor=redactor,
        )
        self.gateway = active_gateway
        self.responder = responder

    def _build_payload(self, request: StepRequest) -> dict[str, Any]:
        messages = _openai_messages(request.messages)
        payload: dict[str, Any] = {"model": self.model_name, "messages": messages}
        if request.tools:
            payload["tools"] = _openai_tools(request.tools)
        metadata = _strip_reasoning_fields(dict(request.metadata))
        if self.temperature is not None and "temperature" not in metadata:
            metadata["temperature"] = self.temperature
        for key in _ALLOWED_METADATA_OVERRIDES:
            if key in metadata and metadata[key] is not None:
                payload[key] = copy.deepcopy(metadata[key])
        return _strip_reasoning_fields(payload)

    @staticmethod
    def _response_from_outcome(outcome: Any, *, redactor: SecretRedactor) -> StepResponse:
        if isinstance(outcome, StepResponse):
            return outcome
        if isinstance(outcome, GatewayResponse):
            tool_calls = [
                normalized
                for index, call in enumerate(outcome.tool_calls)
                if (normalized := normalize_tool_call(call, index=index)) is not None
            ]
            return StepResponse(
                content=outcome.content,
                reasoning_summary=outcome.reasoning_content,
                tool_calls=tool_calls,
                usage=normalize_usage(outcome.usage),
                cost_usd=outcome.cost_usd,
            )
        if not isinstance(outcome, Mapping):
            raise AdapterProtocolError(
                f"unsupported reference response type: {type(outcome).__name__}"
            )
        if "choices" in outcome:
            choices = outcome.get("choices")
            if (
                not isinstance(choices, Sequence)
                or isinstance(choices, (str, bytes))
                or not choices
            ):
                raise AdapterProtocolError("response body has no choices")
            first = choices[0]
            message = first.get("message") if isinstance(first, Mapping) else None
            if not isinstance(message, Mapping):
                raise AdapterProtocolError("response message is missing or invalid")
            raw_calls = message.get("tool_calls")
            if raw_calls is None:
                raw_calls = []
            if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
                raise AdapterProtocolError("response tool_calls must be a list")
            tool_calls = []
            for index, call in enumerate(raw_calls):
                normalized = normalize_tool_call(call, index=index)
                if normalized is None:
                    raise AdapterProtocolError("response contains an invalid tool call")
                tool_calls.append(normalized)
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise AdapterProtocolError("response content must be a string")
            reasoning = message.get("reasoning_content", message.get("reasoning"))
            if reasoning is not None and not isinstance(reasoning, str):
                raise AdapterProtocolError("response reasoning content must be a string")
            usage = normalize_usage(outcome.get("usage"))
            return StepResponse(
                content=content or None,
                reasoning_summary=reasoning or None,
                tool_calls=tool_calls,
                usage=usage,
            )
        raw_calls = outcome.get("tool_calls") or []
        if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
            raise AdapterProtocolError("response tool_calls must be a list")
        tool_calls = [
            normalized
            for index, call in enumerate(raw_calls)
            if (normalized := normalize_tool_call(call, index=index)) is not None
        ]
        content = outcome.get("content")
        reasoning = outcome.get("reasoning_summary", outcome.get("reasoning_content"))
        error = outcome.get("error")
        if isinstance(error, str):
            error = redactor.redact_text(error)
        elif error is not None:
            error = redactor.redact_obj(error)
        return StepResponse(
            content=content if isinstance(content, str) else None,
            reasoning_summary=reasoning if isinstance(reasoning, str) else None,
            tool_calls=tool_calls,
            usage=normalize_usage(outcome.get("usage")),
            cost_usd=(
                outcome.get("cost_usd")
                if isinstance(outcome.get("cost_usd"), (int, float))
                else None
            ),
            error=error,
        )

    async def astep(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        payload = self._build_payload(request)
        if self.gateway is not None:
            messages = payload["messages"]
            overrides = {
                key: value for key, value in payload.items() if key not in {"model", "messages"}
            }
            try:
                outcome = await self.gateway.complete(messages, **overrides)
            except Exception as exc:
                if isinstance(exc, AdapterError):
                    raise
                safe = self.redactor.redact_text(str(exc))
                raise AdapterError(safe) from None
            return self._response_from_outcome(outcome, redactor=self.redactor)
        assert self.responder is not None
        try:
            outcome = self.responder(copy.deepcopy(payload))
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except Exception as exc:
            if isinstance(exc, AdapterError):
                raise
            safe = self.redactor.redact_text(str(exc))
            raise AdapterError(safe) from None
        return self._response_from_outcome(outcome, redactor=self.redactor)

    def step(self, request: StepRequest) -> StepResponse:
        return await_sync(self.astep(request))


__all__ = ["ReferenceToolCallingAdapter"]
