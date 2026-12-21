"""Zero-hard-dependency adapter for LangGraph-style compiled graphs or scripted runnables."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from agent_eval_workbench.adapters.base import (
    AdapterError,
    AdapterProtocolError,
    AgentAdapter,
    StepRequest,
    StepResponse,
    _content_to_text,
    await_sync,
    coerce_step_request,
    message_to_mapping,
    normalize_tool_call,
    normalize_usage,
)
from agent_eval_workbench.security import SecretRedactor


def _is_assistant_message(message: Any) -> bool:
    mapping = message_to_mapping(message)
    role = str(mapping.get("role") or mapping.get("type") or "").casefold()
    if role in {"assistant", "ai", "aimessage"}:
        return True
    class_name = type(message).__name__.casefold()
    return "assistant" in class_name or "aimessage" in class_name


def _select_message(messages: Sequence[Any]) -> Any:
    if not messages:
        raise AdapterProtocolError("graph result contains no messages")
    for message in reversed(messages):
        if _is_assistant_message(message):
            return message
    return messages[-1]


def _extract_usage(message: Any, outcome: Any = None) -> dict[str, Any] | None:
    mapping = message_to_mapping(message)
    for container in (mapping,):
        for key in ("usage_metadata", "usage", "token_usage"):
            normalized = normalize_usage(container.get(key))
            if normalized is not None:
                return normalized
        response_metadata = container.get("response_metadata")
        if isinstance(response_metadata, Mapping):
            for key in ("token_usage", "usage"):
                normalized = normalize_usage(response_metadata.get(key))
                if normalized is not None:
                    return normalized
    for attr in ("usage_metadata", "usage"):
        normalized = normalize_usage(getattr(message, attr, None))
        if normalized is not None:
            return normalized
    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, Mapping):
        for key in ("token_usage", "usage"):
            normalized = normalize_usage(response_metadata.get(key))
            if normalized is not None:
                return normalized
    if isinstance(outcome, Mapping):
        normalized = normalize_usage(outcome.get("usage"))
        if normalized is not None:
            return normalized
    return None


def _extract_reasoning(message: Any) -> str | None:
    mapping = message_to_mapping(message)
    for key in ("reasoning_summary", "reasoning_content", "reasoning"):
        value = mapping.get(key)
        if isinstance(value, str) and value:
            return value
    additional = mapping.get("additional_kwargs")
    if isinstance(additional, Mapping):
        for key in ("reasoning_summary", "reasoning_content", "reasoning"):
            value = additional.get(key)
            if isinstance(value, str) and value:
                return value
    for attr in ("reasoning_summary", "reasoning_content", "reasoning"):
        value = getattr(message, attr, None)
        if isinstance(value, str) and value:
            return value
    return None


def _extract_tool_calls(message: Any) -> list[dict[str, Any]]:
    mapping = message_to_mapping(message)
    raw_calls: Any = mapping.get("tool_calls")
    if not raw_calls:
        raw_calls = getattr(message, "tool_calls", None)
    if not raw_calls:
        additional = getattr(message, "additional_kwargs", None)
        if not isinstance(additional, Mapping):
            additional = mapping.get("additional_kwargs")
        if isinstance(additional, Mapping):
            raw_calls = additional.get("tool_calls")
            if raw_calls is None and isinstance(additional.get("function_call"), Mapping):
                raw_calls = [additional["function_call"]]
    if raw_calls is None:
        return []
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        raise AdapterProtocolError("message tool_calls must be a sequence")
    normalized: list[dict[str, Any]] = []
    for index, call in enumerate(raw_calls):
        item = normalize_tool_call(call, index=index)
        if item is not None:
            normalized.append(item)
    return normalized


def _convert_outcome(outcome: Any) -> StepResponse:
    if isinstance(outcome, StepResponse):
        return outcome
    if isinstance(outcome, str):
        return StepResponse(content=outcome)
    if isinstance(outcome, Mapping):
        messages = outcome.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
            message = _select_message(messages)
        elif "content" in outcome or "tool_calls" in outcome:
            message = outcome
        else:
            raise AdapterProtocolError("graph result mapping has no messages or content")
        return _message_response(message, outcome)
    if isinstance(outcome, Sequence) and not isinstance(outcome, (str, bytes)):
        message = _select_message(outcome)
        return _message_response(message, None)
    messages = getattr(outcome, "messages", None)
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        message = _select_message(messages)
    else:
        message = outcome
    return _message_response(message, outcome)


def _message_response(message: Any, outcome: Any) -> StepResponse:
    mapping = message_to_mapping(message)
    content_value = mapping.get("content")
    if content_value is None:
        content_value = getattr(message, "content", None)
    content = _content_to_text(content_value)
    tool_calls = _extract_tool_calls(message)
    reasoning = _extract_reasoning(message)
    usage = _extract_usage(message, outcome)
    if content is None and not tool_calls and reasoning is None:
        content = _content_to_text(mapping.get("text"))
    return StepResponse(
        content=content,
        reasoning_summary=reasoning,
        tool_calls=tool_calls,
        usage=usage,
    )


class LangGraphAdapter(AgentAdapter):
    """Wraps an object exposing invoke/ainvoke or a callable/list scripted runnable."""

    adapter_type = "langgraph"

    def __init__(
        self,
        graph: Any = None,
        *,
        runnable: Any = None,
        scripted: Sequence[Any] | None = None,
        agent_id: str = "langgraph",
        model_name: str = "langgraph",
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if graph is None and runnable is not None:
            graph = runnable
        if scripted is not None:
            if graph is not None:
                raise ValueError("pass either graph/runnable or scripted, not both")
            graph = list(scripted)
        if graph is None:
            raise ValueError("LangGraphAdapter requires a graph, runnable, or scripted responses")
        super().__init__(
            agent_id=agent_id,
            model_name=model_name,
            adapter_version=adapter_version,
            temperature=temperature,
            system_prompt=system_prompt,
            redactor=redactor,
        )
        self.graph = graph
        self._scripted_index = 0

    def reset(self) -> None:
        self._scripted_index = 0

    def _payload(self, request: StepRequest) -> dict[str, Any]:
        return {
            "messages": [message_to_mapping(message) for message in request.messages],
        }

    def _apply(self, payload: dict[str, Any]) -> Any:
        if isinstance(self.graph, (list, tuple)):
            if self._scripted_index >= len(self.graph):
                raise AdapterProtocolError("scripted langgraph runnable is exhausted")
            outcome = self.graph[self._scripted_index]
            self._scripted_index += 1
            return copy.deepcopy(outcome)
        invoke = getattr(self.graph, "invoke", None)
        if callable(invoke):
            return invoke(payload)
        ainvoke = getattr(self.graph, "ainvoke", None)
        if callable(ainvoke):
            return ainvoke(payload)
        if callable(self.graph):
            return self.graph(payload)
        raise AdapterProtocolError("graph does not expose invoke/ainvoke or callable interface")

    async def _apply_async(self, payload: dict[str, Any]) -> Any:
        if isinstance(self.graph, (list, tuple)):
            return self._apply(payload)
        ainvoke = getattr(self.graph, "ainvoke", None)
        if callable(ainvoke):
            outcome = ainvoke(payload)
            if inspect.isawaitable(outcome):
                return await outcome
            return outcome
        outcome = self._apply(payload)
        if inspect.isawaitable(outcome):
            return await outcome
        return outcome

    def step(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        try:
            outcome = self._apply(self._payload(request))
            outcome = await_sync(outcome)
            return _convert_outcome(outcome)
        except Exception as exc:
            if isinstance(exc, AdapterError):
                raise
            raise AdapterError(self.redactor.redact_text(str(exc))) from None

    async def astep(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        try:
            outcome = await self._apply_async(self._payload(request))
            return _convert_outcome(outcome)
        except Exception as exc:
            if isinstance(exc, AdapterError):
                raise
            raise AdapterError(self.redactor.redact_text(str(exc))) from None


__all__ = ["LangGraphAdapter"]
