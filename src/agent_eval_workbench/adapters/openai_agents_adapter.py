"""Zero-hard-dependency adapter for OpenAI Agents-style runners and callables."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agent_eval_workbench.adapters.base import (
    AdapterError,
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


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _raw_item(item: Any) -> Any:
    raw = _field(item, "raw_item")
    return item if raw is None else raw


def _is_function_call(item: Any) -> bool:
    if item is None or isinstance(item, (str, bytes, int, float, bool)):
        return False
    item_type = _field(item, "type")
    if isinstance(item_type, str):
        normalized = item_type.casefold()
        if normalized in {"function_call", "functioncall", "tool_call"}:
            return True
        if normalized in {"function_call_output", "tool_call_output"}:
            return False
    class_name = type(item).__name__.casefold()
    if "functiontoolcall" in class_name or "function_call" in class_name:
        if "output" not in class_name:
            return True
    name = _field(item, "name")
    arguments = _field(item, "arguments")
    if arguments is None:
        arguments = _field(item, "args")
    return (
        isinstance(name, str)
        and bool(name)
        and arguments is not None
        and _field(item, "output") is None
    )


def _normalize_calls(items: Sequence[Any], *, start_index: int = 0) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for offset, item in enumerate(items):
        raw = _raw_item(item)
        if not _is_function_call(raw):
            continue
        normalized = normalize_tool_call(raw, index=start_index + offset)
        if normalized is not None:
            calls.append(normalized)
    return calls


def _calls_from_sequence(container: Any) -> list[dict[str, Any]]:
    if container is None or isinstance(container, (str, bytes, Mapping)):
        return []
    if not isinstance(container, Sequence):
        return []
    return _normalize_calls(container)


def _calls_from_raw_responses(raw_responses: Any) -> list[dict[str, Any]]:
    if raw_responses is None or isinstance(raw_responses, (str, bytes)):
        return []
    if isinstance(raw_responses, Sequence) and not isinstance(raw_responses, Mapping):
        responses = list(raw_responses)
    else:
        responses = [raw_responses]
    calls: list[dict[str, Any]] = []
    for response in responses:
        output = _field(response, "output")
        if isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
            calls.extend(_normalize_calls(output, start_index=len(calls)))
            continue
        choices = _field(response, "choices")
        if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
            for choice in choices:
                message = _field(choice, "message")
                raw_calls = _field(message, "tool_calls") if message is not None else None
                if isinstance(raw_calls, Sequence) and not isinstance(raw_calls, (str, bytes)):
                    calls.extend(_normalize_calls(raw_calls, start_index=len(calls)))
    return calls


def _extract_tool_calls(result: Any) -> list[dict[str, Any]]:
    new_items = _field(result, "new_items")
    if isinstance(new_items, Mapping):
        new_items = new_items.get("items")
    calls = _calls_from_sequence(new_items)
    if calls:
        return calls
    raw_responses = _field(result, "raw_responses")
    calls = _calls_from_raw_responses(raw_responses)
    if calls:
        return calls
    direct_calls = _field(result, "function_calls")
    if isinstance(direct_calls, Sequence) and not isinstance(direct_calls, (str, bytes)):
        return _normalize_calls(direct_calls)
    return []


def _extract_usage(result: Any) -> dict[str, Any] | None:
    candidates: list[Any] = [
        _field(result, "usage"),
        _field(result, "usage_metadata"),
        _field(_field(result, "context_wrapper"), "usage"),
    ]
    raw_responses = _field(result, "raw_responses")
    if isinstance(raw_responses, Sequence) and not isinstance(raw_responses, (str, bytes)):
        responses = list(raw_responses)
    elif raw_responses is not None and not isinstance(raw_responses, (str, bytes)):
        responses = [raw_responses]
    else:
        responses = []
    for response in reversed(responses):
        candidates.append(_field(response, "usage"))
        candidates.append(_field(response, "usage_metadata"))
    for candidate in candidates:
        normalized = normalize_usage(candidate)
        if normalized is not None:
            return normalized
    return None


class OpenAIAgentsAdapter(AgentAdapter):
    """Wraps an OpenAI Agents Runner-like object or callable producing final_output."""

    adapter_type = "openai_agents"

    def __init__(
        self,
        runner: Any = None,
        *,
        agent: Any = None,
        run_fn: Callable[..., Any] | None = None,
        run: Callable[..., Any] | None = None,
        agent_id: str = "openai_agents",
        model_name: str = "openai-agents",
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if run_fn is not None and run is not None:
            raise ValueError("pass either run_fn or run, not both")
        if runner is None:
            runner = run_fn if run_fn is not None else run
        if runner is None:
            raise ValueError("OpenAIAgentsAdapter requires a runner or callable")
        if not callable(runner) and not any(
            callable(getattr(runner, name, None)) for name in ("run_sync", "run")
        ):
            raise TypeError("runner must be a callable or expose run_sync/run")
        super().__init__(
            agent_id=agent_id,
            model_name=model_name,
            adapter_version=adapter_version,
            temperature=temperature,
            system_prompt=system_prompt,
            redactor=redactor,
        )
        self.runner = runner
        self.agent = agent

    @staticmethod
    def _input_payload(request: StepRequest) -> list[dict[str, Any]]:
        return [message_to_mapping(message) for message in request.messages]

    @staticmethod
    def _input_text(request: StepRequest) -> str:
        for message in reversed(request.messages):
            mapping = message_to_mapping(message)
            content = mapping.get("content")
            if isinstance(content, str):
                return content
        return ""

    def _build_args(
        self,
        fn: Callable[..., Any],
        request: StepRequest,
        input_payload: list[dict[str, Any]],
        *,
        default_input: bool,
        force_dict_request: bool = False,
    ) -> list[Any]:
        try:
            signature = inspect.signature(fn)
        except (TypeError, ValueError):
            return [input_payload] if default_input else [request]
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ][:2]
        if not positional:
            return []
        args: list[Any] = []
        for parameter in positional:
            name = parameter.name.casefold()
            annotation = parameter.annotation
            annotation_text = getattr(annotation, "__name__", str(annotation)) if annotation else ""
            if annotation is StepRequest or annotation_text in {"StepRequest", "step_request"}:
                args.append(request.model_dump(mode="json") if force_dict_request else request)
            elif (
                annotation is dict
                or annotation_text in {"dict", "Dict", "Mapping"}
                or (annotation_text.startswith("dict["))
            ):
                args.append(request.model_dump(mode="json"))
            elif annotation_text in {"str", "String"}:
                args.append(self._input_text(request))
            elif name in {"agent", "agent_obj", "starting_agent"}:
                args.append(self.agent)
            elif name in {"request", "step_request", "steprequest"}:
                args.append(request.model_dump(mode="json") if force_dict_request else request)
            elif name in {"payload", "request_dict"}:
                args.append(request.model_dump(mode="json"))
            elif name in {
                "input",
                "input_data",
                "messages",
                "user_input",
                "query",
                "prompt",
                "history",
            }:
                args.append(input_payload)
            elif force_dict_request:
                args.append(request.model_dump(mode="json"))
            elif default_input:
                args.append(input_payload)
            else:
                args.append(request)
        return args

    def _runner_callable(self, *, prefer_async: bool) -> tuple[Callable[..., Any], bool]:
        names = ("run", "run_sync") if prefer_async else ("run_sync", "run")
        for name in names:
            candidate = getattr(self.runner, name, None)
            if callable(candidate):
                return candidate, True
        if callable(self.runner):
            return self.runner, False
        raise AdapterError("runner has no callable run/run_sync interface")

    def _convert_result(self, result: Any) -> StepResponse:
        if isinstance(result, StepResponse):
            return result
        final_output = _field(result, "final_output")
        if final_output is None:
            final_output = _field(result, "output_text")
        content = _content_to_text(final_output)
        tool_calls = _extract_tool_calls(result)
        usage = _extract_usage(result)
        reasoning_raw = _field(result, "reasoning_summary")
        reasoning = reasoning_raw if isinstance(reasoning_raw, str) and reasoning_raw else None
        cost_value = _field(result, "cost_usd")
        cost = cost_value if isinstance(cost_value, (int, float)) else None
        error = _field(result, "error")
        if isinstance(error, str):
            error = self.redactor.redact_text(error)
        elif error is not None:
            error = self.redactor.redact_obj(error)
        return StepResponse(
            content=content,
            reasoning_summary=reasoning,
            tool_calls=tool_calls,
            usage=usage,
            cost_usd=cost,
            error=error,
        )

    def _invoke_arguments(
        self,
        fn: Callable[..., Any],
        request: StepRequest,
        *,
        default_input: bool,
        force_dict_request: bool = False,
    ) -> Any:
        input_payload = self._input_payload(request)
        args = self._build_args(
            fn,
            request,
            input_payload,
            default_input=default_input,
            force_dict_request=force_dict_request,
        )
        return fn(*args)

    def step(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        fn, default_input = self._runner_callable(prefer_async=False)
        try:
            try:
                outcome = self._invoke_arguments(fn, request, default_input=default_input)
                outcome = await_sync(outcome)
            except (TypeError, KeyError, AttributeError):
                outcome = self._invoke_arguments(
                    fn,
                    request,
                    default_input=default_input,
                    force_dict_request=True,
                )
                outcome = await_sync(outcome)
            return self._convert_result(outcome)
        except Exception as exc:
            if isinstance(exc, AdapterError):
                raise
            raise AdapterError(self.redactor.redact_text(str(exc))) from None

    async def astep(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        fn, default_input = self._runner_callable(prefer_async=True)
        try:
            try:
                outcome = self._invoke_arguments(fn, request, default_input=default_input)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            except (TypeError, KeyError, AttributeError):
                outcome = self._invoke_arguments(
                    fn,
                    request,
                    default_input=default_input,
                    force_dict_request=True,
                )
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            return self._convert_result(outcome)
        except Exception as exc:
            if isinstance(exc, AdapterError):
                raise
            raise AdapterError(self.redactor.redact_text(str(exc))) from None


__all__ = ["OpenAIAgentsAdapter"]
