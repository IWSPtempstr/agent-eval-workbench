"""Callable agent adapter wrapping arbitrary sync or async user functions."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any, Literal

from agent_eval_workbench.adapters.base import (
    AdapterError,
    AdapterProtocolError,
    AgentAdapter,
    StepRequest,
    StepResponse,
    await_sync,
    coerce_step_request,
)
from agent_eval_workbench.security import SecretRedactor

InputMode = Literal["request", "dict"]
_MAPPING_ANNOTATIONS = {"dict", "Dict", "Mapping", "MutableMapping"}


def _detect_input_mode(fn: Callable[..., Any]) -> InputMode:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return "request"
    parameters = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not parameters:
        return "request"
    first = parameters[0]
    annotation = first.annotation
    if annotation is StepRequest:
        return "request"
    if annotation is dict or annotation is Mapping:
        return "dict"
    annotation_text = getattr(annotation, "__name__", str(annotation)) if annotation else ""
    if annotation_text in {"StepRequest", "step_request"}:
        return "request"
    if annotation_text in _MAPPING_ANNOTATIONS or annotation_text.startswith("dict["):
        return "dict"
    if first.name.casefold() in {"payload", "payload_dict", "data", "step_dict"}:
        return "dict"
    return "request"


class CallableAgentAdapter(AgentAdapter):
    """Adapter that exposes a user callable through the StepRequest/StepResponse contract."""

    adapter_type = "callable"

    def __init__(
        self,
        agent: Callable[..., Any],
        *,
        agent_id: str = "callable",
        model_name: str = "callable",
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
        input_mode: InputMode | None = None,
    ) -> None:
        if not callable(agent):
            raise TypeError("agent must be callable")
        if input_mode is not None and input_mode not in ("request", "dict"):
            raise ValueError(f"invalid input_mode: {input_mode!r}")
        super().__init__(
            agent_id=agent_id,
            model_name=model_name,
            adapter_version=adapter_version,
            temperature=temperature,
            system_prompt=system_prompt,
            redactor=redactor,
        )
        self.agent = agent
        self.input_mode = input_mode or _detect_input_mode(agent)

    def _arguments(self, request: StepRequest, mode: InputMode) -> Any:
        if mode == "dict":
            return request.model_dump(mode="json")
        return request

    def _validate_output(self, output: Any) -> StepResponse:
        if isinstance(output, StepResponse):
            return output
        if isinstance(output, Mapping):
            try:
                return StepResponse.model_validate(dict(output))
            except Exception as exc:
                safe = self.redactor.redact_text(str(exc))
                raise AdapterProtocolError(f"invalid step response output: {safe}") from None
        raise TypeError(
            f"callable agent must return StepResponse or a mapping, got {type(output).__name__}"
        )

    def _call_raw(self, request: StepRequest, mode: InputMode) -> Any:
        return self.agent(self._arguments(request, mode))

    def _wrap_error(self, exc: Exception) -> AdapterError:
        if isinstance(exc, AdapterError):
            return exc
        return AdapterError(self.redactor.redact_text(str(exc)))

    async def _invoke_async(self, request: StepRequest) -> Any:
        try:
            try:
                outcome = self._call_raw(request, self.input_mode)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            except (TypeError, KeyError, AttributeError):
                if self.input_mode != "request":
                    raise
                outcome = self._call_raw(request, "dict")
                if inspect.isawaitable(outcome):
                    outcome = await outcome
        except Exception as exc:
            error = self._wrap_error(exc)
            if error is exc:
                raise
            raise error from None
        return outcome

    def step(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        try:
            try:
                outcome = self._call_raw(request, self.input_mode)
                outcome = await_sync(outcome)
            except (TypeError, KeyError, AttributeError):
                if self.input_mode != "request":
                    raise
                outcome = self._call_raw(request, "dict")
                outcome = await_sync(outcome)
        except Exception as exc:
            error = self._wrap_error(exc)
            if error is exc:
                raise
            raise error from None
        return self._validate_output(outcome)

    async def astep(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        outcome = await self._invoke_async(request)
        return self._validate_output(outcome)


__all__ = ["CallableAgentAdapter", "InputMode"]
