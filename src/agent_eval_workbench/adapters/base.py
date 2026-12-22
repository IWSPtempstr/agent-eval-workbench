"""Framework-agnostic agent adapter protocol, step request/response models, and helpers."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.schemas.trajectory import AgentMeta
from agent_eval_workbench.security import SecretRedactor


class AdapterError(RuntimeError):
    """Base error raised by agent adapters."""


class AdapterProtocolError(AdapterError, ValueError):
    """Raised when an adapter receives or produces a malformed protocol payload."""


class AdapterTimeoutError(AdapterError, TimeoutError):
    """Raised when an adapter operation exceeds its strict timeout."""


class AdapterHTTPError(AdapterError):
    """Raised when an HTTP adapter receives a non-2xx response."""


class StepRequest(StrictImmutableModel):
    """One agent step request following the NDJSON adapter protocol."""

    type: Literal["step_request"] = "step_request"
    task_id: str = Field(min_length=1)
    step_index: int = Field(ge=0)
    messages: Sequence[Mapping[str, Any]]
    tools: Sequence[Mapping[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepResponse(StrictImmutableModel):
    """One normalized agent step response independent of agent framework."""

    type: Literal["step_response"] = "step_response"
    content: str | None = None
    reasoning_summary: str | None = None
    tool_calls: Sequence[Mapping[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    cost_usd: float | None = Field(default=None, ge=0)
    error: Any = None


def coerce_step_request(value: StepRequest | Mapping[str, Any]) -> StepRequest:
    """Validate a StepRequest instance or mapping into a strict StepRequest."""
    if isinstance(value, StepRequest):
        return value
    if isinstance(value, Mapping):
        return StepRequest.model_validate(dict(value))
    raise TypeError(f"expected StepRequest or mapping, got {type(value).__name__}")


def await_sync(awaitable: Any) -> Any:
    """Resolve a possibly-awaitable value from synchronous adapter entry points."""
    if not inspect.isawaitable(awaitable):
        return awaitable
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()
    raise AdapterError(
        "encountered an async agent callable from a running event loop; use astep() instead"
    )


def _parse_arguments(raw_arguments: Any) -> dict[str, Any]:
    if raw_arguments is None:
        return {}
    if isinstance(raw_arguments, Mapping):
        return {str(key): value for key, value in raw_arguments.items()}
    if isinstance(raw_arguments, str):
        stripped = raw_arguments.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {"raw": raw_arguments}
        if isinstance(parsed, Mapping):
            return {str(key): value for key, value in parsed.items()}
        return {"raw": parsed}
    return {"raw": raw_arguments}


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def normalize_tool_call(
    call: Any, *, index: int = 0, redactor: SecretRedactor | None = None
) -> dict[str, Any] | None:
    """Normalize OpenAI/LangChain/Agents tool-call variants into one compatible shape."""
    active_redactor = redactor or SecretRedactor()
    function = _get_field(call, "function")
    if isinstance(function, Mapping) or function is not None:
        fn_name = _get_field(function, "name")
        fn_arguments = _get_field(function, "arguments")
    else:
        fn_name = None
        fn_arguments = None
    name = (
        fn_name
        or _get_field(call, "name")
        or _get_field(call, "tool_name")
        or _get_field(call, "tool")
    )
    if not isinstance(name, str) or not name.strip():
        return None
    raw_arguments = fn_arguments
    if raw_arguments is None:
        for key in ("arguments", "args", "input", "parameters"):
            candidate = _get_field(call, key)
            if candidate is not None:
                raw_arguments = candidate
                break
    parsed_arguments = active_redactor.redact_obj(_parse_arguments(raw_arguments))
    if isinstance(raw_arguments, str) and raw_arguments.strip():
        try:
            decoded = json.loads(raw_arguments)
        except json.JSONDecodeError:
            arguments_json = active_redactor.redact_text(raw_arguments)
        else:
            redacted_decoded = active_redactor.redact_obj(decoded)
            if isinstance(redacted_decoded, Mapping):
                parsed_arguments = {str(key): value for key, value in redacted_decoded.items()}
            arguments_json = json.dumps(redacted_decoded, ensure_ascii=False)
    else:
        arguments_json = canonical_json(parsed_arguments)
    call_id = (
        _get_field(call, "call_id")
        or _get_field(call, "id")
        or _get_field(call, "tool_call_id")
        or f"call_{index}"
    )
    call_type = _get_field(call, "type")
    if call_type not in ("function", "function_call"):
        call_type = "function"
    elif call_type == "function_call":
        call_type = "function"
    normalized_function: dict[str, Any] = {
        "name": name,
        "arguments": arguments_json,
    }
    if isinstance(function, Mapping):
        for key, value in function.items():
            if key not in normalized_function:
                normalized_function.setdefault(key, value)
    return {
        "id": str(call_id),
        "call_id": str(call_id),
        "type": call_type,
        "name": name,
        "arguments": parsed_arguments,
        "args": parsed_arguments,
        "function": normalized_function,
    }


def _redact_arguments_string(value: str, redactor: SecretRedactor) -> str:
    stripped = value.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
        except (TypeError, ValueError):
            return redactor.redact_text(value)
        redacted = redactor.redact_obj(parsed)
        try:
            return json.dumps(redacted, ensure_ascii=False)
        except (TypeError, ValueError):
            return redactor.redact_text(value)
    return redactor.redact_text(value)


def sanitize_embedded_json_fields(obj: Any, redactor: SecretRedactor | None = None) -> Any:
    """Recursively redact JSON-encoded argument strings nested inside tool calls."""

    active_redactor = redactor or SecretRedactor()
    if isinstance(obj, Mapping):
        return {
            key: (
                _redact_arguments_string(value, active_redactor)
                if str(key) == "arguments" and isinstance(value, str)
                else sanitize_embedded_json_fields(value, active_redactor)
            )
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [sanitize_embedded_json_fields(item, active_redactor) for item in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_embedded_json_fields(item, active_redactor) for item in obj)
    return obj


def normalize_usage(raw_usage: Any) -> dict[str, Any] | None:
    """Convert framework usage objects or mappings into a plain dict."""
    if raw_usage is None:
        return None
    if isinstance(raw_usage, Mapping):
        return {str(key): value for key, value in raw_usage.items()}
    model_dump = getattr(raw_usage, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
            if isinstance(dumped, Mapping):
                return {str(key): value for key, value in dumped.items()}
        except Exception:
            pass
    if hasattr(raw_usage, "__dict__"):
        values = {
            key: value
            for key, value in vars(raw_usage).items()
            if not key.startswith("_") and not callable(value)
        }
        if values:
            return values
    known_attrs = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "cached_input_tokens",
        "reasoning_tokens",
        "requests",
    )
    extracted = {
        attr: getattr(raw_usage, attr)
        for attr in known_attrs
        if getattr(raw_usage, attr, None) is not None
    }
    return extracted or None


def message_to_mapping(message: Any) -> dict[str, Any]:
    """Convert a LangChain-style message dict or object into a plain mapping."""
    if isinstance(message, Mapping):
        return dict(message)
    model_dump = getattr(message, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
            if isinstance(dumped, Mapping):
                return dict(dumped)
        except Exception:
            pass
    result: dict[str, Any] = {}
    for attr in (
        "role",
        "type",
        "content",
        "name",
        "tool_calls",
        "tool_call_id",
        "arguments",
        "args",
        "id",
        "call_id",
        "reasoning_summary",
        "reasoning_content",
        "reasoning",
        "additional_kwargs",
        "usage_metadata",
        "usage",
        "response_metadata",
        "final_output",
        "raw_responses",
        "new_items",
    ):
        value = getattr(message, attr, None)
        if value is not None:
            result[attr] = value
    return result


def _content_to_text(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content if content else None
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        joined = "".join(parts)
        return joined if joined else None
    return str(content)


class AgentAdapter(ABC):
    """Abstract sync/async step adapter base with AgentMeta construction."""

    adapter_type: ClassVar[str]
    adapter_version: ClassVar[str | None] = "1.0.0"

    def __init__(
        self,
        *,
        agent_id: str,
        model_name: str,
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.agent_id = agent_id
        self.model_name = model_name
        if adapter_version is not None:
            self.adapter_version = adapter_version
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.redactor = redactor or SecretRedactor()

    @abstractmethod
    def step(self, request: StepRequest) -> StepResponse:
        """Execute one step request and return a normalized StepResponse."""

    async def astep(self, request: StepRequest) -> StepResponse:
        """Async helper that awaits awaitable step implementations or calls sync ones."""
        result = self.step(request)
        if inspect.isawaitable(result):
            return await result
        return result

    def reset(self) -> None:  # noqa: B027
        """Reset adapter state; stateless adapters are no-ops."""

    def close(self) -> None:  # noqa: B027
        """Release adapter resources; stateless adapters are no-ops."""

    async def aclose(self) -> None:
        self.close()

    def __enter__(self) -> AgentAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def build_agent_meta(self, **overrides: Any) -> AgentMeta:
        """Build and validate an AgentMeta payload for TrajectoryIR."""
        adapter_version = getattr(self, "adapter_version", None)
        temperature = getattr(self, "temperature", None)
        system_prompt = getattr(self, "system_prompt", None)
        data: dict[str, Any] = {
            "adapter_type": self.adapter_type,
            "adapter_version": adapter_version,
            "agent_id": self.agent_id,
            "model_name": self.model_name,
            "temperature": temperature,
        }
        if system_prompt:
            data["system_prompt_sha256"] = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
        data.update(overrides)
        return AgentMeta.model_validate(data)


__all__ = [
    "AdapterError",
    "AdapterHTTPError",
    "AdapterProtocolError",
    "AdapterTimeoutError",
    "AgentAdapter",
    "StepRequest",
    "StepResponse",
    "await_sync",
    "coerce_step_request",
    "message_to_mapping",
    "normalize_tool_call",
    "normalize_usage",
    "sanitize_embedded_json_fields",
]
