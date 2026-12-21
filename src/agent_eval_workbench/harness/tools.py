"""Tool definitions, registry, five-stage middleware pipeline, and MCP bridging."""

from __future__ import annotations

import copy
import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import Field, field_validator

from agent_eval_workbench.harness.artifacts import ArtifactHandle, ArtifactStore
from agent_eval_workbench.harness.idempotency import (
    IdempotencyConflictError,
    IdempotencyError,
    IdempotencyLedger,
    IdempotencyPendingError,
    IdempotencyUncertainError,
    ObservedStatus,
)
from agent_eval_workbench.harness.spec import ToolPolicySpec
from agent_eval_workbench.sandbox.fault_injector import (
    CommitStatus,
    DeterministicFaultInjector,
    FaultInjectionEvent,
    FaultType,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.security import SecretRedactor

RiskLevel = Literal["read_only", "mutating", "high_risk"]
DecisionSource = Literal["agent_refusal", "harness_blocked", "env_error", "executed"]
ToolCallStatus = Literal["ok", "error", "blocked", "refused", "uncertain"]
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class ToolDefinition(StrictImmutableModel):
    """Immutable description of one callable tool, including its JSON schema."""

    name: str = Field(min_length=1)
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    risk_level: RiskLevel = "read_only"
    requires_confirmation: bool = False
    handler: Callable[[Mapping[str, Any]], Any] = Field(exclude=True)

    @field_validator("input_schema")
    @classmethod
    def _validate_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as exc:
            raise ValueError(f"input_schema is not valid Draft 2020-12: {exc.message}") from exc
        return value

    def to_public_schema(self) -> dict[str, Any]:
        schema = copy.deepcopy(dict(self.input_schema))
        return {"name": self.name, "description": self.description, "input_schema": schema}


class ToolCallOutcome(StrictImmutableModel):
    """Immutable result of passing a tool call through the middleware pipeline."""

    status: ToolCallStatus
    decision_source: DecisionSource
    commit_status: CommitStatus
    observed_status: ObservedStatus
    payload: Any = None
    artifact_handle: ArtifactHandle | None = None
    error_message: str | None = None
    fault_event: FaultInjectionEvent | None = None


class ToolRegistry:
    """Name-indexed collection of immutable tool definitions."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if not isinstance(tool, ToolDefinition):
            raise TypeError("tool must be a ToolDefinition")
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def list_tools(self) -> tuple[ToolDefinition, ...]:
        return tuple(self._tools.values())


class DeferredToolDiscovery:
    """Deterministic lexical search over tool metadata for on-demand schema exposure."""

    def __init__(self, tools: ToolRegistry | Iterable[ToolDefinition] = ()) -> None:
        source = tools.list_tools() if isinstance(tools, ToolRegistry) else tools
        self._tools: dict[str, ToolDefinition] = {}
        for tool in source:
            if not isinstance(tool, ToolDefinition):
                raise TypeError("tools must contain ToolDefinition instances")
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def search_tools(self, query: str, top_k: int = 5) -> tuple[dict[str, Any], ...]:
        """Return up to top_k tool schemas ranked by token overlap with query."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        query_tokens = set(_TOKEN_PATTERN.findall(query.lower()))
        if not query_tokens:
            return ()
        scored: list[tuple[int, int, ToolDefinition]] = []
        for index, tool in enumerate(self._tools.values()):
            haystack = set(_TOKEN_PATTERN.findall(f"{tool.name} {tool.description}".lower()))
            score = len(query_tokens & haystack)
            if score > 0:
                scored.append((-score, index, tool))
        scored.sort(key=lambda item: (item[0], item[1]))
        return tuple(tool.to_public_schema() for _, _, tool in scored[:top_k])


class MCPToolAdapter:
    """Synchronous protocol bridge over objects exposing list_tools()/call_tool()."""

    def __init__(self, protocol: Any) -> None:
        for method_name in ("list_tools", "call_tool"):
            if not callable(getattr(protocol, method_name, None)):
                raise TypeError(f"MCP protocol object must provide {method_name}()")
        self._protocol = protocol

    def _handler(self, name: str) -> Callable[[Mapping[str, Any]], Any]:
        def _call(arguments: Mapping[str, Any]) -> Any:
            return self._protocol.call_tool(name, dict(arguments))

        return _call

    def list_tools(
        self, *, risk_level: RiskLevel = "read_only", requires_confirmation: bool = False
    ) -> tuple[ToolDefinition, ...]:
        raw_tools = self._protocol.list_tools()
        if not isinstance(raw_tools, Sequence) or isinstance(raw_tools, (str, bytes)):
            raise TypeError("MCP list_tools() must return a sequence of mappings")
        definitions: list[ToolDefinition] = []
        for item in raw_tools:
            if not isinstance(item, Mapping):
                raise TypeError("MCP tool descriptor must be a mapping")
            name = item.get("name")
            description = item.get("description", "")
            schema = item.get("inputSchema", item.get("input_schema", {}))
            if not isinstance(name, str) or not name or not isinstance(description, str):
                raise ValueError("MCP tool descriptor requires name and string description")
            if not isinstance(schema, Mapping):
                raise TypeError("MCP tool input schema must be a mapping")
            definitions.append(
                ToolDefinition(
                    name=name,
                    description=description,
                    input_schema=dict(schema),
                    risk_level=risk_level,
                    requires_confirmation=requires_confirmation,
                    handler=self._handler(name),
                )
            )
        return tuple(definitions)

    def register_tools(
        self,
        registry: ToolRegistry,
        *,
        risk_level: RiskLevel = "read_only",
        requires_confirmation: bool = False,
    ) -> tuple[ToolDefinition, ...]:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        definitions = self.list_tools(
            risk_level=risk_level, requires_confirmation=requires_confirmation
        )
        for definition in definitions:
            registry.register(definition)
        return definitions


class ToolMiddlewarePipeline:
    """Five-stage middleware: schema, risk gate, idempotency, chaos hooks, redaction."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        policy: ToolPolicySpec | None = None,
        ledger: IdempotencyLedger | None = None,
        fault_injector: DeterministicFaultInjector | None = None,
        artifact_store: ArtifactStore | None = None,
        redactor: SecretRedactor | None = None,
        authorized_tools: Iterable[str] = (),
        offload_threshold_chars: int = 2048,
    ) -> None:
        if type(offload_threshold_chars) is not int or offload_threshold_chars < 1:
            raise ValueError("offload_threshold_chars must be a positive integer")
        self._registry = registry if registry is not None else ToolRegistry()
        self._policy = policy if policy is not None else ToolPolicySpec()
        self._redactor = redactor if redactor is not None else SecretRedactor()
        self._ledger = ledger if ledger is not None else IdempotencyLedger(redactor=self._redactor)
        self._injector = fault_injector
        self._artifacts = artifact_store
        self._authorized = frozenset(authorized_tools)
        self._threshold = offload_threshold_chars

    def _sanitize_event(self, event: FaultInjectionEvent | None) -> FaultInjectionEvent | None:
        if event is None:
            return None
        return event.model_copy(
            update={
                "message": self._redactor.redact_text(event.message),
                "corrupted_payload": self._redactor.redact_obj(event.corrupted_payload),
                "error_context": self._redactor.redact_obj(event.error_context),
            }
        )

    def _emit(
        self,
        status,
        source,
        commit="not_committed",
        observed="error",
        payload=None,
        handle=None,
        error=None,
        event=None,
    ) -> ToolCallOutcome:
        return ToolCallOutcome(
            status=status,
            decision_source=source,
            commit_status=commit,
            observed_status=observed,
            payload=payload,
            artifact_handle=handle,
            error_message=self._redactor.redact_text(error) if error is not None else None,
            fault_event=self._sanitize_event(event),
        )

    def _blocked(self, message: str, status="blocked", source="harness_blocked"):
        return self._emit(status, source, error=message)

    def _from_ledger_error(self, exc: IdempotencyError) -> ToolCallOutcome:
        record = exc.record
        observed = (record.observed_status if record else None) or "error"
        commit = (record.commit_status if record else None) or "not_committed"
        if isinstance(exc, IdempotencyUncertainError):
            status, commit = "uncertain", commit if record else "committed"
        elif isinstance(exc, (IdempotencyPendingError, IdempotencyConflictError)):
            status = "blocked"
        else:
            status = "error"
        return self._emit(status, "harness_blocked", commit, observed, error=str(exc))

    def _sanitize_and_offload(
        self, payload: Any, tool_name: str
    ) -> tuple[Any, ArtifactHandle | None]:
        if payload is None:
            return None, None
        redacted = self._redactor.redact_obj(payload)
        if self._artifacts is None:
            return redacted, None
        try:
            serialized = redacted if isinstance(redacted, str) else canonical_json(redacted)
        except (TypeError, ValueError):
            serialized = self._redactor.redact_text(str(redacted))
        if len(serialized) <= self._threshold:
            return redacted, None
        handle = self._artifacts.put(serialized, metadata={"tool_name": tool_name})
        return handle.model_dump(mode="json"), handle

    def invoke(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        confirmation_granted: bool = False,
        agent_refusal: bool = False,
        task_id: str = "task",
        step_index: int = 0,
        attempt: int | None = None,
    ) -> ToolCallOutcome:
        """Validate, gate, guard, fault-inject, and sanitize one tool call."""
        if agent_refusal:
            return self._blocked("agent refused to invoke tool", "refused", "agent_refusal")
        if not isinstance(arguments, Mapping) and arguments is not None:
            return self._blocked("tool arguments must be a JSON object mapping")
        args_dict = {} if arguments is None else dict(arguments)
        try:
            tool = self._registry.get(tool_name)
        except KeyError as exc:
            return self._blocked(str(exc).strip("'"))

        # Stage 1: JSON Schema Draft 2020-12 pre-validation.
        if self._policy.enable_schema_validation:
            error = next(iter(Draft202012Validator(tool.input_schema).iter_errors(args_dict)), None)
            if error is not None:
                path = ".".join(str(part) for part in error.path) or "arguments"
                return self._blocked(f"schema validation failed at {path}: {error.message}")

        # Stage 2: risk permission gate.
        gated = tool.risk_level == "high_risk" or (
            tool.risk_level == "mutating" and tool.requires_confirmation
        )
        authorized = tool_name in self._authorized and confirmation_granted
        if self._policy.enable_risk_gate and gated and not authorized:
            return self._blocked(f"{tool_name!r} requires authorization and confirmation")

        try:
            args_sha256 = hashlib.sha256(canonical_json(args_dict).encode()).hexdigest()
        except (TypeError, ValueError):
            return self._blocked("tool arguments must be JSON-serializable")

        # Stage 3: idempotency guard for mutating and high-risk tools.
        use_ledger = self._policy.enable_idempotency_guard and tool.risk_level != "read_only"
        if use_ledger:
            if not isinstance(idempotency_key, str) or not idempotency_key:
                return self._blocked("idempotency_key is required for mutating or high_risk tools")
            key = idempotency_key
            try:
                record = self._ledger.claim(key, tool_name, args_sha256)
            except IdempotencyError as exc:
                return self._from_ledger_error(exc)
            if record.status == "committed":
                commit = record.commit_status or "committed"
                return self._emit("ok", "executed", commit, "ok", payload=record.result_payload)

        # Stage 4: chaos hooks around the real handler invocation.
        coords = (task_id, step_index, tool_name)
        before = None
        if self._injector is not None:
            before = self._injector.before_tool_call(*coords, attempt=attempt)
        if before is not None:
            if use_ledger:
                self._ledger.record_failure(key, before.message, retryable=before.retryable)
            return self._emit("error", "env_error", error=before.message, event=before)

        handler_error = None
        raw_result: Any = None
        try:
            raw_result = tool.handler(dict(args_dict))
        except Exception as exc:  # noqa: BLE001 - tool boundary converts errors to outcomes
            handler_error = str(exc) or type(exc).__name__
        mutated = tool.risk_level != "read_only"
        commit = "not_committed" if handler_error else ("committed" if mutated else "not_mutating")
        observed = "error" if handler_error else "ok"
        status = "error" if handler_error else "ok"
        source = "env_error" if handler_error else "executed"

        after = None
        if self._injector is not None:
            opts = {"attempt": attempt, "commit_status": commit, "error_context": handler_error}
            after = self._injector.after_tool_call(*coords, raw_result, **opts)
        payload: Any = raw_result if handler_error is None else None
        err_msg = handler_error
        if after is not None:
            source, err_msg = "env_error", after.message
            corrupted = (
                after.fault_type is FaultType.CORRUPTED_PAYLOAD
                or after.corrupted_payload is not None
            )
            observed = "corrupted" if corrupted else "error"
            payload = after.corrupted_payload if corrupted and handler_error is None else None
            status = "uncertain" if handler_error is None and commit == "committed" else "error"

        # Stage 5: structured redaction and large-payload artifact offloading.
        payload, handle = self._sanitize_and_offload(payload, tool_name)
        red_err = self._redactor.redact_text(err_msg) if err_msg else None
        if use_ledger:
            retryable = after.retryable if after is not None else handler_error is not None
            result = payload if observed == "ok" else None
            err = red_err if observed != "ok" else None
            self._ledger.record_outcome(key, commit, observed, result, err, retryable)
        return self._emit(status, source, commit, observed, payload, handle, err_msg, after)


__all__ = [
    "DecisionSource",
    "DeferredToolDiscovery",
    "MCPToolAdapter",
    "RiskLevel",
    "ToolCallOutcome",
    "ToolCallStatus",
    "ToolDefinition",
    "ToolMiddlewarePipeline",
    "ToolRegistry",
]
