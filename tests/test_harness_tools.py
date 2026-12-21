"""T-008 tool definitions, five-stage middleware, idempotency, and MCP adapter."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_eval_workbench.harness import (
    ArtifactStore,
    DeferredToolDiscovery,
    IdempotencyConflictError,
    IdempotencyLedger,
    IdempotencyPendingError,
    IdempotencyTerminalError,
    IdempotencyUncertainError,
    MCPToolAdapter,
    ToolCallOutcome,
    ToolDefinition,
    ToolMiddlewarePipeline,
    ToolPolicySpec,
    ToolRegistry,
)
from agent_eval_workbench.sandbox import ChaosCase, DeterministicFaultInjector, FaultType
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import REDACTED_TOKEN, SecretLeakError, SecretRedactor


def _fake_sk() -> str:
    return "s" + "k-" + "abcdefghijklmnop"


def _redactor() -> SecretRedactor:
    return SecretRedactor(include_env=False)


def _args_hash(arguments: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(arguments)).encode()).hexdigest()


def _schema(properties: Mapping[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    base = {"type": "object", "properties": dict(properties), "required": list(required)}
    return {**base, "additionalProperties": False}


def _refund_schema() -> dict[str, Any]:
    return _schema({"amount": {"type": "integer", "minimum": 1}}, required=("amount",))


def _define(name: str, handler: Any, description: str = "test tool", **opts: Any) -> ToolDefinition:
    opts.setdefault("risk_level", "read_only")
    opts.setdefault("requires_confirmation", False)
    if "schema" in opts:
        opts["input_schema"] = opts.pop("schema")
    opts.setdefault("input_schema", _schema({}))
    return ToolDefinition(name=name, description=description, handler=handler, **opts)


def _pipeline(*tools: ToolDefinition, **opts: Any) -> ToolMiddlewarePipeline:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    opts.setdefault("redactor", _redactor())
    opts.setdefault("fault_injector", opts.pop("injector", None))
    opts.setdefault("authorized_tools", opts.pop("authorized", ()))
    opts.setdefault("offload_threshold_chars", opts.pop("threshold", 2048))
    return ToolMiddlewarePipeline(registry, **opts)


def test_stage1_json_schema_prevalidation_blocks_without_calling_handler() -> None:
    calls: list[dict[str, Any]] = []

    def handler(args: dict[str, Any]) -> dict[str, str]:
        calls.append(dict(args))
        return {"ticket_id": "T-1"}

    fields = {"title": {"type": "string"}, "priority": {"type": "integer"}}
    tool = _define("create_ticket", handler, schema=_schema(fields, required=("title",)))
    inv = _pipeline(tool).invoke

    missing = inv("create_ticket", {"priority": 2})
    assert (missing.status, missing.decision_source) == ("blocked", "harness_blocked")
    assert (missing.commit_status, missing.observed_status) == ("not_committed", "error")
    assert (
        missing.error_message and "schema validation failed at arguments" in missing.error_message
    )
    assert missing.payload is None
    assert calls == []

    wrong = inv("create_ticket", {"title": "x", "priority": "urgent"})
    assert wrong.decision_source == "harness_blocked"
    assert "priority" in (wrong.error_message or "")
    extra = inv("create_ticket", {"title": "x", "unknown": True})
    assert extra.decision_source == "harness_blocked"
    assert calls == []

    ok = inv("create_ticket", {"title": "x", "priority": 2})
    assert (ok.status, ok.decision_source, ok.payload) == ("ok", "executed", {"ticket_id": "T-1"})
    assert calls == [{"title": "x", "priority": 2}]

    with pytest.raises(ValidationError):
        _define("bad_schema", lambda a: a, schema={"type": "not-a-type"})


def test_stage2_risk_gate_distinguishes_blocked_refusal_and_env_error() -> None:
    calls: list[str] = []

    def delete_handler(args: dict[str, str]) -> dict[str, str]:
        calls.append(args["account_id"])
        return {"deleted": args["account_id"]}

    def refund_handler(args: dict[str, int]) -> dict[str, int]:
        calls.append("refund")
        return {"refunded": args["amount"]}

    def lookup_handler(args: dict[str, str]) -> dict[str, str]:
        raise RuntimeError(f"db down {_fake_sk()}")

    acct_schema = _schema({"account_id": {"type": "string"}}, required=("account_id",))
    delete_tool = _define(
        "delete_account", delete_handler, risk_level="high_risk", schema=acct_schema
    )
    refund_tool = _define(
        "refund_pending",
        refund_handler,
        risk_level="mutating",
        requires_confirmation=True,
        schema=_refund_schema(),
    )
    lookup_tool = _define(
        "lookup_customer",
        lookup_handler,
        schema=_schema({"query": {"type": "string"}}, required=("query",)),
    )
    auth = ("delete_account", "refund_pending")
    p = _pipeline(delete_tool, refund_tool, lookup_tool, authorized=auth)
    inv = p.invoke
    acct1 = {"account_id": "acct-1"}

    unconfirmed = inv("delete_account", acct1, idempotency_key="del-1")
    assert (unconfirmed.status, unconfirmed.decision_source) == ("blocked", "harness_blocked")
    assert "authorization" in (unconfirmed.error_message or "")
    assert calls == []

    confirmed = inv("delete_account", acct1, idempotency_key="del-1", confirmation_granted=True)
    assert (confirmed.status, confirmed.decision_source) == ("ok", "executed")
    assert confirmed.commit_status == "committed"
    assert calls == ["acct-1"]

    refused = inv("delete_account", {"account_id": "acct-2"}, agent_refusal=True)
    assert (refused.status, refused.decision_source) == ("refused", "agent_refusal")
    assert refused.commit_status == "not_committed"
    assert calls == ["acct-1"]

    rp = _pipeline(refund_tool, authorized=())
    blocked = rp.invoke(
        "refund_pending", {"amount": 3}, idempotency_key="refund-1", confirmation_granted=True
    )
    assert blocked.decision_source == "harness_blocked"

    env_error = inv("lookup_customer", {"query": "alice"})
    assert (env_error.status, env_error.decision_source) == ("error", "env_error")
    assert (env_error.commit_status, env_error.observed_status) == ("not_committed", "error")
    assert env_error.error_message is not None
    assert _fake_sk() not in env_error.error_message
    assert REDACTED_TOKEN in env_error.error_message


def test_stage3_pending_mutex_committed_reuse_and_retryable_reentry() -> None:
    calls: list[dict[str, Any]] = []
    tool = _define(
        "refund",
        lambda args: calls.append(dict(args)) or {"receipt": f"r-{len(calls)}"},
        risk_level="mutating",
        schema=_refund_schema(),
    )
    ledger = IdempotencyLedger(redactor=_redactor())
    inv = _pipeline(tool, ledger=ledger).invoke
    args = {"amount": 10}
    args_hash = _args_hash(args)

    ledger.claim("pending-key", "refund", args_hash)
    pending = inv("refund", args, idempotency_key="pending-key")
    assert (pending.status, pending.decision_source) == ("blocked", "harness_blocked")
    assert pending.observed_status == "error"
    assert calls == []
    with pytest.raises(IdempotencyPendingError):
        ledger.claim("pending-key", "refund", args_hash)

    ledger.record_failure("pending-key", "temporary outage", retryable=True)
    assert ledger.get("pending-key").status == "failed_retryable"

    first = inv("refund", args, idempotency_key="pending-key")
    assert (first.status, first.payload) == ("ok", {"receipt": "r-1"})
    assert len(calls) == 1
    record = ledger.get("pending-key")
    assert record is not None
    assert (record.status, record.commit_status) == ("committed", "committed")
    assert record.observed_status == "ok"
    second = inv("refund", args, idempotency_key="pending-key")
    assert (second.status, second.decision_source) == ("ok", "executed")
    assert second.payload == first.payload
    assert len(calls) == 1
    with pytest.raises(IdempotencyConflictError):
        ledger.claim("pending-key", "refund", _args_hash({"amount": 99}))


def test_after_corrupted_payload_marks_commit_unknown_and_blocks_retry() -> None:
    writes: list[int] = []
    tool = _define(
        "refund",
        lambda args: writes.append(args["amount"]) or {"status": "done", "token": _fake_sk()},
        risk_level="mutating",
        schema=_refund_schema(),
    )
    case = ChaosCase(fault_type=FaultType.CORRUPTED_PAYLOAD, tool_name="refund", phase="after")
    injector = DeterministicFaultInjector("seed-corrupt", chaos_cases=[case])
    ledger = IdempotencyLedger(redactor=_redactor())
    inv = _pipeline(tool, ledger=ledger, injector=injector).invoke
    args = {"amount": 5}

    first = inv("refund", args, idempotency_key="refund-5", task_id="t1", step_index=1)
    assert writes == [5]
    assert (first.status, first.decision_source) == ("uncertain", "env_error")
    assert (first.commit_status, first.observed_status) == ("committed", "corrupted")
    assert first.fault_event is not None
    assert first.fault_event.fault_type is FaultType.CORRUPTED_PAYLOAD
    assert first.fault_event.commit_status == "committed"
    assert _fake_sk() not in canonical_json(first.model_dump(mode="json"))

    record = ledger.get("refund-5")
    assert record is not None
    assert (record.status, record.commit_status) == ("commit_unknown", "committed")
    assert record.observed_status == "corrupted"
    assert record.result_payload is None
    retry = inv("refund", args, idempotency_key="refund-5", task_id="t1", step_index=2)
    assert (retry.status, retry.decision_source, writes) == ("uncertain", "harness_blocked", [5])
    with pytest.raises(IdempotencyUncertainError):
        ledger.claim("refund-5", "refund", _args_hash(args))


def test_before_fault_is_env_error_and_only_failed_retryable_can_retry() -> None:
    writes: list[str] = []
    tool = _define(
        "ship_order",
        lambda args: writes.append(args["order_id"]) or {"shipped": args["order_id"]},
        risk_level="mutating",
        schema=_schema({"order_id": {"type": "string"}}, required=("order_id",)),
    )
    case = ChaosCase(
        fault_type=FaultType.TIMEOUT, tool_name="ship_order", phase="before", attempt=1
    )
    injector = DeterministicFaultInjector("seed-timeout", chaos_cases=[case])
    ledger = IdempotencyLedger(redactor=_redactor())
    inv = _pipeline(tool, ledger=ledger, injector=injector).invoke
    args = {"order_id": "O-1"}

    failed = inv("ship_order", args, idempotency_key="ship-1", task_id="t")
    assert (failed.status, failed.decision_source) == ("error", "env_error")
    assert (failed.commit_status, failed.observed_status, writes) == ("not_committed", "error", [])
    assert failed.fault_event is not None
    assert failed.fault_event.fault_type is FaultType.TIMEOUT
    record = ledger.get("ship-1")
    assert record is not None
    assert (record.status, record.commit_status) == ("failed_retryable", "not_committed")
    assert record.observed_status == "error"

    retried = inv("ship_order", args, idempotency_key="ship-1", task_id="t")
    assert (retried.status, retried.decision_source, writes) == ("ok", "executed", ["O-1"])
    assert ledger.get("ship-1").status == "committed"

    ledger.claim("terminal-key", "ship_order", _args_hash(args))
    ledger.record_failure("terminal-key", "permanent rejection", retryable=False)
    with pytest.raises(IdempotencyTerminalError):
        ledger.claim("terminal-key", "ship_order", _args_hash(args))


def test_stage5_structured_redaction_and_artifact_offload(tmp_path: Path) -> None:
    small_tool = _define("whoami", lambda args: {"token": _fake_sk(), "user": "u1"})
    big_payload = {"records": [{"note": f"{_fake_sk()} {'x' * 160}", "index": i} for i in range(2)]}
    big_tool = _define("dump_records", lambda args: big_payload)
    store = ArtifactStore(tmp_path / "artifacts", redactor=_redactor())
    inv = _pipeline(small_tool, big_tool, artifact_store=store, threshold=120).invoke

    small = inv("whoami", {})
    assert (small.status, small.payload["token"]) == ("ok", REDACTED_TOKEN)
    assert small.artifact_handle is None
    assert _fake_sk() not in canonical_json(small.model_dump(mode="json"))

    big = inv("dump_records", {})
    handle = big.artifact_handle
    assert big.status == "ok"
    assert handle is not None
    assert big.payload == handle.model_dump(mode="json")
    assert handle.char_length > 120

    stored = store.read_artifact(handle.artifact_id)
    assert "x" * 160 in stored
    assert REDACTED_TOKEN in stored
    assert _fake_sk() not in stored
    assert _fake_sk() not in canonical_json(big.model_dump(mode="json"))
    assert (tmp_path / "artifacts" / f"artifact_{handle.artifact_id}.txt").is_file()


def test_idempotency_ledger_snapshot_restore_isolation_and_tamper_guard() -> None:
    ledger = IdempotencyLedger(redactor=_redactor())
    ledger.claim("key-1", "refund", "a" * 64)
    ledger.record_outcome("key-1", "committed", "ok", {"token": _fake_sk(), "amount": 10})
    ledger.claim("key-2", "ship", "b" * 64)
    ledger.record_failure("key-2", "timeout", retryable=False)

    state = ledger.snapshot_state()
    assert isinstance(state["checksum"], str) and len(state["checksum"]) == 64
    restored = IdempotencyLedger(redactor=_redactor())
    restored.restore_state(state)
    record1 = restored.get("key-1")
    assert record1 is not None
    assert (record1.status, record1.result_payload["token"]) == ("committed", REDACTED_TOKEN)
    assert restored.get("key-2").status == "failed_terminal"
    with pytest.raises(IdempotencyTerminalError):
        restored.claim("key-2", "ship", "b" * 64)

    clean_for_copy = ledger.snapshot_state()
    fresh = IdempotencyLedger()
    fresh.restore_state(clean_for_copy)
    clean_for_copy["records"].clear()
    clean_for_copy["checksum"] = "0" * 64
    assert fresh.get("key-1") is not None
    assert ledger.get("key-1").status == "committed"

    tampered = ledger.snapshot_state()
    tampered["records"]["key-1"]["status"] = "failed_terminal"
    with pytest.raises(ValueError, match="checksum"):
        restored.restore_state(tampered)

    leaked = ledger.snapshot_state()
    leaked["records"]["key-1"]["result_payload"] = {"token": _fake_sk()}
    payload = {"version": 1, "records": leaked["records"]}
    leaked["checksum"] = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    with pytest.raises(SecretLeakError):
        fresh.restore_state(leaked)


def test_deferred_tool_discovery_search_ranking_and_schema_exposure() -> None:
    registry = ToolRegistry()
    topic_schema = _schema({"topic": {"type": "string"}})
    tools = [
        _define("refund_policy", lambda a: a, "Look up refund policy rules", schema=topic_schema),
        _define(
            "refund_order", lambda a: a, "Issue a refund for an order", schema=_refund_schema()
        ),
        _define("order_status", lambda a: a, "Check shipping status for an order"),
        _define(
            "delete_account",
            lambda a: a,
            "Delete customer account permanently",
            risk_level="high_risk",
        ),
    ]
    for tool in tools:
        registry.register(tool)
    discovery = DeferredToolDiscovery(registry)

    ranked = discovery.search_tools("refund policy", top_k=5)
    assert [item["name"] for item in ranked] == ["refund_policy", "refund_order"]
    assert set(ranked[0]) == {"name", "description", "input_schema"}
    assert ranked[0]["description"] == "Look up refund policy rules"
    top1 = discovery.search_tools("refund", top_k=1)
    assert [item["name"] for item in top1] == ["refund_policy"]
    assert discovery.search_tools("", top_k=5) == ()
    assert discovery.search_tools("unrelated zebra", top_k=5) == ()
    with pytest.raises(ValueError):
        discovery.search_tools("refund", top_k=0)


class _FakeMCPProtocol:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []

    def list_tools(self) -> list[dict[str, Any]]:
        schema = _schema({"query": {"type": "string", "minLength": 1}}, required=("query",))
        return [{"name": "search_docs", "description": "Search docs", "inputSchema": schema}]

    def call_tool(self, name: str, arguments: dict[str, str]) -> dict[str, str]:
        self.calls.append((name, dict(arguments)))
        return {"echo": arguments["query"]}


def test_mcp_tool_adapter_register_and_call_through_pipeline() -> None:
    protocol = _FakeMCPProtocol()
    adapter = MCPToolAdapter(protocol)
    registry = ToolRegistry()
    definitions = adapter.register_tools(registry)

    assert [definition.name for definition in definitions] == ["search_docs"]
    assert registry.get("search_docs").risk_level == "read_only"
    gated = adapter.list_tools(risk_level="high_risk", requires_confirmation=True)
    assert (gated[0].risk_level, gated[0].requires_confirmation) == ("high_risk", True)

    inv = ToolMiddlewarePipeline(registry, redactor=_redactor()).invoke
    outcome = inv("search_docs", {"query": "refund"})
    assert (outcome.status, outcome.payload) == ("ok", {"echo": "refund"})
    assert protocol.calls == [("search_docs", {"query": "refund"})]

    blocked = inv("search_docs", {"query": ""})
    assert blocked.decision_source == "harness_blocked"
    assert protocol.calls == [("search_docs", {"query": "refund"})]

    with pytest.raises(TypeError):
        MCPToolAdapter(object())
    with pytest.raises(TypeError):
        adapter.register_tools(object())


def test_tool_definition_outcome_immutability_and_registry_duplicates() -> None:
    tool = _define("echo", lambda args: {"echo": args})
    with pytest.raises(TypeError):
        ToolRegistry().register("not-a-tool")  # type: ignore[arg-type]

    registry = ToolRegistry()
    registry.register(tool)
    with pytest.raises(ValueError):
        registry.register(tool)
    assert registry.list_tools() == (tool,)

    outcome = ToolCallOutcome(
        status="ok",
        decision_source="executed",
        commit_status="not_mutating",
        observed_status="ok",
        payload={"nested": [1, 2]},
    )
    with pytest.raises(TypeError):
        outcome.payload["nested"].append(3)
    with pytest.raises(ValidationError):
        outcome.status = "error"  # type: ignore[misc]

    policy = ToolPolicySpec(enable_schema_validation=False)
    inv = _pipeline(
        _define("echo", lambda args: dict(args), schema=_schema({})), policy=policy
    ).invoke
    assert inv("echo", {"unexpected": True}).status == "ok"
    assert inv("missing_tool", {}).decision_source == "harness_blocked"
