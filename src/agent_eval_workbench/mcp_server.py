"""Stdio MCP diagnostic server exposing 9 read-only tools, replay facade, and 2 skill prompts."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ContentBlock, TextContent
from pydantic import ValidationError

from agent_eval_workbench.analysis import (
    AnalysisError,
    ReplayPolicy,
    SharedBudgetLedger,
    get_calibration,
    get_decision_point_report,
    get_metrics,
    get_state_diff,
    get_trace_slice,
    get_violations,
    list_failures,
    redact_deep,
    run_counterfactual_replay,
    validate_root_dir,
    verify_citations,
)
from agent_eval_workbench.cli_skills import ALLOWED_SKILLS, read_skill_markdown
from agent_eval_workbench.security import SecretRedactor

MCP_INSTRUCTIONS = (
    "Agent Eval & Attribution Workbench diagnostic server (read-only by default). "
    "Before evaluating runs or diagnosing failures, call get_prompt('agenteval-run') "
    "or get_prompt('agenteval-analyst') for the full workflow discipline. "
    "Never mentally compute pass^k, CPS, CIs, or confusion matrices; always cite "
    "verified trace_id/step_index/quote via verify_citations."
)

# Exact public parameter allowlists (no privilege-escalation parameters exposed).
_TOOL_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "get_metrics": frozenset({"bundle_path", "baseline_path", "k"}),
    "get_calibration": frozenset({"calibration_path"}),
    "list_failures": frozenset({"bundle_path", "domain", "category", "limit"}),
    "get_trace_slice": frozenset({"bundle_path", "trace_id", "start_step", "end_step"}),
    "get_violations": frozenset({"bundle_path", "trace_id"}),
    "get_state_diff": frozenset({"bundle_path", "trace_id"}),
    "verify_citations": frozenset({"bundle_path", "citations"}),
    "get_decision_point_report": frozenset({"path"}),
    "run_counterfactual_replay": frozenset(
        {"bundle_path", "trace_id", "from_step", "intervention", "trials"}
    ),
}


@dataclass(frozen=True)
class ServerContext:
    """Immutable server-side policy injected via closure (never client-writable)."""

    root_dir: Path | None
    replay_policy: ReplayPolicy
    budget_ledger: SharedBudgetLedger
    redactor: SecretRedactor


def _safe_error(
    code: str,
    message: str,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    return {
        "status": "error",
        "error_code": code,
        "error": redact_deep(redactor.redact_text(message), redactor),
    }


def _to_mcp_result(payload: dict[str, Any], redactor: SecretRedactor) -> Any:
    cleaned = redact_deep(payload, redactor)
    text = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    return ([TextContent(type="text", text=text)], cleaned)


def _format_validation_error(exc: ValidationError, redactor: SecretRedactor) -> str:
    """Summarize Pydantic validation errors without echoing raw input values."""
    parts: list[str] = []
    for err in exc.errors(include_input=False, include_url=False):
        loc = ".".join(str(x) for x in err.get("loc", ())) or "arguments"
        err_type = str(err.get("type", "invalid"))
        parts.append(f"{loc}: {err_type}")
    summary = "; ".join(parts[:8]) or "invalid tool arguments"
    return redactor.redact_text(summary)


def _configure_stderr_logging(redactor: SecretRedactor) -> None:
    """Ensure non-protocol logs go strictly to stderr with secret redaction."""

    class _RedactingFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            msg = record.getMessage()
            record.msg = redactor.redact_text(msg)
            record.args = ()
            return True

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.addFilter(_RedactingFilter())
    root = logging.getLogger("mcp")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    root.propagate = False


class _SafeFastMCP(FastMCP):
    """FastMCP wrapper enforcing extra-arg rejection and redacted error frames."""

    def __init__(self, *args: Any, redactor: SecretRedactor, **kwargs: Any) -> None:
        self._redactor = redactor
        super().__init__(*args, **kwargs)

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> Sequence[ContentBlock] | dict[str, Any]:
        allowed = _TOOL_ALLOWED_KEYS.get(name)
        if allowed is None:
            return _to_mcp_result(
                _safe_error("unknown_tool", f"unknown tool: {name}", self._redactor),
                self._redactor,
            )
        if not isinstance(arguments, dict):
            return _to_mcp_result(
                _safe_error(
                    "invalid_arguments", "tool arguments must be a JSON object", self._redactor
                ),
                self._redactor,
            )
        extra = sorted(k for k in arguments if k not in allowed)
        if extra:
            return _to_mcp_result(
                _safe_error(
                    "unexpected_argument",
                    f"unexpected argument(s): {', '.join(extra)}",
                    self._redactor,
                ),
                self._redactor,
            )
        try:
            raw_result = await super().call_tool(name, arguments)
        except ValidationError as exc:
            return _to_mcp_result(
                _safe_error(
                    "invalid_arguments",
                    _format_validation_error(exc, self._redactor),
                    self._redactor,
                ),
                self._redactor,
            )
        except AnalysisError as exc:
            return _to_mcp_result(
                _safe_error(exc.code, exc.message, self._redactor),
                self._redactor,
            )
        except Exception as exc:  # noqa: BLE001 - never leak raw secrets in MCP error frames
            # FastMCP may wrap Pydantic ValidationError inside ToolError message.
            if isinstance(exc.__cause__, ValidationError):
                return _to_mcp_result(
                    _safe_error(
                        "invalid_arguments",
                        _format_validation_error(exc.__cause__, self._redactor),
                        self._redactor,
                    ),
                    self._redactor,
                )
            return _to_mcp_result(
                _safe_error(
                    "tool_error",
                    f"tool execution failed ({type(exc).__name__})",
                    self._redactor,
                ),
                self._redactor,
            )
        if isinstance(raw_result, tuple) and len(raw_result) == 2:
            _, structured = raw_result
            if isinstance(structured, dict):
                return _to_mcp_result(structured, self._redactor)
        if isinstance(raw_result, dict):
            return _to_mcp_result(raw_result, self._redactor)
        return raw_result


def create_mcp_server(
    *,
    root_dir: str | Path | None = None,
    replay_policy: ReplayPolicy | None = None,
    redactor: SecretRedactor | None = None,
) -> FastMCP:
    """Build a configured FastMCP server with 9 tools and 2 verbatim skill prompts."""
    active_redactor = redactor or SecretRedactor()
    validated_root = validate_root_dir(root_dir)
    policy = replay_policy or ReplayPolicy(allow_live=False)
    ledger = SharedBudgetLedger(policy.max_budget_usd)
    ctx = ServerContext(
        root_dir=validated_root,
        replay_policy=policy,
        budget_ledger=ledger,
        redactor=active_redactor,
    )

    server = _SafeFastMCP(
        "agent-eval-workbench",
        instructions=MCP_INSTRUCTIONS,
        redactor=active_redactor,
        log_level="WARNING",
    )

    def _run_sync(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            res = fn(*args, root_dir=ctx.root_dir, redactor=ctx.redactor, **kwargs)
        except AnalysisError as exc:
            return _safe_error(exc.code, exc.message, ctx.redactor)
        return redact_deep(res, ctx.redactor)

    @server.tool(name="get_metrics")
    def tool_get_metrics(
        bundle_path: str,
        baseline_path: str | None = None,
        k: int = 3,
    ) -> dict[str, Any]:
        """Compute fixed-cohort metrics, Track A dispatch, or strict common-cohort diff."""
        return _run_sync(get_metrics, bundle_path, baseline_path=baseline_path, k=k)

    @server.tool(name="get_calibration")
    def tool_get_calibration(calibration_path: str) -> dict[str, Any]:
        """Read and normalize CLI or Phase 4 judge calibration JSON reports."""
        return _run_sync(get_calibration, calibration_path)

    @server.tool(name="list_failures")
    def tool_list_failures(
        bundle_path: str,
        domain: str | None = None,
        category: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Return failure Pareto summary with excluded and ungradable runs separated."""
        return _run_sync(
            list_failures,
            bundle_path,
            domain=domain,
            category=category,
            limit=limit,
        )

    @server.tool(name="get_trace_slice")
    def tool_get_trace_slice(
        bundle_path: str,
        trace_id: str,
        start_step: int = 0,
        end_step: int = 10,
    ) -> dict[str, Any]:
        """Return a redacted closed-interval [start_step, end_step] slice of a trace."""
        return _run_sync(
            get_trace_slice,
            bundle_path,
            trace_id,
            start_step=start_step,
            end_step=end_step,
        )

    @server.tool(name="get_violations")
    def tool_get_violations(bundle_path: str, trace_id: str) -> dict[str, Any]:
        """Return violated constraints only (violated=True) with MAST codes and recovery."""
        return _run_sync(get_violations, bundle_path, trace_id)

    @server.tool(name="get_state_diff")
    def tool_get_state_diff(bundle_path: str, trace_id: str) -> dict[str, Any]:
        """Return terminal_state_diff, guardrail_violated, and hashes for a trace."""
        return _run_sync(get_state_diff, bundle_path, trace_id)

    @server.tool(name="get_decision_point_report")
    def tool_get_decision_point_report(path: str) -> dict[str, Any]:
        """Read a redacted decision-point benchmark or dual-axis evaluation report."""
        return _run_sync(get_decision_point_report, path)

    @server.tool(name="verify_citations")
    def tool_verify_citations(
        bundle_path: str,
        citations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Strictly verify trace_id, step_index, and optional raw-value quotes."""
        return _run_sync(verify_citations, bundle_path, citations)

    @server.tool(name="run_counterfactual_replay")
    async def tool_run_counterfactual_replay(
        bundle_path: str,
        trace_id: str,
        from_step: int,
        intervention: dict[str, Any],
        trials: int = 1,
    ) -> dict[str, Any]:
        """Run a server-policy-gated counterfactual replay using value-only patch keys."""
        try:
            res = await run_counterfactual_replay(
                bundle_path,
                trace_id,
                from_step,
                intervention,
                trials=trials,
                policy=ctx.replay_policy,
                budget_ledger=ctx.budget_ledger,
                root_dir=ctx.root_dir,
                redactor=ctx.redactor,
            )
        except AnalysisError as exc:
            return _safe_error(exc.code, exc.message, ctx.redactor)
        return redact_deep(res, ctx.redactor)

    for skill_name in ALLOWED_SKILLS:

        def _make_prompt(name: str):
            def _prompt() -> str:
                return read_skill_markdown(name)

            return _prompt

        server.prompt(
            name=skill_name,
            description=f"Full verbatim {skill_name} SKILL.md workflow instructions.",
        )(_make_prompt(skill_name))

    return server


def run_stdio_mcp_server(
    *,
    root_dir: str | Path | None = None,
    replay_policy: ReplayPolicy | None = None,
) -> None:
    """Run the MCP diagnostic server over stdio with redacted stderr logging."""
    redactor = SecretRedactor()
    _configure_stderr_logging(redactor)
    server = create_mcp_server(
        root_dir=root_dir,
        replay_policy=replay_policy,
        redactor=redactor,
    )
    server.run(transport="stdio")


__all__ = ["MCP_INSTRUCTIONS", "ServerContext", "create_mcp_server", "run_stdio_mcp_server"]
