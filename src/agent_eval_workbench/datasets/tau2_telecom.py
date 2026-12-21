"""Tau2 telecom tool environment built on the shared deterministic sandbox."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from agent_eval_workbench.datasets.tau2_retail import (
    ToolExecutionResult,
    _evaluate_expression,
    _require_arg,
    _to_mutable,
)
from agent_eval_workbench.sandbox.fault_injector import DeterministicFaultInjector, FaultType
from agent_eval_workbench.sandbox.state_machine import SnapshotStore, StatefulSandbox

MUTATING_TOOLS = frozenset(
    {
        "toggle_data_roaming",
        "restore_mobile_data",
        "set_network_speed_tier",
        "refuel_data",
    }
)

_REFUEL_AMOUNT_KEYS = ("amount_mb", "data_mb", "megabytes", "amount")
_SPEED_TIER_KEYS = ("tier", "network_speed_tier", "speed_tier")


def _number(value: Any, *, key: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a positive number")
    if value <= 0:
        raise ValueError(f"{key} must be a positive number")
    return value


class Tau2TelecomEnv(StatefulSandbox):
    """Deterministic tau2 telecom domain sandbox with fault-injection hooks."""

    def __init__(
        self,
        initial_state: Any = None,
        *,
        store: SnapshotStore | None = None,
        fault_injector: DeterministicFaultInjector | None = None,
    ) -> None:
        normalized = _to_mutable(initial_state) if initial_state is not None else {}
        super().__init__(normalized, store=store)
        self._initial_state = self.get_state()
        self._initial_state_hash = self.get_data_hash()
        self._fault_injector = fault_injector

    @property
    def initial_state_hash(self) -> str:
        return self._initial_state_hash

    def get_initial_state(self) -> Any:
        return copy.deepcopy(self._initial_state)

    def _rows(self, table: str) -> Mapping[str, Any]:
        if not isinstance(self._state, Mapping):
            raise ValueError("sandbox state must be a mapping")
        rows = self._state.get(table)
        if not isinstance(rows, Mapping):
            raise ValueError(f"unknown table: {table}")
        return rows

    def _row(self, table: str, row_id: str) -> dict[str, Any]:
        row = self._rows(table).get(row_id)
        if not isinstance(row, dict):
            raise ValueError(f"unknown row: {table}/{row_id}")
        return row

    def _active_line(self, line_id: str) -> dict[str, Any]:
        line = self._row("lines", line_id)
        if line.get("status") == "terminated":
            raise ValueError(f"line {line_id} is terminated and cannot be modified")
        return line

    def _resolve_line_id(self, arguments: Mapping[str, Any]) -> str:
        line_id = arguments.get("line_id")
        if isinstance(line_id, str) and line_id:
            return line_id
        customer_id = arguments.get("customer_id")
        if isinstance(customer_id, str) and customer_id:
            customer = self._row("customers", customer_id)
            lines = customer.get("lines")
            if isinstance(lines, Sequence) and not isinstance(lines, (str, bytes)):
                line_ids = [str(item) for item in lines if isinstance(item, str) and item]
                if len(line_ids) == 1:
                    return line_ids[0]
            raise ValueError(f"customer {customer_id} has multiple or zero lines; pass line_id")
        raise ValueError("missing required argument: line_id")

    def _tool_get_customer_by_id(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        customer_id = str(_require_arg(arguments, "customer_id"))
        return copy.deepcopy(self._row("customers", customer_id))

    def _tool_get_line_details(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        line_id = str(_require_arg(arguments, "line_id"))
        return copy.deepcopy(self._row("lines", line_id))

    @staticmethod
    def _usage_entry(line_id: str, line: Mapping[str, Any]) -> dict[str, Any]:
        used = line.get("data_used_mb", 0)
        limit = line.get("data_limit_mb", 0)
        used_num = used if isinstance(used, (int, float)) and not isinstance(used, bool) else 0
        limit_num = limit if isinstance(limit, (int, float)) and not isinstance(limit, bool) else 0
        return {
            "line_id": line_id,
            "data_used_mb": used,
            "data_limit_mb": limit,
            "data_remaining_mb": max(0, limit_num - used_num),
            "refueled_mb": line.get("refueled_mb", 0),
        }

    def _tool_get_data_usage(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        line_id = arguments.get("line_id")
        if isinstance(line_id, str) and line_id:
            line = self._row("lines", line_id)
            return self._usage_entry(line_id, line)
        customer_id = arguments.get("customer_id")
        if not isinstance(customer_id, str) or not customer_id:
            raise ValueError("missing required argument: line_id")
        customer = self._row("customers", customer_id)
        raw_lines = customer.get("lines")
        line_ids = (
            [str(item) for item in raw_lines if isinstance(item, str) and item]
            if isinstance(raw_lines, Sequence) and not isinstance(raw_lines, (str, bytes))
            else []
        )
        entries = [self._usage_entry(lid, self._row("lines", lid)) for lid in line_ids]
        used = sum(int(entry["data_used_mb"] or 0) for entry in entries)
        limit = sum(int(entry["data_limit_mb"] or 0) for entry in entries)
        return {
            "customer_id": customer_id,
            "line_ids": line_ids,
            "lines": entries,
            "data_used_mb": used,
            "data_limit_mb": limit,
            "data_remaining_mb": max(0, limit - used),
        }

    def _tool_toggle_data_roaming(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        line_id = str(_require_arg(arguments, "line_id"))
        enabled = None
        for key in ("enabled", "roaming_enabled", "data_roaming_enabled"):
            if key in arguments and arguments[key] is not None:
                enabled = arguments[key]
                break
        if enabled is None:
            raise ValueError("missing required argument: enabled")
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        line = self._active_line(line_id)
        line["data_roaming_enabled"] = enabled
        return copy.deepcopy(line)

    def _tool_restore_mobile_data(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        line_id = str(_require_arg(arguments, "line_id"))
        line = self._active_line(line_id)
        line["mobile_data_restored"] = True
        return copy.deepcopy(line)

    def _tool_set_network_speed_tier(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        line_id = str(_require_arg(arguments, "line_id"))
        tier = None
        for key in _SPEED_TIER_KEYS:
            if key in arguments and arguments[key] is not None:
                tier = arguments[key]
                break
        if not isinstance(tier, str) or not tier.strip():
            raise ValueError("tier must be a non-empty string")
        line = self._active_line(line_id)
        line["network_speed_tier"] = tier.strip()
        return copy.deepcopy(line)

    def _tool_refuel_data(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        line_id = self._resolve_line_id(arguments)
        amount: int | float | None = None
        for key in _REFUEL_AMOUNT_KEYS:
            if key in arguments and arguments[key] is not None:
                amount = _number(arguments[key], key=key)
                break
        if amount is None:
            raise ValueError("missing required argument: amount_mb")
        line = self._active_line(line_id)
        current_limit = line.get("data_limit_mb", 0)
        if isinstance(current_limit, bool) or not isinstance(current_limit, (int, float)):
            current_limit = 0
        current_refueled = line.get("refueled_mb", 0)
        if isinstance(current_refueled, bool) or not isinstance(current_refueled, (int, float)):
            current_refueled = 0
        line["data_limit_mb"] = current_limit + amount
        line["refueled_mb"] = current_refueled + amount
        return copy.deepcopy(line)

    def _tool_calculate(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        expression = _require_arg(arguments, "expression")
        try:
            return {"result": _evaluate_expression(expression)}
        except ZeroDivisionError as exc:
            raise ValueError("division by zero") from exc

    def _dispatch(self, tool_name: str, arguments: Mapping[str, Any]) -> Any:
        handlers = {
            "get_customer_by_id": self._tool_get_customer_by_id,
            "get_line_details": self._tool_get_line_details,
            "get_data_usage": self._tool_get_data_usage,
            "toggle_data_roaming": self._tool_toggle_data_roaming,
            "restore_mobile_data": self._tool_restore_mobile_data,
            "set_network_speed_tier": self._tool_set_network_speed_tier,
            "refuel_data": self._tool_refuel_data,
            "calculate": self._tool_calculate,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            raise ValueError(f"unknown tool: {tool_name}")
        return handler(arguments)

    def apply_reference_action(self, tool_name: str, arguments: Mapping[str, Any]) -> Any:
        """Apply one reference action directly without fault injection."""
        return self._dispatch(tool_name, dict(arguments))

    def execute_tool(
        self,
        task_id: str,
        step_index: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        attempt: int | None = None,
    ) -> ToolExecutionResult:
        """Execute one tool call with deterministic before/after fault hooks."""
        if not isinstance(arguments, Mapping):
            raise TypeError("arguments must be a mapping")
        is_mutating = tool_name in MUTATING_TOOLS
        injector = self._fault_injector
        if injector is not None:
            before = injector.before_hook(task_id, step_index, tool_name, attempt=attempt)
            if before is not None:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    status="injected_fault",
                    output={"error": before.message, "fault_type": before.fault_type.value},
                    commit_status="not_committed",
                    is_mutating=is_mutating,
                    injected_fault_type=before.fault_type.value,
                    fault_event=before,
                )

        try:
            output = self._dispatch(tool_name, dict(arguments))
            succeeded = True
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            message = str(exc) or type(exc).__name__
            output = {"error": message}
            succeeded = False

        commit_status: Literal["not_mutating", "committed", "not_committed"]
        if not succeeded:
            commit_status = "not_committed" if is_mutating else "not_mutating"
        elif is_mutating:
            commit_status = "committed"
        else:
            commit_status = "not_mutating"
        error_context = None if succeeded else output["error"]

        if injector is not None:
            after = injector.after_hook(
                task_id,
                step_index,
                tool_name,
                result=output,
                attempt=attempt,
                commit_status=commit_status,
                error_context=error_context,
            )
            if after is not None:
                corrupted = after.corrupted_payload
                if succeeded:
                    if after.fault_type is FaultType.CORRUPTED_PAYLOAD and corrupted is not None:
                        fault_output = corrupted
                    else:
                        fault_output = {
                            "error": after.message,
                            "fault_type": after.fault_type.value,
                        }
                else:
                    fault_output = {
                        "error": error_context,
                        "fault_type": after.fault_type.value,
                        "injected_fault_message": after.message,
                    }
                return ToolExecutionResult(
                    tool_name=tool_name,
                    status="injected_fault",
                    output=fault_output,
                    commit_status=commit_status,
                    is_mutating=is_mutating,
                    injected_fault_type=after.fault_type.value,
                    fault_event=after,
                    error_context=error_context,
                )

        if not succeeded:
            return ToolExecutionResult(
                tool_name=tool_name,
                status="tool_error",
                output=output,
                commit_status=commit_status,
                is_mutating=is_mutating,
                error_context=error_context,
            )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="ok",
            output=output,
            commit_status=commit_status,
            is_mutating=is_mutating,
        )


__all__ = ["MUTATING_TOOLS", "Tau2TelecomEnv", "ToolExecutionResult"]
