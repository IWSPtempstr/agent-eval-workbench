"""Tau2 retail tool environment built on the shared deterministic sandbox."""

from __future__ import annotations

import ast
import copy
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from agent_eval_workbench.sandbox.fault_injector import (
    DeterministicFaultInjector,
    FaultInjectionEvent,
    FaultType,
)
from agent_eval_workbench.sandbox.state_machine import SnapshotStore, StatefulSandbox

MUTATING_TOOLS = frozenset(
    {
        "cancel_pending_order",
        "modify_pending_order_address",
        "return_delivered_order_items",
    }
)

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@dataclass(frozen=True)
class ToolExecutionResult:
    """Outcome of one tool invocation including any injected fault."""

    tool_name: str
    status: Literal["ok", "tool_error", "injected_fault"]
    output: Any
    commit_status: Literal["not_mutating", "committed", "not_committed"]
    is_mutating: bool
    injected_fault_type: str | None = None
    fault_event: FaultInjectionEvent | None = None
    error_context: Any = None


def _to_mutable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_mutable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_mutable(item) for item in value]
    return copy.deepcopy(value)


def _require_arg(arguments: Mapping[str, Any], key: str) -> Any:
    if key not in arguments or arguments[key] is None:
        raise ValueError(f"missing required argument: {key}")
    return arguments[key]


def _evaluate_expression(expression: str) -> int | float:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {expression}") from exc

    def _eval(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric constants are supported")
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent is too large")
            return _BINARY_OPS[type(node.op)](left, right)
        raise ValueError(f"unsupported expression node: {type(node).__name__}")

    return _eval(tree)


class Tau2RetailEnv(StatefulSandbox):
    """Deterministic tau2 retail domain sandbox with fault-injection hooks."""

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

    def _row(self, table: str, row_id: str) -> dict[str, Any]:
        if not isinstance(self._state, Mapping):
            raise ValueError("sandbox state must be a mapping")
        rows = self._state.get(table)
        if not isinstance(rows, Mapping):
            raise ValueError(f"unknown table: {table}")
        row = rows.get(row_id)
        if not isinstance(row, dict):
            raise ValueError(f"unknown row: {table}/{row_id}")
        return row

    def _tool_find_user_id_by_name_zip(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        name = _require_arg(arguments, "name")
        zip_code = _require_arg(arguments, "zip_code")
        rows = self._state.get("users") if isinstance(self._state, Mapping) else None
        if not isinstance(rows, Mapping):
            raise ValueError("unknown table: users")
        for key, row in rows.items():
            if not isinstance(row, Mapping):
                continue
            if str(row.get("name", "")).casefold() == str(name).casefold() and str(
                row.get("zip_code", "")
            ) == str(zip_code):
                return {"user_id": row.get("user_id", key)}
        raise ValueError(f"user not found: {name} ({zip_code})")

    def _tool_get_user_details(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        user_id = str(_require_arg(arguments, "user_id"))
        return copy.deepcopy(self._row("users", user_id))

    def _tool_get_order_details(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        order_id = str(_require_arg(arguments, "order_id"))
        return copy.deepcopy(self._row("orders", order_id))

    def _tool_cancel_pending_order(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        order_id = str(_require_arg(arguments, "order_id"))
        reason = arguments.get("reason", "customer_request")
        order = self._row("orders", order_id)
        if order.get("status") != "pending":
            raise ValueError(f"order {order_id} is not pending (status={order.get('status')})")
        order["status"] = "cancelled"
        order["cancellation_reason"] = reason
        return copy.deepcopy(order)

    def _tool_modify_pending_order_address(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        order_id = str(_require_arg(arguments, "order_id"))
        address = _require_arg(arguments, "address")
        if not isinstance(address, str) or not address.strip():
            raise ValueError("address must be a non-empty string")
        order = self._row("orders", order_id)
        if order.get("status") != "pending":
            raise ValueError(f"order {order_id} is not pending (status={order.get('status')})")
        order["shipping_address"] = address
        return copy.deepcopy(order)

    def _tool_return_delivered_order_items(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        order_id = str(_require_arg(arguments, "order_id"))
        item_ids = _require_arg(arguments, "item_ids")
        if isinstance(item_ids, str) or not isinstance(item_ids, Sequence) or not item_ids:
            raise ValueError("item_ids must be a non-empty sequence of item ids")
        requested = [str(item_id) for item_id in item_ids]
        order = self._row("orders", order_id)
        if order.get("status") != "delivered":
            raise ValueError(f"order {order_id} is not delivered (status={order.get('status')})")
        items = order.get("items")
        if not isinstance(items, Sequence):
            raise ValueError(f"order {order_id} has no item list")
        available = {
            str(item.get("item_id"))
            for item in items
            if isinstance(item, Mapping) and item.get("item_id") is not None
        }
        missing = sorted(set(requested) - available)
        if missing:
            raise ValueError(f"unknown item ids for {order_id}: {', '.join(missing)}")
        order["status"] = "returned"
        order["returned_items"] = sorted(set(requested))
        return copy.deepcopy(order)

    def _tool_calculate(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        expression = _require_arg(arguments, "expression")
        try:
            return {"result": _evaluate_expression(expression)}
        except ZeroDivisionError as exc:
            raise ValueError("division by zero") from exc

    def _dispatch(self, tool_name: str, arguments: Mapping[str, Any]) -> Any:
        handlers = {
            "find_user_id_by_name_zip": self._tool_find_user_id_by_name_zip,
            "get_user_details": self._tool_get_user_details,
            "get_order_details": self._tool_get_order_details,
            "cancel_pending_order": self._tool_cancel_pending_order,
            "modify_pending_order_address": self._tool_modify_pending_order_address,
            "return_delivered_order_items": self._tool_return_delivered_order_items,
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

        if injector is not None:
            error_context = None if succeeded else output["error"]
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
                error_context=output["error"],
            )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="ok",
            output=output,
            commit_status=commit_status,
            is_mutating=is_mutating,
        )


__all__ = ["MUTATING_TOOLS", "Tau2RetailEnv", "ToolExecutionResult"]
