"""Tau2 airline tool environment built on the shared deterministic sandbox."""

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
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
    }
)


def _require_nonnegative_int(arguments: Mapping[str, Any], key: str) -> int:
    value = _require_arg(arguments, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _flight_reference(item: Any) -> str:
    if isinstance(item, str) and item.strip():
        return item
    if isinstance(item, Mapping):
        for key in ("flight_number", "flight_id", "id"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
    raise ValueError("each flight must reference a flight_number")


class Tau2AirlineEnv(StatefulSandbox):
    """Deterministic tau2 airline domain sandbox with fault-injection hooks."""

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

    def _rows(self, table: str) -> Mapping[str, Any]:
        if not isinstance(self._state, Mapping):
            raise ValueError("sandbox state must be a mapping")
        rows = self._state.get(table)
        if not isinstance(rows, Mapping):
            raise ValueError(f"unknown table: {table}")
        return rows

    def _confirmed_reservation(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        reservation_id = str(_require_arg(arguments, "reservation_id"))
        reservation = self._row("reservations", reservation_id)
        if reservation.get("status") != "confirmed":
            raise ValueError(
                f"reservation {reservation_id} is not confirmed "
                f"(status={reservation.get('status')})"
            )
        return reservation

    def _tool_get_user_details(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        user_id = str(_require_arg(arguments, "user_id"))
        return copy.deepcopy(self._row("users", user_id))

    def _tool_get_reservation_details(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        reservation_id = str(_require_arg(arguments, "reservation_id"))
        return copy.deepcopy(self._row("reservations", reservation_id))

    def _tool_search_direct_flight(self, arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
        origin = str(_require_arg(arguments, "origin"))
        destination = str(_require_arg(arguments, "destination"))
        date = str(_require_arg(arguments, "date"))
        matches: list[tuple[str, dict[str, Any]]] = []
        for key, row in sorted(self._rows("flights").items(), key=lambda item: str(item[0])):
            if not isinstance(row, Mapping):
                continue
            if (
                str(row.get("origin", "")).casefold() == origin.casefold()
                and str(row.get("destination", "")).casefold() == destination.casefold()
                and str(row.get("date", "")) == date
            ):
                matches.append((str(key), copy.deepcopy(dict(row))))
        return [row for _, row in matches]

    def _tool_cancel_reservation(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        reservation = self._confirmed_reservation(arguments)
        reservation["status"] = "cancelled"
        return copy.deepcopy(reservation)

    def _tool_update_reservation_flights(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        reservation = self._confirmed_reservation(arguments)
        raw_flights = _require_arg(arguments, "flights")
        if (
            isinstance(raw_flights, (str, bytes))
            or not isinstance(raw_flights, Sequence)
            or not raw_flights
        ):
            raise ValueError("flights must be a non-empty sequence")
        flights_table = self._rows("flights")
        normalized: list[dict[str, Any]] = []
        for item in raw_flights:
            flight_ref = _flight_reference(item)
            if flight_ref not in flights_table:
                raise ValueError(f"unknown flight: {flight_ref}")
            normalized.append(
                copy.deepcopy(dict(item)) if isinstance(item, Mapping) else {"flight_number": item}
            )
        reservation["flights"] = normalized
        if "cabin" in arguments and arguments["cabin"] is not None:
            reservation["cabin"] = arguments["cabin"]
        if "payment_id" in arguments and arguments["payment_id"] is not None:
            reservation["payment_id"] = arguments["payment_id"]
        return copy.deepcopy(reservation)

    def _tool_update_reservation_baggages(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        reservation = self._confirmed_reservation(arguments)
        total = _require_nonnegative_int(arguments, "total_baggages")
        nonfree = _require_nonnegative_int(arguments, "nonfree_baggages")
        if nonfree > total:
            raise ValueError("nonfree_baggages cannot exceed total_baggages")
        reservation["total_baggages"] = total
        reservation["nonfree_baggages"] = nonfree
        if "payment_id" in arguments and arguments["payment_id"] is not None:
            reservation["payment_id"] = arguments["payment_id"]
        return copy.deepcopy(reservation)

    def _tool_calculate(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        expression = _require_arg(arguments, "expression")
        try:
            return {"result": _evaluate_expression(expression)}
        except ZeroDivisionError as exc:
            raise ValueError("division by zero") from exc

    def _dispatch(self, tool_name: str, arguments: Mapping[str, Any]) -> Any:
        handlers = {
            "get_user_details": self._tool_get_user_details,
            "get_reservation_details": self._tool_get_reservation_details,
            "search_direct_flight": self._tool_search_direct_flight,
            "cancel_reservation": self._tool_cancel_reservation,
            "update_reservation_flights": self._tool_update_reservation_flights,
            "update_reservation_baggages": self._tool_update_reservation_baggages,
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


__all__ = ["MUTATING_TOOLS", "Tau2AirlineEnv", "ToolExecutionResult"]
