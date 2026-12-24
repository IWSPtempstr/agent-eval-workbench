"""Decision-point (dual-axis) gate evaluation branch for `agenteval gate`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from agent_eval_workbench.cli_common import CLIConfigError

console = Console()


def _fmt_rate(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _validate_gate_rate(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CLIConfigError(f"{name} must be a number in [0, 1]")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise CLIConfigError(f"{name} must be a finite rate in [0, 1]")
    return number


def execute_decision_point_gate(
    document: Any,
    *,
    max_violation_rate: float | None,
    min_pass_rate: float | None,
    max_inconclusive_rate: float | None,
    max_ungradable_rate: float | None,
    markdown: bool,
) -> int:
    from agent_eval_workbench.schemas.decision_point import DecisionPointEvaluation

    thresholds = {
        "max_violation_rate": _validate_gate_rate("--max-violation-rate", max_violation_rate),
        "min_pass_rate": _validate_gate_rate("--min-pass-rate", min_pass_rate),
        "max_inconclusive_rate": _validate_gate_rate(
            "--max-inconclusive-rate", max_inconclusive_rate
        ),
        "max_ungradable_rate": _validate_gate_rate("--max-ungradable-rate", max_ungradable_rate),
    }
    try:
        evaluation = DecisionPointEvaluation.model_validate(document)
    except Exception as exc:  # noqa: BLE001 - schema errors map to exit code 2
        raise CLIConfigError(f"invalid decision_point_eval schema: {exc}") from None
    calibration = evaluation.calibration
    if (
        calibration.calibration_status == "calibrated"
        and calibration.rogan_gladen_violation_rate is not None
    ):
        violation_rate = calibration.rogan_gladen_violation_rate
        violation_source = "calibrated_rogan_gladen"
    else:
        violation_rate = evaluation.raw_violation_rate
        violation_source = "raw_violation_rate"
    specs = (
        (
            "violation_rate",
            violation_rate,
            thresholds["max_violation_rate"],
            "<=",
            violation_source,
        ),
        (
            "pass_rate",
            evaluation.pass_rate,
            thresholds["min_pass_rate"],
            ">=",
            "pass/(pass+fail)",
        ),
        (
            "inconclusive_rate",
            evaluation.inconclusive_rate,
            thresholds["max_inconclusive_rate"],
            "<=",
            "inconclusive/total",
        ),
        (
            "ungradable_rate",
            evaluation.ungradable_rate,
            thresholds["max_ungradable_rate"],
            "<=",
            "ungradable/total",
        ),
    )
    checks: list[dict[str, Any]] = []
    for name, value, threshold, operator, source in specs:
        if threshold is None:
            status = "skip"
            detail = f"{name}={_fmt_rate(value)} (no threshold configured)"
        elif value is None:
            status = "fail"
            detail = f"{name} unavailable ({source})"
        else:
            ok = value <= threshold if operator == "<=" else value >= threshold
            status = "pass" if ok else "fail"
            detail = f"{name}={_fmt_rate(value)} {operator} {_fmt_rate(threshold)} ({source})"
        checks.append(
            {
                "name": name,
                "value": value,
                "threshold": threshold,
                "operator": operator,
                "status": status,
                "detail": detail,
                "source": source,
            }
        )
    failures = [check for check in checks if check["status"] == "fail"]
    passed = not failures
    if markdown:
        typer.echo(_decision_point_gate_markdown(evaluation, checks, passed=passed))
    else:
        table = Table(title="Decision Point Gate (dual-axis)")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        table.add_column("Detail")
        for check in checks:
            threshold = (
                "n/a"
                if check["threshold"] is None
                else f"{check['operator']} {_fmt_rate(check['threshold'])}"
            )
            table.add_row(
                str(check["name"]),
                _fmt_rate(check["value"]),
                threshold,
                str(check["status"]).upper(),
                str(check["detail"]),
            )
        console.print(table)
        typer.echo("GATE PASS" if passed else "GATE FAIL")
    if failures:
        typer.echo(
            "gate_failure: " + "; ".join(str(item["detail"]) for item in failures),
            err=True,
        )
    return 0 if passed else 1


def _decision_point_gate_markdown(evaluation: Any, checks: Sequence[Any], *, passed: bool) -> str:
    lines = [
        "## Decision Point Gate (dual-axis)",
        "",
        "| Metric | Value | Threshold | Status | Source |",
        "| --- | --- | --- | --- | --- |",
    ]
    for check in checks:
        threshold = (
            "n/a"
            if check["threshold"] is None
            else f"{check['operator']} {_fmt_rate(check['threshold'])}"
        )
        lines.append(
            f"| {check['name']} | {_fmt_rate(check['value'])} | {threshold} | "
            f"{str(check['status']).upper()} | {check['source']} |"
        )
    lines.extend(
        [
            "",
            f"Evaluation: `{evaluation.evaluation_sha256}`",
            f"Overall: **{'PASS' if passed else 'FAIL'}**",
        ]
    )
    return "\n".join(lines)
