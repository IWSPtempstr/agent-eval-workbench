"""Decision-point (dual-axis) gate evaluation branch with v1.5 baseline regression."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from agent_eval_workbench.analysis.gate_v15 import (
    PR_COMMENT_MARKER,
    escape_md_inline,
    write_pr_comment_file,
)
from agent_eval_workbench.cli.common import CLIConfigError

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


def _is_calibrated_valid(evaluation: Any) -> bool:
    cal = evaluation.calibration
    return (
        cal.calibration_status == "calibrated"
        and cal.ci_status == "valid"
        and cal.rogan_gladen_violation_rate is not None
    )


def _validate_unique_verdict_map(evaluation: Any, label: str) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for verdict in evaluation.verdicts:
        if verdict.instance_id in mapping:
            raise CLIConfigError(
                f"duplicate instance_id {verdict.instance_id!r} in {label} decision_point_eval"
            )
        mapping[verdict.instance_id] = verdict
    return mapping


def execute_decision_point_gate(
    document: Any,
    *,
    baseline_doc: Any | None = None,
    max_violation_rate: float | None,
    min_pass_rate: float | None,
    max_inconclusive_rate: float | None,
    max_ungradable_rate: float | None,
    max_dp_violation_regression: float | None = 0.05,
    markdown: bool,
    pr_comment_out: Path | None = None,
    staleness_warnings: Sequence[str] = (),
    label_records: Sequence[Any] | None = None,
) -> int:
    from agent_eval_workbench.schemas.decision_point import DecisionPointEvaluation

    thresholds = {
        "max_violation_rate": _validate_gate_rate("--max-violation-rate", max_violation_rate),
        "min_pass_rate": _validate_gate_rate("--min-pass-rate", min_pass_rate),
        "max_inconclusive_rate": _validate_gate_rate(
            "--max-inconclusive-rate", max_inconclusive_rate
        ),
        "max_ungradable_rate": _validate_gate_rate("--max-ungradable-rate", max_ungradable_rate),
        "max_dp_violation_regression": _validate_gate_rate(
            "--max-dp-violation-regression", max_dp_violation_regression
        ),
    }
    try:
        evaluation = DecisionPointEvaluation.model_validate(document)
    except Exception as exc:  # noqa: BLE001 - schema errors map to exit code 2
        raise CLIConfigError(f"invalid decision_point_eval schema: {exc}") from None

    if not staleness_warnings:
        from agent_eval_workbench.analysis.baseline_registry import check_calibration_staleness

        staleness_warnings = check_calibration_staleness(
            evaluation,
            expected_benchmark_sha256=evaluation.benchmark_sha256,
            label_records=label_records,
        )

    cand_map = _validate_unique_verdict_map(evaluation, "candidate")
    if _is_calibrated_valid(evaluation):
        violation_rate = evaluation.calibration.rogan_gladen_violation_rate
        violation_source = "calibrated_rogan_gladen"
    else:
        violation_rate = evaluation.raw_violation_rate
        violation_source = "raw_violation_rate"

    specs: list[tuple[str, float | None, float | None, str, str]] = [
        (
            "violation_rate",
            violation_rate,
            thresholds["max_violation_rate"],
            "<=",
            violation_source,
        ),
        ("pass_rate", evaluation.pass_rate, thresholds["min_pass_rate"], ">=", "pass/(pass+fail)"),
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
    ]

    newly_violating: list[dict[str, Any]] = []
    delta_info: dict[str, Any] | None = None
    if baseline_doc is not None:
        try:
            base_eval = DecisionPointEvaluation.model_validate(baseline_doc)
        except Exception as exc:  # noqa: BLE001
            raise CLIConfigError(f"invalid baseline decision_point_eval schema: {exc}") from None
        if base_eval.benchmark_sha256 != evaluation.benchmark_sha256:
            raise CLIConfigError(
                f"baseline benchmark_sha256={base_eval.benchmark_sha256} != "
                f"candidate benchmark_sha256={evaluation.benchmark_sha256}"
            )
        base_map = _validate_unique_verdict_map(base_eval, "baseline")
        if set(base_map) != set(cand_map):
            raise CLIConfigError(
                "baseline and candidate decision_point_eval instance_id sets must match exactly"
            )
        # Same-metric comparison: RG iff BOTH are calibrated && valid; else BOTH raw
        if _is_calibrated_valid(base_eval) and _is_calibrated_valid(evaluation):
            base_v = base_eval.calibration.rogan_gladen_violation_rate
            cand_v = evaluation.calibration.rogan_gladen_violation_rate
            cmp_source = "calibrated_rogan_gladen"
        else:
            base_v = base_eval.raw_violation_rate
            cand_v = evaluation.raw_violation_rate
            cmp_source = "raw_violation_rate"
        delta_v = (cand_v - base_v) if (cand_v is not None and base_v is not None) else None
        specs.append(
            (
                "violation_rate_regression",
                delta_v,
                thresholds["max_dp_violation_regression"],
                "<=",
                cmp_source,
            )
        )
        for iid in sorted(cand_map):
            bv = base_map[iid]
            cv = cand_map[iid]
            if bv.verdict_status != "fail" and cv.verdict_status == "fail":
                newly_violating.append({"instance_id": iid, "evidence_quote": cv.evidence_quote})
        delta_info = {
            "source": cmp_source,
            "baseline_sha256": base_eval.evaluation_sha256,
            "delta_violation_rate": delta_v,
            "delta_pass_rate": (
                (evaluation.pass_rate - base_eval.pass_rate)
                if (evaluation.pass_rate is not None and base_eval.pass_rate is not None)
                else None
            ),
            "delta_inconclusive_rate": (
                (evaluation.inconclusive_rate - base_eval.inconclusive_rate)
                if (
                    evaluation.inconclusive_rate is not None
                    and base_eval.inconclusive_rate is not None
                )
                else None
            ),
            "newly_violating": newly_violating,
        }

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
    md_text = _decision_point_gate_markdown(
        evaluation,
        checks,
        passed=passed,
        delta_info=delta_info,
        staleness_warnings=staleness_warnings,
    )
    if pr_comment_out is not None:
        write_pr_comment_file(pr_comment_out, f"{PR_COMMENT_MARKER}\n{md_text}")
    if markdown:
        typer.echo(md_text)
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
    for warn in staleness_warnings:
        typer.echo(f"calibration_staleness: {warn}", err=True)
    if failures:
        typer.echo(
            "gate_failure: " + "; ".join(str(item["detail"]) for item in failures),
            err=True,
        )
    return 0 if passed else 1


def _decision_point_gate_markdown(
    evaluation: Any,
    checks: Sequence[Any],
    *,
    passed: bool,
    delta_info: dict[str, Any] | None = None,
    staleness_warnings: Sequence[str] = (),
) -> str:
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
    if staleness_warnings:
        lines.append("")
        for warn in staleness_warnings:
            lines.append(f"> **calibration_staleness**: {escape_md_inline(warn)}")
    if delta_info is not None:
        lines.extend(
            [
                "",
                "<details><summary>Decision Point Regression Attribution</summary>",
                "",
                f"- Baseline: `{delta_info['baseline_sha256']}` (source: `{delta_info['source']}`)",
                f"- `Δviolation_rate`: `{_fmt_rate(delta_info['delta_violation_rate'])}` · "
                f"`Δpass_rate`: `{_fmt_rate(delta_info['delta_pass_rate'])}` · "
                f"`Δinconclusive_rate`: `{_fmt_rate(delta_info['delta_inconclusive_rate'])}`",
            ]
        )
        nv = delta_info["newly_violating"]
        if nv:
            lines.extend(["", "| Newly Violating Instance | Evidence Quote |", "| --- | --- |"])
            for item in nv:
                iid = escape_md_inline(item["instance_id"])
                quote = escape_md_inline(item["evidence_quote"], max_chars=200)
                lines.append(f"| `{iid}` | {quote} |")
        else:
            lines.append("- Newly violating instances: `0`")
        lines.extend(["", "</details>"])
    return "\n".join(lines)
