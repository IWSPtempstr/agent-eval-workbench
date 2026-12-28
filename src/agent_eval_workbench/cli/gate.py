"""`agenteval gate` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def gate_cmd(
    candidate_bundle: Annotated[Path, typer.Argument(help="Candidate .eval.json bundle to gate.")],
    baseline: Annotated[
        Path | None, typer.Option("--baseline", help="Baseline bundle for regression diff.")
    ] = None,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Recorded cassette bundle for verification.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline deterministic mode.")] = False,
    min_pass_hat_k: Annotated[
        float, typer.Option("--min-pass-hat-k", help="Minimum pass^k threshold.")
    ] = 0.60,
    k: Annotated[int, typer.Option("--k", min=1, help="pass^k reliability order.")] = 3,
    min_coverage: Annotated[
        float, typer.Option("--min-coverage", help="Minimum task coverage threshold.")
    ] = 0.90,
    min_gradable_coverage: Annotated[
        float, typer.Option("--min-gradable-coverage", help="Minimum gradable coverage threshold.")
    ] = 0.90,
    max_regression_pp: Annotated[
        float, typer.Option("--max-regression-pp", help="Max regression in pp vs baseline.")
    ] = 5.0,
    max_cost_per_solved: Annotated[
        float, typer.Option("--max-cost-per-solved", help="Max cost per solved task in USD.")
    ] = 0.05,
    max_guardrail_violations: Annotated[
        int, typer.Option("--max-guardrail-violations", help="Max guardrail violations.")
    ] = 0,
    markdown: Annotated[bool, typer.Option("--markdown", help="Print GFM summary table.")] = False,
    max_violation_rate: Annotated[
        float | None,
        typer.Option(
            "--max-violation-rate",
            help="Decision-point gate: max calibrated/raw violation rate.",
        ),
    ] = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option("--min-pass-rate", help="Decision-point gate: min pass rate."),
    ] = None,
    max_inconclusive_rate: Annotated[
        float | None,
        typer.Option("--max-inconclusive-rate", help="Decision-point gate: max inconclusive rate."),
    ] = None,
    max_ungradable_rate: Annotated[
        float | None,
        typer.Option("--max-ungradable-rate", help="Decision-point gate: max ungradable rate."),
    ] = None,
    max_dp_violation_regression: Annotated[
        float | None,
        typer.Option(
            "--max-dp-violation-regression",
            help="Decision-point gate: max allowed violation rate increase vs baseline.",
        ),
    ] = 0.05,
    max_p95_latency_ms: Annotated[
        float | None,
        typer.Option(
            "--max-p95-latency-ms",
            help="EvalBundle gate: max per-trial P95 latency in ms.",
        ),
    ] = None,
    pr_comment_out: Annotated[
        Path | None,
        typer.Option("--pr-comment-out", help="Write GFM PR comment attribution summary to path."),
    ] = None,
    baseline_branch: Annotated[
        str | None,
        typer.Option(
            "--baseline-branch",
            help="Resolve latest passing baseline on git branch from --registry.",
        ),
    ] = None,
    registry: Annotated[
        Path | None,
        typer.Option("--registry", help="SQLite baseline registry DB path."),
    ] = None,
    calibration_labels: Annotated[
        Path | None,
        typer.Option(
            "--calibration-labels",
            help="Optional human calibration labels JSON for provenance verification.",
        ),
    ] = None,
) -> None:
    """Evaluate CI quality and FinOps thresholds, returning exit code 0 or 1."""

    def action() -> int:
        from agent_eval_workbench.analysis.gate import execute_gate

        return execute_gate(
            candidate_bundle,
            baseline=baseline,
            cassette=cassette,
            offline=offline,
            min_pass_hat_k=min_pass_hat_k,
            k=k,
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            max_regression_pp=max_regression_pp,
            max_cost_per_solved=max_cost_per_solved,
            max_guardrail_violations=max_guardrail_violations,
            markdown=markdown,
            max_violation_rate=max_violation_rate,
            min_pass_rate=min_pass_rate,
            max_inconclusive_rate=max_inconclusive_rate,
            max_ungradable_rate=max_ungradable_rate,
            max_dp_violation_regression=max_dp_violation_regression,
            max_p95_latency_ms=max_p95_latency_ms,
            pr_comment_out=pr_comment_out,
            baseline_branch=baseline_branch,
            registry=registry,
            calibration_labels=calibration_labels,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("gate")(gate_cmd)
