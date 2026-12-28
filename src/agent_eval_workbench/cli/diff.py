"""`agenteval diff` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def diff_cmd(
    base_bundle: Annotated[Path, typer.Argument(help="Baseline .eval.json bundle.")],
    cand_bundle: Annotated[Path, typer.Argument(help="Candidate .eval.json bundle.")],
    mode: Annotated[
        str, typer.Option("--mode", help="model-compare, adapter-compare, or harness-ablation.")
    ] = "model-compare",
    k: Annotated[int, typer.Option("--k", min=1, help="pass^k reliability order.")] = 3,
    min_coverage: Annotated[
        float, typer.Option("--min-coverage", help="Minimum task coverage gate.")
    ] = 0.90,
    min_gradable_coverage: Annotated[
        float, typer.Option("--min-gradable-coverage", help="Minimum gradable coverage gate.")
    ] = 0.90,
    max_regression_pp: Annotated[
        float, typer.Option("--max-regression-pp", help="Max allowed regression in pp.")
    ] = 5.0,
    output_format: Annotated[
        str, typer.Option("--format", help="table, json, or markdown output.")
    ] = "table",
    fail_on_regression: Annotated[
        bool,
        typer.Option("--fail-on-regression", help="Exit 1 on regression or insufficient coverage."),
    ] = False,
) -> None:
    """Compare two evaluation bundles across pass@1, pass^k, progress, FinOps, and cache."""

    def action() -> int:
        from agent_eval_workbench.analysis.gate import execute_diff

        return execute_diff(
            base_bundle,
            cand_bundle,
            mode=mode,
            k=k,
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            max_regression_pp=max_regression_pp,
            output_format=output_format,
            fail_on_regression=fail_on_regression,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("diff")(diff_cmd)
