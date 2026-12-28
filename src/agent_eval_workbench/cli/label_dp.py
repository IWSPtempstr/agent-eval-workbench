"""`agenteval label-dp` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def label_dp_cmd(
    out: Annotated[Path, typer.Option("--out", help="Output calibration labels JSON path.")],
    benchmark: Annotated[
        Path | None, typer.Option("--benchmark", help="Decision-point benchmark JSON path.")
    ] = None,
    eval_paths: Annotated[
        list[Path] | None,
        typer.Option("--eval", help="Decision-point evaluation JSON path (repeatable)."),
    ] = None,
    bundle_paths: Annotated[
        list[Path] | None,
        typer.Option("--bundle", help="Optional source EvalBundle JSON path (repeatable)."),
    ] = None,
    judge_models: Annotated[
        list[str] | None,
        typer.Option("--judge-model", help="Judge model for blind historical labeling."),
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Max blind samples to queue.")
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic shuffle seed.")] = 42,
    max_budget_usd: Annotated[
        float, typer.Option("--max-budget-usd", help="Hard budget for historical judging.")
    ] = 0.50,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
    export_blind: Annotated[
        Path | None, typer.Option("--export-blind", help="Export blind queue JSON for non-TTY.")
    ] = None,
    import_blind: Annotated[
        Path | None, typer.Option("--import-blind", help="Import filled blind queue JSON.")
    ] = None,
    blind_meta: Annotated[
        Path | None, typer.Option("--blind-meta", help="Private blind metadata manifest path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Reset existing --out calibration records.")
    ] = False,
    merge: Annotated[
        list[Path] | None,
        typer.Option("--merge", help="Safely merge multiple 1.3.0 calibration label JSON files."),
    ] = None,
) -> None:
    """Double-blind interactive or export/import decision-point calibration labeling."""

    def action() -> int:
        from agent_eval_workbench.evaluation.label_dp_command import execute_label_dp

        if merge:
            import json as _json

            from agent_eval_workbench.analysis.baseline_registry import (
                merge_calibration_label_files,
            )

            records = merge_calibration_label_files(merge, out)
            typer.echo(_json.dumps({"out": str(out), "records": len(records)}, sort_keys=True))
            return 0
        return execute_label_dp(
            benchmark=benchmark,
            eval_paths=eval_paths,
            bundle_paths=bundle_paths,
            out=out,
            judge_models=judge_models,
            limit=limit,
            seed=seed,
            max_budget_usd=max_budget_usd,
            cassette=cassette,
            offline=offline,
            export_blind=export_blind,
            import_blind=import_blind,
            blind_meta=blind_meta,
            overwrite=overwrite,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("label-dp")(label_dp_cmd)
