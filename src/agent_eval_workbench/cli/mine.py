"""`agenteval mine` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def mine_cmd(
    out: Annotated[Path, typer.Option("--out", help="Output decision_point_benchmark JSON path.")],
    input_paths: Annotated[
        list[Path] | None,
        typer.Option("--input", help="Input .eval.json bundle (repeatable, 1+)."),
    ] = None,
    query: Annotated[str | None, typer.Option("--query", help="Behavior query.")] = None,
    behavior_id: Annotated[
        str | None, typer.Option("--behavior-id", help="Catalog behavior id.")
    ] = None,
    k_min: Annotated[int, typer.Option("--k-min", help="Minimum instances.")] = 5,
    k_max: Annotated[int, typer.Option("--k-max", help="Maximum instances.")] = 50,
    max_rounds: Annotated[int, typer.Option("--max-rounds", help="Max synthesis rounds.")] = 3,
    max_candidates: Annotated[int, typer.Option("--max-candidates", help="Max candidates.")] = 50,
    max_budget_usd: Annotated[
        float, typer.Option("--max-budget-usd", help="Hard mining budget in USD.")
    ] = 0.50,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    strong_model: Annotated[
        str | None, typer.Option("--strong-model", help="Strong model.")
    ] = None,
    fast_model: Annotated[str | None, typer.Option("--fast-model", help="Fast model.")] = None,
    reviewer_model: Annotated[
        str | None, typer.Option("--reviewer-model", help="Reviewer model.")
    ] = None,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
    pricing: Annotated[
        Path | None, typer.Option("--pricing", help="Optional pricing YAML override path.")
    ] = None,
    audit_negatives: Annotated[
        int,
        typer.Option(
            "--audit-negatives",
            min=0,
            help="Audit up to N deterministic anchor-negative traces for missed violations.",
        ),
    ] = 0,
) -> None:
    """Mine a decision-point behavior benchmark from input evaluation bundles."""

    def action() -> int:
        from agent_eval_workbench.datasets.decision_point_commands import execute_mine

        return execute_mine(
            input_paths,
            query=query,
            behavior_id=behavior_id,
            out=out,
            k_min=k_min,
            k_max=k_max,
            max_rounds=max_rounds,
            max_candidates=max_candidates,
            max_budget_usd=max_budget_usd,
            seed=seed,
            strong_model=strong_model,
            fast_model=fast_model,
            reviewer_model=reviewer_model,
            cassette=cassette,
            offline=offline,
            pricing_path=pricing,
            audit_negatives=audit_negatives,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("mine")(mine_cmd)
