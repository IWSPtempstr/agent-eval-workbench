"""`agenteval eval-dp` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def eval_dp_cmd(
    benchmark: Annotated[
        Path, typer.Option("--benchmark", help="Decision-point benchmark JSON path.")
    ],
    out: Annotated[Path, typer.Option("--out", help="Output decision_point_eval JSON path.")],
    model: Annotated[
        str | None, typer.Option("--model", help="Evaluated continuation model.")
    ] = "evaluated-model",
    judge_models: Annotated[
        list[str] | None,
        typer.Option("--judge-model", help="Judge model (repeatable for a panel)."),
    ] = None,
    calibration_labels: Annotated[
        Path | None,
        typer.Option("--calibration-labels", help="Optional human calibration labels JSON."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    max_budget_usd: Annotated[
        float, typer.Option("--max-budget-usd", help="Hard evaluation budget in USD.")
    ] = 0.50,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
    allow_judge_mismatch: Annotated[
        bool,
        typer.Option(
            "--allow-judge-mismatch",
            help="Allow calibration labels produced by a different judge panel.",
        ),
    ] = False,
    allow_legacy_labels: Annotated[
        bool,
        typer.Option(
            "--allow-legacy-labels",
            help="Allow legacy unscoped calibration labels without model/hash binding.",
        ),
    ] = False,
    max_turns: Annotated[
        int,
        typer.Option(
            "--max-turns",
            help="Bounded read-only rollout turns (1..5; 1 keeps v1.3 single-turn mode).",
        ),
    ] = 1,
    bundle_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--bundle",
            help="Source EvalBundle JSON path (repeatable; required when --max-turns > 1).",
        ),
    ] = None,
    simulator_model: Annotated[
        str | None,
        typer.Option(
            "--simulator-model",
            help="Trace-grounded simulator model for Tier-2 read-only misses (--max-turns > 1).",
        ),
    ] = None,
    allow_same_simulator_model: Annotated[
        bool,
        typer.Option(
            "--allow-same-simulator-model",
            help="Allow --simulator-model to match --model (--max-turns > 1).",
        ),
    ] = False,
    pricing: Annotated[
        Path | None, typer.Option("--pricing", help="Optional pricing YAML override path.")
    ] = None,
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, max=16, help="Concurrent workers (1..16).")
    ] = 1,
    system_appendix: Annotated[
        Path | None,
        typer.Option(
            "--system-appendix",
            help="Optional system appendix injected only into continuation requests.",
        ),
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            "--reasoning-effort",
            help="Optional reasoning_effort sent only on continuation requests (e.g. low).",
        ),
    ] = None,
) -> None:
    """Evaluate single- or multi-turn decision-point continuations with dual-axis scoring."""

    def action() -> int:
        from agent_eval_workbench.datasets.decision_point_commands import execute_eval_dp

        return execute_eval_dp(
            benchmark,
            model=model,
            out=out,
            judge_models=judge_models,
            calibration_labels=calibration_labels,
            seed=seed,
            max_budget_usd=max_budget_usd,
            cassette=cassette,
            offline=offline,
            allow_judge_mismatch=allow_judge_mismatch,
            allow_legacy_labels=allow_legacy_labels,
            max_turns=max_turns,
            bundles=bundle_paths,
            simulator_model=simulator_model,
            allow_same_simulator_model=allow_same_simulator_model,
            pricing_path=pricing,
            concurrency=concurrency,
            system_appendix=system_appendix,
            reasoning_effort=reasoning_effort,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("eval-dp")(eval_dp_cmd)
