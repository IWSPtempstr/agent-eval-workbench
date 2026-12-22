"""Typer CLI subcommands for `agenteval mcp` and `agenteval skills`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated

import typer

from agent_eval_workbench.analysis import ReplayPolicy, validate_root_dir
from agent_eval_workbench.analysis.io_safety import AnalysisError
from agent_eval_workbench.cli_common import EXIT_ERROR, EXIT_OK, CLIConfigError, run_guarded
from agent_eval_workbench.cli_skills import (
    ALLOWED_SKILLS,
    install_skills,
    skills_resource_path,
)
from agent_eval_workbench.mcp_server import run_stdio_mcp_server

skills_app = typer.Typer(
    name="skills",
    help="Inspect and install built-in agenteval skills (agenteval-run, agenteval-analyst).",
    no_args_is_help=True,
)


def _validate_mcp_policy(
    *,
    allow_live: bool,
    max_budget_usd: float | None,
    max_trials_per_arm: int,
) -> ReplayPolicy:
    if max_trials_per_arm < 1:
        raise CLIConfigError("--max-trials-per-arm must be >= 1")
    if max_budget_usd is not None and (not math.isfinite(max_budget_usd) or max_budget_usd <= 0):
        raise CLIConfigError("--max-budget-usd must be a finite positive number")
    if allow_live:
        if max_budget_usd is None:
            raise CLIConfigError("--allow-live requires finite positive --max-budget-usd")
        # This CLI release does not attach a live gateway responder directly;
        # refuse a hollow --allow-live flag loudly instead of pretending it works.
        raise CLIConfigError(
            "--allow-live requires a server-side trusted replay responder "
            "(not yet configurable via CLI flags); use Python create_mcp_server(replay_policy=...) "
            "or run `agenteval replay` directly"
        )
    return ReplayPolicy(
        allow_live=False,
        max_budget_usd=max_budget_usd,
        max_trials_per_arm=max_trials_per_arm,
    )


def mcp_cmd(
    root_dir: Annotated[
        Path | None,
        typer.Option("--root-dir", help="Restrict readable files to this existing directory."),
    ] = None,
    allow_live: Annotated[
        bool,
        typer.Option(
            "--allow-live",
            help="Enable server-side live replay (requires --max-budget-usd and responder).",
        ),
    ] = False,
    max_budget_usd: Annotated[
        float | None,
        typer.Option("--max-budget-usd", help="Shared session budget ceiling in USD."),
    ] = None,
    max_trials_per_arm: Annotated[
        int,
        typer.Option("--max-trials-per-arm", min=1, help="Max trials per counterfactual arm."),
    ] = 1,
) -> None:
    """Start the read-only stdio MCP diagnostic server (zero non-JSON-RPC stdout)."""

    def action() -> int:
        try:
            validated_root = validate_root_dir(root_dir)
        except AnalysisError as exc:
            raise CLIConfigError(exc.message) from None
        policy = _validate_mcp_policy(
            allow_live=allow_live,
            max_budget_usd=max_budget_usd,
            max_trials_per_arm=max_trials_per_arm,
        )
        run_stdio_mcp_server(root_dir=validated_root, replay_policy=policy)
        return EXIT_OK

    run_guarded(action)


@skills_app.command("path")
def skills_path_cmd() -> None:
    """Print the packaged skills directory path and available skill names."""

    def action() -> int:
        path = skills_resource_path()
        typer.echo(str(path))
        for name in ALLOWED_SKILLS:
            typer.echo(f"  - {name}")
        return EXIT_OK

    run_guarded(action)


@skills_app.command("install")
def skills_install_cmd(
    target: Annotated[
        str,
        typer.Option("--target", help="Target host: auto, claude, codex, cursor, or dir."),
    ] = "auto",
    dest: Annotated[
        Path | None,
        typer.Option("--dest", help="Destination directory (required when --target dir)."),
    ] = None,
    skill: Annotated[
        str | None,
        typer.Option("--skill", help="Single skill name to install (default: both skills)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite existing regular SKILL.md files."),
    ] = False,
) -> None:
    """Install built-in skills atomically without overwriting existing files by default."""

    def action() -> int:
        results = install_skills(target=target, dest=dest, skill=skill, force=force)
        had_error = False
        for item in results:
            if item.status == "error":
                had_error = True
                typer.echo(f"ERROR {item.skill}: {item.message}", err=True)
            else:
                typer.echo(f"{item.status.upper()} {item.skill}: {item.target_path}")
        return EXIT_ERROR if had_error else EXIT_OK

    run_guarded(action)
