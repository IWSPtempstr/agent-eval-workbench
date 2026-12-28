"""Command-line interface entry point (`agenteval`)."""

from __future__ import annotations

from typing import Annotated

import typer

app = typer.Typer(
    name="agenteval",
    help=(
        "Framework-Agnostic Agent Eval & Attribution Workbench: "
        "passive trace ingestion, decision-point evaluation, calibrated adjudication, "
        "CI gates, and zero-Node reports."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        from agent_eval_workbench import __version__

        typer.echo(f"agenteval {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def root_callback(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            help="Show package version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """Root callback for global options."""


def _register_commands() -> None:
    from agent_eval_workbench.cli import (
        bundle,
        diff,
        eval_dp,
        gate,
        ingest,
        label_dp,
        mine,
        proxy,
        view,
    )
    from agent_eval_workbench.cli.baseline import baseline_app
    from agent_eval_workbench.cli.mcp import mcp_cmd
    from agent_eval_workbench.cli.retro import retro_app
    from agent_eval_workbench.cli.skills import skills_app

    for module in (ingest, diff, bundle, view, gate, mine, eval_dp, label_dp, proxy):
        module.register(app)
    app.command("mcp")(mcp_cmd)
    app.add_typer(skills_app, name="skills")
    app.add_typer(baseline_app, name="baseline")
    app.add_typer(retro_app, name="retro")


_register_commands()


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
