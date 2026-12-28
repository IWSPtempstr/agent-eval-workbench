"""`agenteval skills` CLI subcommands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

skills_app = typer.Typer(
    name="skills",
    help="Inspect and install built-in agenteval skills (agenteval-run, agenteval-analyst).",
    no_args_is_help=True,
)


@skills_app.command("path")
def skills_path_cmd() -> None:
    """Print the packaged skills directory path and available skill names."""

    def action() -> int:
        from agent_eval_workbench.cli.common import EXIT_OK
        from agent_eval_workbench.cli.skills_io import ALLOWED_SKILLS, skills_resource_path

        path = skills_resource_path()
        typer.echo(str(path))
        for name in ALLOWED_SKILLS:
            typer.echo(f"  - {name}")
        return EXIT_OK

    from agent_eval_workbench.cli.common import run_guarded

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
        from agent_eval_workbench.cli.common import EXIT_ERROR, EXIT_OK
        from agent_eval_workbench.cli.skills_io import install_skills

        results = install_skills(target=target, dest=dest, skill=skill, force=force)
        had_error = False
        for item in results:
            if item.status == "error":
                had_error = True
                typer.echo(f"ERROR {item.skill}: {item.message}", err=True)
            else:
                typer.echo(f"{item.status.upper()} {item.skill}: {item.target_path}")
        return EXIT_ERROR if had_error else EXIT_OK

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


__all__ = ["skills_app"]
