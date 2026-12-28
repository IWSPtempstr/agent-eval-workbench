"""`agenteval bundle` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def bundle_cmd(
    runs: Annotated[list[Path], typer.Argument(help="Input .eval.json run bundles.")],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output HTML path or directory.")
    ] = Path("report.html"),
    calibration: Annotated[
        Path | None, typer.Option("--calibration", help="Calibration JSON report.")
    ] = None,
    title: Annotated[str | None, typer.Option("--title", help="Report title.")] = None,
) -> None:
    """Export zero-dependency single-file interactive HTML evaluation report."""

    def action() -> int:
        from agent_eval_workbench.bundle.command import execute_bundle

        path = execute_bundle(
            runs,
            output=output,
            calibration=calibration,
            title=title,
        )
        typer.echo(str(path))
        return 0

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("bundle")(bundle_cmd)
