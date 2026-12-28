"""`agenteval view` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def view_cmd(
    runs_dir: Annotated[Path, typer.Argument(help="Directory containing evaluation bundles.")],
    port: Annotated[int, typer.Option("--port", help="Local loopback port.")] = 8765,
    host: Annotated[str, typer.Option("--host", help="Loopback bind host.")] = "127.0.0.1",
    annotations_out: Annotated[
        Path | None, typer.Option("--annotations-out", help="Annotations JSONL output path.")
    ] = None,
    blind_queue: Annotated[
        Path | None,
        typer.Option("--blind-queue", help="Enable blind-mode UI reading only this queue JSON."),
    ] = None,
    blind_out: Annotated[
        Path | None,
        typer.Option("--blind-out", help="Independent filled blind queue JSON output path."),
    ] = None,
    registry: Annotated[
        Path | None,
        typer.Option("--registry", help="Optional SQLite baseline registry for Trend tab."),
    ] = None,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not open a browser window.")
    ] = False,
) -> None:
    """Launch local 127.0.0.1 interactive trajectory viewer and annotation UI."""

    def action() -> int:
        from agent_eval_workbench.bundle.command import execute_view

        return execute_view(
            runs_dir,
            port=port,
            host=host,
            annotations_out=annotations_out,
            blind_queue=blind_queue,
            blind_out=blind_out,
            registry=registry,
            no_browser=no_browser,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("view")(view_cmd)
