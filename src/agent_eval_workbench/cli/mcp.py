"""`agenteval mcp` read-only stdio server command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def mcp_cmd(
    root_dir: Annotated[
        Path | None,
        typer.Option("--root-dir", help="Restrict readable files to this existing directory."),
    ] = None,
) -> None:
    """Start the pure read-only stdio MCP diagnostic server (zero non-JSON-RPC stdout)."""

    def action() -> int:
        from agent_eval_workbench.analysis.io_safety import AnalysisError, validate_root_dir
        from agent_eval_workbench.cli.common import EXIT_OK, CLIConfigError
        from agent_eval_workbench.mcp_server import run_stdio_mcp_server

        try:
            validated_root = validate_root_dir(root_dir)
        except AnalysisError as exc:
            raise CLIConfigError(exc.message) from None
        run_stdio_mcp_server(root_dir=validated_root)
        return EXIT_OK

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


__all__ = ["mcp_cmd"]
