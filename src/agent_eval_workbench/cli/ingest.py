"""`agenteval ingest` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def ingest_cmd(
    input_path: Annotated[Path, typer.Option("--input", help="OTel or Messages JSONL input path.")],
    adapter: Annotated[
        str,
        typer.Option(
            "--adapter",
            help="Passive ingestion adapter (passive_otel or passive_messages).",
        ),
    ] = "passive_messages",
    benchmark: Annotated[str, typer.Option("--benchmark", help="Benchmark identifier.")] = "custom",
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Comma-separated domain labels."),
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name.")] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    cassette: Annotated[
        str | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
    out: Annotated[Path, typer.Option("--out", help="Output .eval.json bundle path.")] = Path(
        "runs/ingest.eval.json"
    ),
) -> None:
    """Ingest passive OTel or Messages JSONL into a redacted .eval.json bundle."""

    def action() -> int:
        from agent_eval_workbench.otel.ingest_bundle import execute_ingest

        path = execute_ingest(
            input_path,
            adapter=adapter,
            benchmark=benchmark,
            domain=domain,
            model=model,
            seed=seed,
            cassette=cassette,
            offline=offline,
            out=out,
        )
        typer.echo(str(path))
        return 0

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("ingest")(ingest_cmd)
