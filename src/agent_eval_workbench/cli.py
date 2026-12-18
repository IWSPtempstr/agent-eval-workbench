"""Command-line interface entry point (`agenteval`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from agent_eval_workbench import __version__

app = typer.Typer(
    name="agenteval",
    help=(
        "Framework-Agnostic Agent Eval & Attribution Workbench: "
        "calibrated adjudication, Milestone DAG scoring, and counterfactual replay."
    ),
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"agenteval {__version__}")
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


def _not_implemented_yet(command_name: str) -> None:
    console.print(
        f"[yellow]Subcommand '{command_name}' is specified in "
        "docs/specs/agent-eval-workbench/design.md and scheduled for Phase 1-3.[/yellow]"
    )
    raise typer.Exit(code=2)


@app.command("run")
def run_cmd(
    benchmark: Annotated[
        str, typer.Option("--benchmark", help="Benchmark suite identifier.")
    ] = "tau2",
    model: Annotated[
        str, typer.Option("--model", help="Target agent model identifier.")
    ] = "reference",
    trials: Annotated[int, typer.Option("--trials", min=1, help="Number of uncached trials.")] = 5,
    out: Annotated[Path, typer.Option("--out", help="Output bundle path.")] = Path(
        "runs/out.eval.json"
    ),
) -> None:
    """Execute multi-turn stateful sandbox evaluations and emit immutable .eval.json bundles."""
    _ = (benchmark, model, trials, out)
    _not_implemented_yet("run")


@app.command("diff")
def diff_cmd(
    base_bundle: Annotated[Path, typer.Argument(help="Baseline .eval.json bundle.")],
    cand_bundle: Annotated[Path, typer.Argument(help="Candidate .eval.json bundle.")],
) -> None:
    """Compare two evaluation bundles across pass^k, progress score, and FinOps cost."""
    _ = (base_bundle, cand_bundle)
    _not_implemented_yet("diff")


@app.command("replay")
def replay_cmd(
    bundle_path: Annotated[Path, typer.Argument(help="Source .eval.json bundle.")],
    from_step: Annotated[
        int, typer.Option("--from-step", min=0, help="Step index to replay from.")
    ],
) -> None:
    """Restore pre-step environment snapshot and perform counterfactual single-step replay."""
    _ = (bundle_path, from_step)
    _not_implemented_yet("replay")


@app.command("calibrate")
def calibrate_cmd(
    dataset: Annotated[
        Path, typer.Option("--dataset", help="Human-labeled calibration bundle/JSONL.")
    ],
) -> None:
    """Measure Judge confusion matrix and compute Rogan-Gladen debiased pass rate + 95% CI."""
    _ = dataset
    _not_implemented_yet("calibrate")


@app.command("bundle")
def bundle_cmd(
    runs: Annotated[list[Path], typer.Argument(help="Input .eval.json run bundles.")],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output single-file HTML path.")
    ] = Path("report.html"),
) -> None:
    """Export zero-dependency single-file interactive HTML evaluation report."""
    _ = (runs, output)
    _not_implemented_yet("bundle")


@app.command("view")
def view_cmd(
    runs_dir: Annotated[Path, typer.Argument(help="Directory containing evaluation bundles.")],
    port: Annotated[int, typer.Option("--port", help="Local loopback port.")] = 8765,
) -> None:
    """Launch local 127.0.0.1 interactive trajectory dissector and human calibration viewer."""
    _ = (runs_dir, port)
    _not_implemented_yet("view")


@app.command("gate")
def gate_cmd(
    bundle_path: Annotated[Path, typer.Argument(help="Target .eval.json bundle to gate.")],
    markdown: Annotated[bool, typer.Option("--markdown", help="Emit GFM summary table.")] = False,
) -> None:
    """Evaluate CI quality and FinOps cost thresholds, returning exit code 0 or 1."""
    _ = (bundle_path, markdown)
    _not_implemented_yet("gate")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
