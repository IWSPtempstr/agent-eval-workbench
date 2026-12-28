"""`agenteval baseline` CLI subcommands backed by local SQLite baseline registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

baseline_app = typer.Typer(
    name="baseline",
    help="Record, resolve, and inspect redacted derived baseline trends (SQLite).",
    no_args_is_help=True,
)


@baseline_app.command("record")
def baseline_record_cmd(
    artifact: Annotated[Path, typer.Argument(help="EvalBundle or decision_point_eval JSON path.")],
    registry: Annotated[Path, typer.Option("--registry", help="SQLite registry DB path.")],
    branch: Annotated[str, typer.Option("--branch", help="Git branch name.")] = "main",
    git_sha: Annotated[str | None, typer.Option("--git-sha", help="Git commit SHA.")] = None,
    gate_passed: Annotated[
        bool | None,
        typer.Option("--gate-passed/--gate-failed", help="Explicit CI gate pass/fail status."),
    ] = None,
    k: Annotated[int, typer.Option("--k", min=1, help="pass^k order.")] = 3,
    model: Annotated[str | None, typer.Option("--model", help="Optional model override.")] = None,
    pass_hat_k: Annotated[float | None, typer.Option("--pass-hat-k")] = None,
    cost_per_solved: Annotated[float | None, typer.Option("--cost-per-solved")] = None,
    p95_latency_ms: Annotated[float | None, typer.Option("--p95-latency-ms")] = None,
) -> None:
    """Record redacted derived metrics for a baseline run into SQLite."""

    def action() -> int:
        from agent_eval_workbench.analysis.baseline_registry import record_baseline_run
        from agent_eval_workbench.cli.common import EXIT_OK, CLIConfigError

        if gate_passed is None:
            raise CLIConfigError("explicit --gate-passed or --gate-failed is required")
        row = record_baseline_run(
            registry,
            artifact_path=artifact,
            git_branch=branch,
            git_sha=git_sha,
            gate_passed=gate_passed,
            k=k,
            model_override=model,
            pass_hat_k=pass_hat_k,
            cost_per_solved=cost_per_solved,
            p95_latency_ms=p95_latency_ms,
        )
        typer.echo(json.dumps(row, sort_keys=True))
        return EXIT_OK

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


@baseline_app.command("resolve")
def baseline_resolve_cmd(
    candidate: Annotated[Path, typer.Argument(help="Candidate artifact to match against.")],
    registry: Annotated[Path, typer.Option("--registry", help="SQLite registry DB path.")],
    branch: Annotated[str, typer.Option("--branch", help="Baseline git branch.")] = "main",
    k: Annotated[int, typer.Option("--k", min=1, help="pass^k order.")] = 3,
    model: Annotated[str | None, typer.Option("--model", help="Optional model override.")] = None,
) -> None:
    """Resolve latest passing baseline path and verify its SHA-256 bytes."""

    def action() -> int:
        from agent_eval_workbench.analysis.baseline_registry import resolve_baseline_artifact
        from agent_eval_workbench.analysis.formats import detect_metrics_format
        from agent_eval_workbench.cli.common import EXIT_OK, CLIConfigError, parse_json_document

        doc = parse_json_document(candidate)
        if not isinstance(doc, dict):
            raise CLIConfigError("candidate artifact must be a JSON object")
        fmt = detect_metrics_format(doc)
        atype = "decision_point_eval" if fmt == "decision_point_eval" else "eval_bundle"
        path = resolve_baseline_artifact(
            registry,
            candidate_path=candidate,
            candidate_doc=doc,
            artifact_type=atype,
            git_branch=branch,
            k=k,
            model_override=model,
        )
        typer.echo(str(path))
        return EXIT_OK

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


@baseline_app.command("trend")
def baseline_trend_cmd(
    registry: Annotated[Path, typer.Option("--registry", help="SQLite registry DB path.")],
    artifact_type: Annotated[str | None, typer.Option("--artifact-type")] = None,
    branch: Annotated[str | None, typer.Option("--branch")] = None,
    model: Annotated[str | None, typer.Option("--model")] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=500)] = 50,
) -> None:
    """Emit chronological trend rows from the SQLite registry as JSON."""

    def action() -> int:
        from agent_eval_workbench.analysis.baseline_registry import query_baseline_trend
        from agent_eval_workbench.cli.common import EXIT_OK

        rows = query_baseline_trend(
            registry,
            artifact_type=artifact_type,
            git_branch=branch,
            model=model,
            limit=limit,
        )
        typer.echo(json.dumps(rows, indent=2, sort_keys=True))
        return EXIT_OK

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


__all__ = ["baseline_app"]
