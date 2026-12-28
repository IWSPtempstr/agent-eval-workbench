"""`agenteval retro` CLI: preview | validate | verify | apply (thin command wrappers)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

retro_app = typer.Typer(
    name="retro",
    help="Controlled retrospective patch preview, validation, paired verification, and apply.",
    no_args_is_help=True,
)


@retro_app.command("preview")
def retro_preview_cmd(
    policy: Annotated[Path, typer.Option("--policy", help="Operator policy JSON path.")],
    patch: Annotated[Path, typer.Option("--patch", help="RetroPatch JSON path.")],
    registry: Annotated[Path | None, typer.Option("--registry")] = None,
    bundle: Annotated[Path | None, typer.Option("--bundle")] = None,
    benchmark: Annotated[Path | None, typer.Option("--benchmark")] = None,
) -> None:
    """Preview deterministic rendered target bytes and redacted diff without writing."""

    def action() -> int:
        from agent_eval_workbench.analysis.retro_apply import execute_retro_preview

        return execute_retro_preview(
            policy_path=policy,
            patch_path=patch,
            registry_override=registry,
            bundle_path=bundle,
            benchmark_path=benchmark,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


@retro_app.command("validate")
def retro_validate_cmd(
    policy: Annotated[Path, typer.Option("--policy", help="Operator policy JSON path.")],
    patch: Annotated[Path, typer.Option("--patch", help="RetroPatch JSON path.")],
    bundle: Annotated[Path | None, typer.Option("--bundle")] = None,
    benchmark: Annotated[Path | None, typer.Option("--benchmark")] = None,
    attribution: Annotated[Path | None, typer.Option("--attribution")] = None,
    registry: Annotated[Path | None, typer.Option("--registry")] = None,
) -> None:
    """Validate a RetroPatch under Law 3/4/5 with zero disk writes (exit 2 on reject)."""

    def action() -> int:
        from agent_eval_workbench.analysis.retro_apply import execute_retro_validate

        return execute_retro_validate(
            policy_path=policy,
            patch_path=patch,
            registry_override=registry,
            bundle_path=bundle,
            benchmark_path=benchmark,
            attribution_path=attribution,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


@retro_app.command("verify")
def retro_verify_cmd(
    policy: Annotated[Path, typer.Option("--policy", help="Operator policy JSON path.")],
    patch: Annotated[Path, typer.Option("--patch", help="RetroPatch JSON path.")],
    benchmark: Annotated[Path, typer.Option("--benchmark", help="Benchmark JSON path.")],
    model: Annotated[str, typer.Option("--model", help="Evaluated continuation model.")],
    out_evidence: Annotated[
        Path, typer.Option("--out-evidence", help="Sealed promotion evidence output path.")
    ],
    judge_models: Annotated[list[str] | None, typer.Option("--judge-model")] = None,
    calibration_labels: Annotated[Path | None, typer.Option("--calibration-labels")] = None,
    bundles: Annotated[list[Path] | None, typer.Option("--bundle")] = None,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    max_budget_usd: Annotated[float, typer.Option("--max-budget-usd")] = 0.50,
    cassette: Annotated[Path | None, typer.Option("--cassette")] = None,
    offline: Annotated[bool, typer.Option("--offline")] = False,
    max_turns: Annotated[int, typer.Option("--max-turns")] = 1,
    simulator_model: Annotated[str | None, typer.Option("--simulator-model")] = None,
    allow_same_simulator: Annotated[bool, typer.Option("--allow-same-simulator-model")] = False,
    pricing: Annotated[Path | None, typer.Option("--pricing")] = None,
    allow_judge_mismatch: Annotated[bool, typer.Option("--allow-judge-mismatch")] = False,
    allow_legacy_labels: Annotated[bool, typer.Option("--allow-legacy-labels")] = False,
    registry: Annotated[Path | None, typer.Option("--registry")] = None,
) -> None:
    """Run paired baseline/candidate verification and issue sealed promotion evidence."""

    def action() -> int:
        from agent_eval_workbench.analysis.retro_verify import execute_retro_verify

        return execute_retro_verify(
            policy_path=policy,
            patch_path=patch,
            benchmark_path=benchmark,
            out_evidence=out_evidence,
            model=model,
            judge_models=judge_models,
            calibration_labels=calibration_labels,
            bundle_paths=bundles,
            seed=seed,
            max_budget_usd=max_budget_usd,
            cassette=cassette,
            offline=offline,
            max_turns=max_turns,
            simulator_model=simulator_model,
            allow_same_simulator_model=allow_same_simulator,
            pricing_path=pricing,
            allow_judge_mismatch=allow_judge_mismatch,
            allow_legacy_labels=allow_legacy_labels,
            registry_override=registry,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


@retro_app.command("apply")
def retro_apply_cmd(
    policy: Annotated[Path, typer.Option("--policy", help="Operator policy JSON path.")],
    patch: Annotated[Path, typer.Option("--patch", help="RetroPatch JSON path.")],
    evidence: Annotated[Path, typer.Option("--evidence", help="Promotion evidence JSON path.")],
    allow_stale: Annotated[
        bool, typer.Option("--allow-stale", help="Allow stale generation (records override).")
    ] = False,
    registry: Annotated[Path | None, typer.Option("--registry")] = None,
    bundle: Annotated[Path | None, typer.Option("--bundle")] = None,
    benchmark: Annotated[Path | None, typer.Option("--benchmark")] = None,
) -> None:
    """Apply an issued RetroPatch under exclusive lock and durable fsync transaction."""

    def action() -> int:
        from agent_eval_workbench.analysis.retro_apply import execute_retro_apply

        return execute_retro_apply(
            policy_path=policy,
            patch_path=patch,
            evidence_path=evidence,
            allow_stale=allow_stale,
            registry_override=registry,
            bundle_path=bundle,
            benchmark_path=benchmark,
        )

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


__all__ = ["retro_app"]
