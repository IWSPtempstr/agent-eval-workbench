"""Command-line interface entry point (`agenteval`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from agent_eval_workbench import __version__
from agent_eval_workbench.cli_baseline import baseline_app
from agent_eval_workbench.cli_bundle_cmd import execute_bundle, execute_view
from agent_eval_workbench.cli_calibrate import execute_calibrate
from agent_eval_workbench.cli_common import run_guarded
from agent_eval_workbench.cli_gate import execute_diff, execute_gate
from agent_eval_workbench.cli_label_dp import execute_label_dp
from agent_eval_workbench.cli_mcp import mcp_cmd, skills_app
from agent_eval_workbench.cli_mine import execute_eval_dp, execute_mine
from agent_eval_workbench.cli_replay import execute_replay
from agent_eval_workbench.cli_run import execute_run
from agent_eval_workbench.server.proxy import ProxyConfig, create_proxy_app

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


@app.command("run")
def run_cmd(
    benchmark: Annotated[str, typer.Option("--benchmark", help="Benchmark identifier.")] = "tau2",
    input_path: Annotated[
        str | None, typer.Option("--input", help="OTel or Messages JSONL input path.")
    ] = None,
    cassette: Annotated[
        str | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Forbid network access.")] = False,
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Comma-separated domains (retail,airline,telecom)."),
    ] = None,
    harness: Annotated[str | None, typer.Option("--harness", help="HarnessSpec YAML path.")] = None,
    adapter: Annotated[
        str,
        typer.Option(
            "--adapter",
            help="Agent adapter (harness, reference, callable, langgraph, openai_agents, "
            "stdio, http, passive_otel, passive_messages).",
        ),
    ] = "reference",
    model: Annotated[str | None, typer.Option("--model", help="Model name.")] = None,
    adapter_target: Annotated[
        str | None,
        typer.Option(
            "--adapter-target", help="module:attr target for callable/langgraph/openai_agents."
        ),
    ] = None,
    adapter_cmd: Annotated[
        str | None, typer.Option("--adapter-cmd", help="Subprocess command for stdio adapter.")
    ] = None,
    adapter_url: Annotated[
        str | None, typer.Option("--adapter-url", help="Base URL for http adapter service.")
    ] = None,
    trials: Annotated[int, typer.Option("--trials", min=1, help="Number of trials.")] = 5,
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, help="Concurrent workers.")
    ] = 4,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    fault_rate: Annotated[
        float, typer.Option("--fault-rate", help="Chaos fault rate in [0, 1].")
    ] = 0.0,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Bypass response caches.")] = False,
    max_steps: Annotated[int, typer.Option("--max-steps", min=1, help="Max agent steps.")] = 30,
    request_timeout: Annotated[
        float, typer.Option("--request-timeout", help="Gateway request timeout (seconds).")
    ] = 60.0,
    max_budget_usd: Annotated[
        float | None, typer.Option("--max-budget-usd", help="Per-trial budget ceiling in USD.")
    ] = None,
    dataset_path: Annotated[
        str | None, typer.Option("--dataset-path", help="Benchmark dataset path.")
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Output .eval.json bundle file or directory.")
    ] = Path("runs/out.eval.json"),
) -> None:
    """Execute multi-turn sandbox evaluations and emit immutable .eval.json bundles."""

    def action() -> int:
        path = execute_run(
            benchmark=benchmark,
            input_path=input_path,
            cassette=cassette,
            offline=offline,
            domain=domain,
            harness_path=harness,
            adapter=adapter,
            model=model,
            adapter_target=adapter_target,
            adapter_cmd=adapter_cmd,
            adapter_url=adapter_url,
            trials=trials,
            concurrency=concurrency,
            seed=seed,
            fault_rate=fault_rate,
            no_cache=no_cache,
            max_steps=max_steps,
            request_timeout=request_timeout,
            max_budget_usd=max_budget_usd,
            dataset_path=dataset_path,
            out=out,
        )
        typer.echo(str(path))
        return 0

    run_guarded(action)


@app.command("diff")
def diff_cmd(
    base_bundle: Annotated[Path, typer.Argument(help="Baseline .eval.json bundle.")],
    cand_bundle: Annotated[Path, typer.Argument(help="Candidate .eval.json bundle.")],
    mode: Annotated[
        str, typer.Option("--mode", help="model-compare, adapter-compare, or harness-ablation.")
    ] = "model-compare",
    k: Annotated[int, typer.Option("--k", min=1, help="pass^k reliability order.")] = 3,
    min_coverage: Annotated[
        float, typer.Option("--min-coverage", help="Minimum task coverage gate.")
    ] = 0.90,
    min_gradable_coverage: Annotated[
        float, typer.Option("--min-gradable-coverage", help="Minimum gradable coverage gate.")
    ] = 0.90,
    max_regression_pp: Annotated[
        float, typer.Option("--max-regression-pp", help="Max allowed regression in pp.")
    ] = 5.0,
    output_format: Annotated[
        str, typer.Option("--format", help="table, json, or markdown output.")
    ] = "table",
    fail_on_regression: Annotated[
        bool,
        typer.Option("--fail-on-regression", help="Exit 1 on regression or insufficient coverage."),
    ] = False,
) -> None:
    """Compare two evaluation bundles across pass@1, pass^k, progress, FinOps, and cache."""

    def action() -> int:
        return execute_diff(
            base_bundle,
            cand_bundle,
            mode=mode,
            k=k,
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            max_regression_pp=max_regression_pp,
            output_format=output_format,
            fail_on_regression=fail_on_regression,
        )

    run_guarded(action)


@app.command("replay")
def replay_cmd(
    bundle_path: Annotated[Path, typer.Argument(help="Source .eval.json bundle.")],
    from_step: Annotated[
        int, typer.Option("--from-step", min=0, help="Step index to replay from.")
    ],
    trace_id: Annotated[
        str | None, typer.Option("--trace-id", help="Trace identifier (optional if single-trace).")
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", help="exact_replay, stateful_resume, or counterfactual_replay."),
    ] = "exact_replay",
    override_system_prompt: Annotated[
        str | None, typer.Option("--override-system-prompt", help="Prompt text or file path.")
    ] = None,
    inject_hint: Annotated[
        str | None, typer.Option("--inject-hint", help="Hint message injected into context.")
    ] = None,
    patch_memory: Annotated[
        str | None, typer.Option("--patch-memory", help="Memory patch JSON object.")
    ] = None,
    override_context_policy: Annotated[
        str | None, typer.Option("--override-context-policy", help="Context policy name or file.")
    ] = None,
    trials: Annotated[
        int, typer.Option("--trials", min=1, help="Paired counterfactual trials per arm.")
    ] = 1,
    responder_target: Annotated[
        str | None,
        typer.Option(
            "--responder-target",
            help="Optional module:attr callable for intervention-aware counterfactual replay.",
        ),
    ] = None,
    response_map: Annotated[
        str | None,
        typer.Option(
            "--response-map",
            help="Optional offline response-map JSON path/stdin for counterfactual replay.",
        ),
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Replay output bundle path.")] = None,
) -> None:
    """Restore pre-step environment snapshot and perform single-step replay."""

    def action() -> int:
        path = execute_replay(
            bundle_path,
            trace_id=trace_id,
            from_step=from_step,
            mode=mode,
            override_system_prompt=override_system_prompt,
            inject_hint=inject_hint,
            patch_memory=patch_memory,
            override_context_policy=override_context_policy,
            trials=trials,
            out=out,
            responder=responder_target,
            response_map=response_map,
        )
        typer.echo(str(path))
        return 0

    run_guarded(action)


@app.command("calibrate")
def calibrate_cmd(
    dataset: Annotated[
        Path, typer.Option("--dataset", help="Human-labeled calibration bundle/JSON.")
    ],
    eval_bundle: Annotated[
        Path | None, typer.Option("--eval-bundle", help="Target evaluation bundle for population.")
    ] = None,
    bootstrap_samples: Annotated[
        int, typer.Option("--bootstrap-samples", min=1, help="Bootstrap resamples.")
    ] = 2000,
    out: Annotated[
        Path | None, typer.Option("--out", help="Calibration report JSON output path.")
    ] = None,
) -> None:
    """Measure Judge confusion matrix and Rogan-Gladen debiased pass rate + 95% CI."""

    def action() -> int:
        path = execute_calibrate(
            dataset,
            eval_bundle=eval_bundle,
            bootstrap_samples=bootstrap_samples,
            out=out,
        )
        typer.echo(str(path))
        return 0

    run_guarded(action)


@app.command("bundle")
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
        path = execute_bundle(
            runs,
            output=output,
            calibration=calibration,
            title=title,
        )
        typer.echo(str(path))
        return 0

    run_guarded(action)


@app.command("view")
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

    run_guarded(action)


@app.command("gate")
def gate_cmd(
    candidate_bundle: Annotated[Path, typer.Argument(help="Candidate .eval.json bundle to gate.")],
    baseline: Annotated[
        Path | None, typer.Option("--baseline", help="Baseline bundle for regression diff.")
    ] = None,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Recorded cassette bundle for verification.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline deterministic mode.")] = False,
    min_pass_hat_k: Annotated[
        float, typer.Option("--min-pass-hat-k", help="Minimum pass^k threshold.")
    ] = 0.60,
    k: Annotated[int, typer.Option("--k", min=1, help="pass^k reliability order.")] = 3,
    min_coverage: Annotated[
        float, typer.Option("--min-coverage", help="Minimum task coverage threshold.")
    ] = 0.90,
    min_gradable_coverage: Annotated[
        float, typer.Option("--min-gradable-coverage", help="Minimum gradable coverage threshold.")
    ] = 0.90,
    max_regression_pp: Annotated[
        float, typer.Option("--max-regression-pp", help="Max regression in pp vs baseline.")
    ] = 5.0,
    max_cost_per_solved: Annotated[
        float, typer.Option("--max-cost-per-solved", help="Max cost per solved task in USD.")
    ] = 0.05,
    max_guardrail_violations: Annotated[
        int, typer.Option("--max-guardrail-violations", help="Max guardrail violations.")
    ] = 0,
    markdown: Annotated[bool, typer.Option("--markdown", help="Print GFM summary table.")] = False,
    max_violation_rate: Annotated[
        float | None,
        typer.Option(
            "--max-violation-rate",
            help="Decision-point gate: max calibrated/raw violation rate.",
        ),
    ] = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option("--min-pass-rate", help="Decision-point gate: min pass rate."),
    ] = None,
    max_inconclusive_rate: Annotated[
        float | None,
        typer.Option("--max-inconclusive-rate", help="Decision-point gate: max inconclusive rate."),
    ] = None,
    max_ungradable_rate: Annotated[
        float | None,
        typer.Option("--max-ungradable-rate", help="Decision-point gate: max ungradable rate."),
    ] = None,
    max_dp_violation_regression: Annotated[
        float | None,
        typer.Option(
            "--max-dp-violation-regression",
            help="Decision-point gate: max allowed violation rate increase vs baseline.",
        ),
    ] = 0.05,
    max_p95_latency_ms: Annotated[
        float | None,
        typer.Option(
            "--max-p95-latency-ms",
            help="EvalBundle gate: max per-trial P95 latency in ms.",
        ),
    ] = None,
    pr_comment_out: Annotated[
        Path | None,
        typer.Option("--pr-comment-out", help="Write GFM PR comment attribution summary to path."),
    ] = None,
    baseline_branch: Annotated[
        str | None,
        typer.Option(
            "--baseline-branch",
            help="Resolve latest passing baseline on git branch from --registry.",
        ),
    ] = None,
    registry: Annotated[
        Path | None,
        typer.Option("--registry", help="SQLite baseline registry DB path."),
    ] = None,
) -> None:
    """Evaluate CI quality and FinOps thresholds, returning exit code 0 or 1."""

    def action() -> int:
        return execute_gate(
            candidate_bundle,
            baseline=baseline,
            cassette=cassette,
            offline=offline,
            min_pass_hat_k=min_pass_hat_k,
            k=k,
            min_coverage=min_coverage,
            min_gradable_coverage=min_gradable_coverage,
            max_regression_pp=max_regression_pp,
            max_cost_per_solved=max_cost_per_solved,
            max_guardrail_violations=max_guardrail_violations,
            markdown=markdown,
            max_violation_rate=max_violation_rate,
            min_pass_rate=min_pass_rate,
            max_inconclusive_rate=max_inconclusive_rate,
            max_ungradable_rate=max_ungradable_rate,
            max_dp_violation_regression=max_dp_violation_regression,
            max_p95_latency_ms=max_p95_latency_ms,
            pr_comment_out=pr_comment_out,
            baseline_branch=baseline_branch,
            registry=registry,
        )

    run_guarded(action)


@app.command("mine")
def mine_cmd(
    out: Annotated[Path, typer.Option("--out", help="Output decision_point_benchmark JSON path.")],
    input_paths: Annotated[
        list[Path] | None,
        typer.Option("--input", help="Input .eval.json bundle (repeatable, 1+)."),
    ] = None,
    query: Annotated[str | None, typer.Option("--query", help="Behavior query.")] = None,
    behavior_id: Annotated[
        str | None, typer.Option("--behavior-id", help="Catalog behavior id.")
    ] = None,
    k_min: Annotated[int, typer.Option("--k-min", help="Minimum instances.")] = 5,
    k_max: Annotated[int, typer.Option("--k-max", help="Maximum instances.")] = 50,
    max_rounds: Annotated[int, typer.Option("--max-rounds", help="Max synthesis rounds.")] = 3,
    max_candidates: Annotated[int, typer.Option("--max-candidates", help="Max candidates.")] = 50,
    max_budget_usd: Annotated[
        float, typer.Option("--max-budget-usd", help="Hard mining budget in USD.")
    ] = 0.50,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    strong_model: Annotated[
        str | None, typer.Option("--strong-model", help="Strong model.")
    ] = None,
    fast_model: Annotated[str | None, typer.Option("--fast-model", help="Fast model.")] = None,
    reviewer_model: Annotated[
        str | None, typer.Option("--reviewer-model", help="Reviewer model.")
    ] = None,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
) -> None:
    """Mine a decision-point behavior benchmark from input evaluation bundles."""

    def action() -> int:
        return execute_mine(
            input_paths,
            query=query,
            behavior_id=behavior_id,
            out=out,
            k_min=k_min,
            k_max=k_max,
            max_rounds=max_rounds,
            max_candidates=max_candidates,
            max_budget_usd=max_budget_usd,
            seed=seed,
            strong_model=strong_model,
            fast_model=fast_model,
            reviewer_model=reviewer_model,
            cassette=cassette,
            offline=offline,
        )

    run_guarded(action)


@app.command("eval-dp")
def eval_dp_cmd(
    benchmark: Annotated[
        Path, typer.Option("--benchmark", help="Decision-point benchmark JSON path.")
    ],
    out: Annotated[Path, typer.Option("--out", help="Output decision_point_eval JSON path.")],
    model: Annotated[
        str | None, typer.Option("--model", help="Evaluated continuation model.")
    ] = "evaluated-model",
    judge_models: Annotated[
        list[str] | None,
        typer.Option("--judge-model", help="Judge model (repeatable for a panel)."),
    ] = None,
    calibration_labels: Annotated[
        Path | None,
        typer.Option("--calibration-labels", help="Optional human calibration labels JSON."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    max_budget_usd: Annotated[
        float, typer.Option("--max-budget-usd", help="Hard evaluation budget in USD.")
    ] = 0.50,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
    allow_judge_mismatch: Annotated[
        bool,
        typer.Option(
            "--allow-judge-mismatch",
            help="Allow calibration labels produced by a different judge panel.",
        ),
    ] = False,
    allow_legacy_labels: Annotated[
        bool,
        typer.Option(
            "--allow-legacy-labels",
            help="Allow legacy unscoped calibration labels without model/hash binding.",
        ),
    ] = False,
    max_turns: Annotated[
        int,
        typer.Option(
            "--max-turns",
            help="Bounded read-only rollout turns (1..5; 1 keeps v1.3 single-turn mode).",
        ),
    ] = 1,
    bundle_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--bundle",
            help="Source EvalBundle JSON path (repeatable; required when --max-turns > 1).",
        ),
    ] = None,
    simulator_model: Annotated[
        str | None,
        typer.Option(
            "--simulator-model",
            help="Trace-grounded simulator model for Tier-2 read-only misses (--max-turns > 1).",
        ),
    ] = None,
    allow_same_simulator_model: Annotated[
        bool,
        typer.Option(
            "--allow-same-simulator-model",
            help="Allow --simulator-model to match --model (--max-turns > 1).",
        ),
    ] = False,
) -> None:
    """Evaluate single- or multi-turn decision-point continuations with dual-axis scoring."""

    def action() -> int:
        return execute_eval_dp(
            benchmark,
            model=model,
            out=out,
            judge_models=judge_models,
            calibration_labels=calibration_labels,
            seed=seed,
            max_budget_usd=max_budget_usd,
            cassette=cassette,
            offline=offline,
            allow_judge_mismatch=allow_judge_mismatch,
            allow_legacy_labels=allow_legacy_labels,
            max_turns=max_turns,
            bundles=bundle_paths,
            simulator_model=simulator_model,
            allow_same_simulator_model=allow_same_simulator_model,
        )

    run_guarded(action)


@app.command("label-dp")
def label_dp_cmd(
    out: Annotated[Path, typer.Option("--out", help="Output calibration labels JSON path.")],
    benchmark: Annotated[
        Path | None, typer.Option("--benchmark", help="Decision-point benchmark JSON path.")
    ] = None,
    eval_paths: Annotated[
        list[Path] | None,
        typer.Option("--eval", help="Decision-point evaluation JSON path (repeatable)."),
    ] = None,
    bundle_paths: Annotated[
        list[Path] | None,
        typer.Option("--bundle", help="Optional source EvalBundle JSON path (repeatable)."),
    ] = None,
    judge_models: Annotated[
        list[str] | None,
        typer.Option("--judge-model", help="Judge model for blind historical labeling."),
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Max blind samples to queue.")
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic shuffle seed.")] = 42,
    max_budget_usd: Annotated[
        float, typer.Option("--max-budget-usd", help="Hard budget for historical judging.")
    ] = 0.50,
    cassette: Annotated[
        Path | None, typer.Option("--cassette", help="Cassette file or directory.")
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Offline cassette replay.")] = False,
    export_blind: Annotated[
        Path | None, typer.Option("--export-blind", help="Export blind queue JSON for non-TTY.")
    ] = None,
    import_blind: Annotated[
        Path | None, typer.Option("--import-blind", help="Import filled blind queue JSON.")
    ] = None,
    blind_meta: Annotated[
        Path | None, typer.Option("--blind-meta", help="Private blind metadata manifest path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Reset existing --out calibration records.")
    ] = False,
    merge: Annotated[
        list[Path] | None,
        typer.Option("--merge", help="Safely merge multiple 1.3.0 calibration label JSON files."),
    ] = None,
) -> None:
    """Double-blind interactive or export/import decision-point calibration labeling."""

    def action() -> int:
        if merge:
            import json as _json

            from agent_eval_workbench.analysis.baseline_registry import (
                merge_calibration_label_files,
            )

            records = merge_calibration_label_files(merge, out)
            typer.echo(_json.dumps({"out": str(out), "records": len(records)}, sort_keys=True))
            return 0
        return execute_label_dp(
            benchmark=benchmark,
            eval_paths=eval_paths,
            bundle_paths=bundle_paths,
            out=out,
            judge_models=judge_models,
            limit=limit,
            seed=seed,
            max_budget_usd=max_budget_usd,
            cassette=cassette,
            offline=offline,
            export_blind=export_blind,
            import_blind=import_blind,
            blind_meta=blind_meta,
            overwrite=overwrite,
        )

    run_guarded(action)


@app.command("proxy")
def proxy_cmd(
    upstream: Annotated[
        str, typer.Option("--upstream", help="Upstream OpenAI-compatible base URL.")
    ] = "https://api.openai.com/v1",
    host: Annotated[str, typer.Option("--host", help="Loopback bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Local bind port.")] = 8787,
    out: Annotated[Path, typer.Option("--out", help="Output .eval.json bundle path.")] = Path(
        "runs/proxy.eval.json"
    ),
    html: Annotated[
        Path | None, typer.Option("--html", help="Optional single-file HTML report output path.")
    ] = None,
    inject_key_env: Annotated[
        str | None,
        typer.Option(
            "--inject-key-env",
            help="Host env var holding real API key (enables placeholder token mode).",
        ),
    ] = None,
    placeholder_token: Annotated[
        str | None,
        typer.Option(
            "--placeholder-token", help="Explicit client placeholder token for inject mode."
        ),
    ] = None,
    pricing: Annotated[
        Path | None, typer.Option("--pricing", help="Optional pricing YAML path.")
    ] = None,
    max_budget_usd: Annotated[
        float | None, typer.Option("--max-budget-usd", help="Hard session budget ceiling in USD.")
    ] = None,
    keep_reasoning_effort: Annotated[
        bool,
        typer.Option(
            "--keep-reasoning-effort",
            help="Forward reasoning_effort instead of stripping it.",
        ),
    ] = False,
) -> None:
    """Start a zero-code-change loopback OpenAI-compatible recording proxy."""

    def action() -> int:
        import atexit

        import uvicorn

        cfg = ProxyConfig(
            upstream_url=upstream,
            host=host,
            port=port,
            out_path=out,
            html_out=html,
            inject_key_env=inject_key_env,
            placeholder_token=placeholder_token,
            omit_reasoning_effort=not keep_reasoning_effort,
            pricing_path=pricing,
            max_budget_usd=max_budget_usd,
        )
        proxy_app, state = create_proxy_app(cfg)
        atexit.register(state.flush)
        mode = "inject" if cfg.inject_key_env else "passthrough"
        console.print(
            f"[green]agenteval proxy[/green] listening on http://{cfg.host}:{cfg.port}/v1 "
            f"-> {cfg.upstream_url} (mode={mode}, out={cfg.out_path})"
        )
        if cfg.inject_key_env and cfg.placeholder_token:
            console.print(
                f"Client placeholder token (safe to pass into agent): {cfg.placeholder_token}"
            )
        uvicorn.run(proxy_app, host=cfg.host, port=cfg.port, log_level="warning")
        state.flush()
        return 0

    run_guarded(action)


app.command("mcp")(mcp_cmd)
app.add_typer(skills_app, name="skills")
app.add_typer(baseline_app, name="baseline")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
