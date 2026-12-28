"""`agenteval proxy` CLI command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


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

        from agent_eval_workbench.server.proxy import ProxyConfig, create_proxy_app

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
        typer.echo(
            f"[green]agenteval proxy[/green] listening on http://{cfg.host}:{cfg.port}/v1 "
            f"-> {cfg.upstream_url} (mode={mode}, out={cfg.out_path})"
        )
        if cfg.inject_key_env and cfg.placeholder_token:
            typer.echo(
                f"Client placeholder token (safe to pass into agent): {cfg.placeholder_token}"
            )
        uvicorn.run(proxy_app, host=cfg.host, port=cfg.port, log_level="warning")
        state.flush()
        return 0

    from agent_eval_workbench.cli.common import run_guarded

    run_guarded(action)


def register(app: typer.Typer) -> None:
    app.command("proxy")(proxy_cmd)
