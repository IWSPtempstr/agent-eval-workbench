"""`agenteval bundle` report export command and `agenteval view` server launch."""

from __future__ import annotations

import webbrowser
from pathlib import Path

import uvicorn

from agent_eval_workbench.analysis.bundles import load_report_payloads
from agent_eval_workbench.bundle import export_report_dir, export_report_html
from agent_eval_workbench.cli.common import CLIConfigError, parse_json_document
from agent_eval_workbench.security import SecretRedactor


def execute_bundle(
    runs: list[str | Path],
    *,
    output: str | Path = "report.html",
    calibration: str | Path | None = None,
    title: str | None = None,
) -> Path:
    """Export a zero-Node.js single-file HTML report or directory report."""

    if not runs:
        raise CLIConfigError("at least one run bundle is required")
    payloads = load_report_payloads(runs)
    calibration_payload = None
    if calibration is not None:
        calibration_payload = parse_json_document(calibration)
    redactor = SecretRedactor()
    target = Path(output)
    kwargs: dict[str, object] = {"calibration": calibration_payload, "redactor": redactor}
    if title is not None:
        kwargs["title"] = title
    is_dir_target = (target.exists() and target.is_dir()) or target.suffix.lower() != ".html"
    if is_dir_target:
        return export_report_dir(payloads, target, **kwargs)  # type: ignore[arg-type]
    return export_report_html(payloads, target, **kwargs)  # type: ignore[arg-type]


def execute_view(
    runs_dir: str | Path,
    *,
    port: int = 8765,
    host: str = "127.0.0.1",
    annotations_out: str | Path | None = None,
    blind_queue: str | Path | None = None,
    blind_out: str | Path | None = None,
    registry: str | Path | None = None,
    no_browser: bool = False,
) -> int:
    """Validate loopback policy and launch the local FastAPI viewer."""

    from agent_eval_workbench.server.app import DEFAULT_HOST, create_app, validate_loopback_host

    is_blind = blind_queue is not None
    try:
        normalized_host = validate_loopback_host(host, strict_literal_ipv4=is_blind)
    except ValueError as exc:
        raise CLIConfigError(str(exc)) from exc
    if port < 1 or port > 65535:
        raise CLIConfigError(f"invalid port: {port}")
    directory = Path(runs_dir)
    if not is_blind and not directory.is_dir():
        raise CLIConfigError(f"runs directory not found: {directory}")
    annotation_path = Path(annotations_out) if annotations_out is not None else None
    try:
        app = create_app(
            directory,
            annotations_out=annotation_path,
            blind_queue=Path(blind_queue) if blind_queue is not None else None,
            blind_out=Path(blind_out) if blind_out is not None else None,
            registry=Path(registry) if registry is not None else None,
        )
    except ValueError as exc:
        raise CLIConfigError(str(exc)) from exc
    if not no_browser:
        try:
            webbrowser.open(f"http://{normalized_host or DEFAULT_HOST}:{port}/")
        except Exception:  # noqa: BLE001 - browser launch is best effort
            pass
    uvicorn.run(app, host=normalized_host, port=port, log_level="warning")
    return 0
