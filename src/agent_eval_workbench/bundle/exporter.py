"""Pure-Python interactive report exporter for Agent Eval Workbench.

The exporter never invokes Node.js: it injects a redacted canonical JSON payload
into the pre-built Vue single-file template shipped under ``_web_assets``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_eval_workbench.bundle.builder import ReportPayloadBuilder
from agent_eval_workbench.bundle.normalize import (
    DEFAULT_TITLE,
    SCHEMA_VERSION,
    _sanitize_function_arguments,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

PAYLOAD_PLACEHOLDER = "__AGENTEVAL_PAYLOAD__"


def load_report_template() -> str:
    """Load the bundled single-file HTML report template without Node.js."""

    try:
        from importlib.resources import files

        resource = files("agent_eval_workbench").joinpath("_web_assets/report_template.html")
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except (ImportError, ModuleNotFoundError, FileNotFoundError, OSError, TypeError):
        pass
    fallback = Path(__file__).resolve().parents[1] / "_web_assets" / "report_template.html"
    if not fallback.is_file():
        raise FileNotFoundError(
            "Bundled report template missing: "
            f"{fallback}. Build the UI with `pnpm --dir ui run build`."
        )
    return fallback.read_text(encoding="utf-8")


def _escape_json_for_html(payload_json: str) -> str:
    escaped = payload_json.replace("<", "\\u003c")
    escaped = escaped.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return escaped


def _render_html(
    runs: Any,
    *,
    calibration: Any,
    title: str,
    redactor: SecretRedactor,
) -> str:
    template = load_report_template()
    if PAYLOAD_PLACEHOLDER not in template:
        raise RuntimeError(f"Report template does not contain {PAYLOAD_PLACEHOLDER} placeholder")
    builder = ReportPayloadBuilder(title=title)
    builder.add_runs(runs)
    if calibration is not None:
        builder.add_calibration(calibration)
    payload = builder.build(redactor=redactor)
    payload = _sanitize_function_arguments(payload, redactor)
    payload_json = canonical_json(payload)
    redactor.assert_no_secrets(payload_json, context="report payload")
    escaped = _escape_json_for_html(payload_json)
    expected_count = escaped.count(PAYLOAD_PLACEHOLDER) * template.count(PAYLOAD_PLACEHOLDER)
    html = template.replace(PAYLOAD_PLACEHOLDER, escaped)
    if html.count(PAYLOAD_PLACEHOLDER) != expected_count:
        raise ValueError("Uninjected report payload placeholder remains after injection")
    return html


def export_report_html(
    runs: Any,
    output_path: str | Path,
    *,
    calibration: Any = None,
    title: str = DEFAULT_TITLE,
    redactor: SecretRedactor | None = None,
) -> Path:
    """Write a self-contained single-file HTML report and return its path."""

    active = redactor or SecretRedactor()
    html = _render_html(runs, calibration=calibration, title=title, redactor=active)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def export_report_dir(
    runs: Any,
    output_dir: str | Path,
    *,
    calibration: Any = None,
    title: str = DEFAULT_TITLE,
    redactor: SecretRedactor | None = None,
) -> Path:
    """Write ``index.html`` and ``payload.json`` into ``output_dir``."""

    active = redactor or SecretRedactor()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    builder = ReportPayloadBuilder(title=title)
    builder.add_runs(runs)
    if calibration is not None:
        builder.add_calibration(calibration)
    payload = builder.build(redactor=active)
    payload = _sanitize_function_arguments(payload, active)
    payload_json = canonical_json(payload)
    active.assert_no_secrets(payload_json, context="report payload")
    template = load_report_template()
    if PAYLOAD_PLACEHOLDER not in template:
        raise RuntimeError(f"Report template does not contain {PAYLOAD_PLACEHOLDER} placeholder")
    escaped = _escape_json_for_html(payload_json)
    expected_count = escaped.count(PAYLOAD_PLACEHOLDER) * template.count(PAYLOAD_PLACEHOLDER)
    html = template.replace(PAYLOAD_PLACEHOLDER, escaped)
    if html.count(PAYLOAD_PLACEHOLDER) != expected_count:
        raise ValueError("Uninjected report payload placeholder remains after injection")
    (directory / "payload.json").write_text(payload_json, encoding="utf-8")
    (directory / "index.html").write_text(html, encoding="utf-8")
    return directory


__all__ = [
    "DEFAULT_TITLE",
    "PAYLOAD_PLACEHOLDER",
    "ReportPayloadBuilder",
    "SCHEMA_VERSION",
    "export_report_dir",
    "export_report_html",
    "load_report_template",
]
