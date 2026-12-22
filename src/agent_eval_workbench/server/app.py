"""Local-only FastAPI viewer server for evaluation bundles and annotations."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from agent_eval_workbench.bundle import ReportPayloadBuilder, export_report_html
from agent_eval_workbench.cli_bundles import expand_document_for_report
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

DEFAULT_HOST = "127.0.0.1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_loopback_host(host: str) -> str:
    """Reject any bind host outside the explicit loopback allowlist."""

    if not isinstance(host, str) or host.strip().lower() not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing non-loopback host {host!r}; allowed hosts are 127.0.0.1, localhost, ::1"
        )
    return host.strip().lower()


class AnnotationPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trace_id: str = Field(min_length=1)
    label: Literal["pass", "fail", "ungradable"]
    note: str | None = None
    reviewer: str | None = None
    step_index: int | None = Field(default=None, ge=0)
    raw_judge_label: str | None = None
    hybrid_judge_label: str | None = None
    judge_version: str | None = None


def _discover_bundle_files(runs_dir: Path) -> list[Path]:
    root = runs_dir.resolve()
    if not root.exists() or not root.is_dir():
        return []
    discovered: list[tuple[str, Path]] = []
    for candidate in root.rglob("*"):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() != ".json":
            continue
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            continue
        discovered.append((resolved.relative_to(root).as_posix(), resolved))
    discovered.sort(key=lambda item: item[0])
    seen: set[Path] = set()
    ordered: list[Path] = []
    for _, path in discovered:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered


def _bundle_names(runs_dir: Path) -> list[str]:
    root = runs_dir.resolve()
    return [path.relative_to(root).as_posix() for path in _discover_bundle_files(runs_dir)]


def _report_payloads(runs_dir: Path) -> list[Any]:
    payloads: list[Any] = []
    for path in _discover_bundle_files(runs_dir):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        for part in expand_document_for_report(document):
            try:
                ReportPayloadBuilder().add_runs(part)
            except Exception:  # noqa: BLE001 - non-report JSON files are ignored
                continue
            payloads.append(part)
    return payloads


def _load_annotations(path: Path, redactor: SecretRedactor) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    for line in lines:
        token = line.strip()
        if not token:
            continue
        try:
            parsed = json.loads(token)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(redactor.redact_obj(parsed))
    return records


def _append_annotation(path: Path, record: dict[str, Any], redactor: SecretRedactor) -> None:
    cleaned = redactor.redact_obj(record)
    line = canonical_json(cleaned)
    redactor.assert_no_secrets(line, context="annotation record")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _render_report_html(runs_dir: Path, redactor: SecretRedactor) -> str:
    payloads = _report_payloads(runs_dir)
    with tempfile.TemporaryDirectory(prefix="agenteval-view-") as tmp:
        output = export_report_html(payloads, Path(tmp) / "report.html", redactor=redactor)
        return output.read_text(encoding="utf-8")


def create_app(
    runs_dir: Path,
    *,
    annotations_out: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> FastAPI:
    """Create the loopback-only local viewer FastAPI application."""

    root = Path(runs_dir).resolve()
    active_redactor = redactor or SecretRedactor()
    annotation_path = (
        Path(annotations_out) if annotations_out is not None else root / "annotations.jsonl"
    )
    app = FastAPI(title="Agent Eval Workbench Local Viewer", docs_url=None, redoc_url=None)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        safe_errors: list[dict[str, Any]] = []
        for error in exc.errors():
            location = [str(part) for part in error.get("loc", ())]
            message = active_redactor.redact_text(str(error.get("msg", "invalid request")))
            safe_errors.append(
                {
                    "loc": location,
                    "type": str(error.get("type", "validation_error")),
                    "msg": message,
                }
            )
        payload = active_redactor.redact_obj({"detail": safe_errors})
        active_redactor.assert_no_secrets(canonical_json(payload), context="validation error")
        return JSONResponse(status_code=422, content=payload)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "host_policy": "loopback_only"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_render_report_html(root, active_redactor))

    @app.get("/api/bundles")
    def list_bundles() -> dict[str, Any]:
        names = _bundle_names(root)
        return {"bundles": names, "count": len(names)}

    @app.get("/api/bundles/{name:path}")
    def get_bundle(name: str, request: Request) -> JSONResponse:
        del request
        if not name or "\\" in name or "\x00" in name:
            return JSONResponse(status_code=400, content={"detail": "invalid bundle path"})
        candidate = Path(name)
        if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
            return JSONResponse(status_code=400, content={"detail": "path traversal blocked"})
        try:
            target = (root / candidate).resolve()
        except (OSError, ValueError):
            return JSONResponse(status_code=400, content={"detail": "invalid bundle path"})
        try:
            target.relative_to(root)
        except ValueError:
            return JSONResponse(status_code=403, content={"detail": "path traversal blocked"})
        if not target.is_file():
            return JSONResponse(status_code=404, content={"detail": "bundle not found"})
        if target.suffix.lower() != ".json":
            return JSONResponse(status_code=400, content={"detail": "only JSON bundles are served"})
        try:
            document = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse(status_code=400, content={"detail": "invalid JSON bundle"})
        return JSONResponse(content=active_redactor.redact_obj(document))

    @app.post("/api/annotations")
    def create_annotation(payload: AnnotationPayload) -> JSONResponse:
        record = payload.model_dump(mode="json")
        cleaned = active_redactor.redact_obj(record)
        _append_annotation(annotation_path, cleaned, active_redactor)
        return JSONResponse(status_code=200, content=cleaned)

    @app.get("/api/annotations")
    def list_annotations() -> dict[str, Any]:
        records = _load_annotations(annotation_path, active_redactor)
        return {"annotations": records, "count": len(records), "items": records}

    return app


__all__ = ["DEFAULT_HOST", "AnnotationPayload", "create_app", "validate_loopback_host"]
