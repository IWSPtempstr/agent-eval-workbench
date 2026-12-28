"""Local-only FastAPI viewer server for evaluation bundles, trends, and blind labeling."""

from __future__ import annotations

import ipaddress
import json
import socket
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from agent_eval_workbench.analysis.bundles import expand_document_for_report
from agent_eval_workbench.bundle import ReportPayloadBuilder, export_report_html
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

DEFAULT_HOST = "127.0.0.1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_loopback_host(host: str, *, strict_literal_ipv4: bool = False) -> str:
    """Reject any bind host outside loopback; blind mode requires literal 127.0.0.1."""
    if not isinstance(host, str):
        raise ValueError("host must be a string")
    normalized = host.strip().lower()
    if strict_literal_ipv4:
        if normalized != "127.0.0.1":
            raise ValueError(f"blind labeling mode requires literal host '127.0.0.1', got {host!r}")
        return normalized
    if normalized not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing non-loopback host {host!r}; allowed hosts are 127.0.0.1, localhost, ::1"
        )
    try:
        infos = socket.getaddrinfo(normalized, None)
    except OSError as exc:
        raise ValueError(f"failed to resolve loopback host {normalized!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"loopback host {normalized!r} resolved to no addresses")
    for info in infos:
        addr = str(info[4][0]).split("%", 1)[0]
        try:
            if not ipaddress.ip_address(addr).is_loopback:
                raise ValueError(f"host {normalized!r} resolved to non-loopback address {addr!r}")
        except ValueError as exc:
            raise ValueError(f"invalid resolved address {addr!r} for {normalized!r}") from exc
    return normalized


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


class BlindLabelsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    commit_generation: str = Field(min_length=1)
    labels: dict[str, bool | None]


def _discover_bundle_files(runs_dir: Path) -> list[Path]:
    root = runs_dir.resolve()
    if not root.exists() or not root.is_dir():
        return []
    discovered: list[tuple[str, Path]] = []
    for candidate in root.rglob("*"):
        if not candidate.is_file() or candidate.suffix.lower() != ".json":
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


class _ViewCache:
    """Per-instance view cache keyed by root, redactor policy, and file identity tuple."""

    def __init__(self, root: Path, redactor: SecretRedactor) -> None:
        self.root = root
        self.redactor = redactor
        self._identity_key: tuple[Any, ...] | None = None
        self._files: list[tuple[str, Path, tuple[int, int, int, int, int]]] = []
        self._documents: dict[str, Any] = {}
        self._parse_errors: set[str] = set()
        self._report_html_value: str | None = None

    def _snapshot(
        self,
    ) -> tuple[tuple[Any, ...], list[tuple[str, Path, tuple[int, int, int, int, int]]]]:
        files: list[tuple[str, Path, tuple[int, int, int, int, int]]] = []
        for path in _discover_bundle_files(self.root):
            try:
                st = path.stat()
            except OSError:
                continue
            rel = path.relative_to(self.root).as_posix()
            files.append(
                (
                    rel,
                    path,
                    (
                        st.st_dev,
                        st.st_ino,
                        st.st_mtime_ns,
                        st.st_ctime_ns,
                        st.st_size,
                    ),
                )
            )
        files.sort(key=lambda item: item[0])
        identity = tuple((rel, *info) for rel, _path, info in files)
        policy_key = (tuple(self.redactor._literals),)
        return (str(self.root), policy_key, identity), files

    def refresh(self) -> None:
        key, files = self._snapshot()
        if key == self._identity_key:
            return
        old_infos = {rel: info for rel, _path, info in self._files}
        old_docs = self._documents
        documents: dict[str, Any] = {}
        parse_errors: set[str] = set()
        for rel, path, info in files:
            if old_infos.get(rel) == info and rel in old_docs:
                documents[rel] = old_docs[rel]
                continue
            try:
                documents[rel] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                parse_errors.add(rel)
        self._identity_key = key
        self._files = files
        self._documents = documents
        self._parse_errors = parse_errors
        self._report_html_value = None

    def bundle_names(self) -> list[str]:
        self.refresh()
        return [rel for rel, _path, _info in self._files]

    def get_document(self, rel: str) -> tuple[str, Any]:
        self.refresh()
        if rel in self._documents:
            return "ok", self._documents[rel]
        if rel in self._parse_errors:
            return "invalid", None
        if any(candidate == rel for candidate, _p, _i in self._files):
            return "invalid", None
        return "missing", None

    def report_html(self) -> str:
        self.refresh()
        if self._report_html_value is not None:
            return self._report_html_value
        payloads: list[Any] = []
        for rel, _path, _info in self._files:
            if rel in self._parse_errors:
                continue
            for part in expand_document_for_report(self._documents[rel]):
                try:
                    ReportPayloadBuilder().add_runs(part)
                except Exception:  # noqa: BLE001 - non-report JSON files are ignored
                    continue
                payloads.append(part)
        with tempfile.TemporaryDirectory(prefix="agenteval-view-") as tmp:
            output = export_report_html(payloads, Path(tmp) / "report.html", redactor=self.redactor)
            html = output.read_text(encoding="utf-8")
        self._report_html_value = html
        return html


def _blind_ui_html() -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>agenteval — Double-Blind Labeling (127.0.0.1)</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;"
        "padding:0 1rem}pre{background:#f5f5f5;padding:.75rem;overflow:auto}"
        "button{margin-right:.5rem;padding:.4rem .9rem}</style></head><body>"
        "<h1>Double-Blind Decision-Point Labeling</h1>"
        "<p>Keys: <b>y</b>=violation, <b>n</b>=clean, <b>s</b>=skip</p>"
        "<div id='app'>Loading queue...</div>"
        "<script>"
        "let Q=null,labels={};"
        "async function load(){const r=await fetch('/api/blind/queue');Q=await r.json();"
        "for(const row of Q.rows){labels[row.sample_id]=row.human_violation_present??null;}"
        "render();}"
        "function render(){const el=document.getElementById('app');el.textContent='';"
        "for(const row of Q.rows){const d=document.createElement('div');"
        "d.style.border='1px solid #ddd';d.style.margin='1rem 0';d.style.padding='1rem';"
        "const h=document.createElement('h3');"
        "h.textContent=`#${row.blind_index} ${row.sample_id} (${row.behavior_name})`;"
        "d.appendChild(h);"
        "const p=document.createElement('p');"
        "p.textContent=row.confirmation_criterion||'';d.appendChild(p);"
        "const pre1=document.createElement('pre');"
        "pre1.textContent=JSON.stringify(row.context_tail,null,2);d.appendChild(pre1);"
        "const pre2=document.createElement('pre');"
        "pre2.textContent=JSON.stringify(row.candidate_response,null,2);d.appendChild(pre2);"
        "for(const [lbl,val] of [['y: Violation',true],['n: Clean',false],['s: Skip',null]]){"
        "const b=document.createElement('button');b.textContent=lbl;"
        "b.onclick=()=>{labels[row.sample_id]=val;render();};"
        "if(labels[row.sample_id]===val)b.style.fontWeight='bold';d.appendChild(b);}"
        "el.appendChild(d);}"
        "const save=document.createElement('button');save.textContent='Save filled JSON';"
        "save.onclick=async()=>{const r=await fetch('/api/blind/labels',{method:'POST',"
        "headers:{'Content-Type':'application/json'},"
        "body:JSON.stringify({commit_generation:Q.commit_generation,labels})});"
        "alert(r.ok?'Saved':'Save failed: '+await r.text());};el.appendChild(save);}"
        "load();"
        "</script></body></html>"
    )


def _atomic_write_0600(path: Path, doc: dict[str, Any], redactor: SecretRedactor) -> None:
    from agent_eval_workbench.utils.atomic import atomic_write_json_0600

    atomic_write_json_0600(path, redactor.redact_obj(doc), redactor=redactor)


def _create_blind_app(
    blind_queue: Path,
    blind_out: Path,
    redactor: SecretRedactor,
) -> FastAPI:
    """Physically isolated blind-labeling app: zero dir scans, zero .meta.json access."""
    if blind_queue.is_symlink() or not blind_queue.is_file():
        raise ValueError(f"blind queue must be a regular non-symlink file: {blind_queue}")
    if blind_out.is_symlink() or blind_out.is_dir():
        raise ValueError(f"blind output must not be a symlink or directory: {blind_out}")
    q_resolved = blind_queue.resolve()
    o_resolved = blind_out.resolve(strict=False)
    if q_resolved == o_resolved:
        raise ValueError("blind output path must be distinct from blind queue input path")
    if blind_out.exists():
        qs, os_st = blind_queue.stat(), blind_out.stat()
        if qs.st_dev == os_st.st_dev and qs.st_ino == os_st.st_ino:
            raise ValueError("blind output inode must differ from blind queue input inode")

    queue_doc = json.loads(blind_queue.read_text(encoding="utf-8"))
    if not isinstance(queue_doc, dict) or queue_doc.get("schema_version") != "1.3.0":
        raise ValueError("blind queue must be a schema_version 1.3.0 JSON object")
    rows = queue_doc.get("rows")
    commit_gen = queue_doc.get("commit_generation")
    if not isinstance(rows, list) or not isinstance(commit_gen, str) or not commit_gen:
        raise ValueError("blind queue requires rows list and non-empty commit_generation")
    expected_ids = {str(r["sample_id"]) for r in rows if isinstance(r, dict) and "sample_id" in r}
    safe_queue = redactor.redact_obj(queue_doc)

    app = FastAPI(title="Agent Eval Workbench Blind Labeling", docs_url=None, redoc_url=None)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "mode": "blind_labeling", "host_policy": "literal_127_0_0_1"}

    @app.get("/", response_class=HTMLResponse)
    def blind_index() -> HTMLResponse:
        return HTMLResponse(_blind_ui_html())

    @app.get("/api/blind/queue")
    def get_blind_queue() -> JSONResponse:
        return JSONResponse(content=safe_queue)

    @app.post("/api/blind/labels")
    def save_blind_labels(payload: BlindLabelsPayload, request: Request) -> JSONResponse:
        origin = request.headers.get("origin")
        if not origin:
            return JSONResponse(
                status_code=403,
                content={"detail": "missing Origin header on blind write"},
            )
        parsed = urlsplit(origin)
        req_host = request.headers.get("host") or request.url.netloc
        if parsed.scheme != request.url.scheme or parsed.netloc != req_host:
            return JSONResponse(
                status_code=403,
                content={"detail": "cross-origin blind write rejected"},
            )
        if payload.commit_generation != commit_gen:
            return JSONResponse(
                status_code=409,
                content={"detail": "commit_generation mismatch (stale blind queue)"},
            )
        if set(payload.labels.keys()) != expected_ids:
            return JSONResponse(
                status_code=400,
                content={"detail": "sample_id set does not match blind queue"},
            )
        updated_rows = []
        for row in rows:
            copied = dict(row)
            sid = str(copied["sample_id"])
            copied["human_violation_present"] = payload.labels[sid]
            updated_rows.append(copied)
        filled_doc = {
            **queue_doc,
            "rows": updated_rows,
        }
        _atomic_write_0600(blind_out, filled_doc, redactor)
        return JSONResponse(
            status_code=200,
            content={"status": "saved", "out": str(blind_out), "count": len(updated_rows)},
        )

    return app


def create_app(
    runs_dir: Path,
    *,
    annotations_out: Path | None = None,
    blind_queue: Path | None = None,
    blind_out: Path | None = None,
    registry: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> FastAPI:
    """Create loopback-only local viewer (or isolated blind-labeling) FastAPI app."""
    active_redactor = redactor or SecretRedactor()
    if blind_queue is not None:
        if blind_out is None:
            raise ValueError("blind mode (--blind-queue) requires independent --blind-out")
        return _create_blind_app(Path(blind_queue), Path(blind_out), active_redactor)

    root = Path(runs_dir).resolve()
    annotation_path = (
        Path(annotations_out) if annotations_out is not None else root / "annotations.jsonl"
    )
    reg_path = Path(registry) if registry is not None else None
    cache = _ViewCache(root, active_redactor)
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
        return HTMLResponse(cache.report_html())

    @app.get("/api/bundles")
    def list_bundles() -> dict[str, Any]:
        names = cache.bundle_names()
        return {"bundles": names, "count": len(names)}

    @app.get("/api/trend")
    def get_trend(
        artifact_type: str | None = None,
        branch: str | None = None,
        model: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        if reg_path is None:
            return {"rows": [], "count": 0}
        from agent_eval_workbench.analysis.baseline_registry import query_baseline_trend

        rows = query_baseline_trend(
            reg_path, artifact_type=artifact_type, git_branch=branch, model=model, limit=limit
        )
        return {"rows": rows, "count": len(rows)}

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
        rel = target.relative_to(root).as_posix()
        status, document = cache.get_document(rel)
        if status == "missing":
            return JSONResponse(status_code=404, content={"detail": "bundle not found"})
        if status == "invalid":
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


__all__ = [
    "DEFAULT_HOST",
    "AnnotationPayload",
    "BlindLabelsPayload",
    "create_app",
    "validate_loopback_host",
]
