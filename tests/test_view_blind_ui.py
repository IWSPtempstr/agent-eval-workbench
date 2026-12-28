"""T-043 tests: blind-mode viewer isolation, literal 127.0.0.1, trend API, import round-trip."""

from __future__ import annotations

import builtins
import io
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_eval_workbench.cli import app
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.server.app import create_app, validate_loopback_host
from agent_eval_workbench.storage.blind_queue import (
    atomic_write_blind_pair,
    compute_manifest_sha256,
    compute_queue_sha256,
)

_runner = CliRunner()


def test_loopback_host_validation_and_blind_literal_ipv4(monkeypatch: pytest.MonkeyPatch) -> None:
    assert validate_loopback_host("127.0.0.1", strict_literal_ipv4=True) == "127.0.0.1"
    with pytest.raises(ValueError, match="literal host '127.0.0.1'"):
        validate_loopback_host("localhost", strict_literal_ipv4=True)
    with pytest.raises(ValueError, match="literal host '127.0.0.1'"):
        validate_loopback_host("::1", strict_literal_ipv4=True)

    # DNS resolution failure on localhost -> rejected
    def _bad_dns(*_args: Any, **_kwargs: Any) -> Any:
        raise socket.gaierror("resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", _bad_dns)
    with pytest.raises(ValueError, match="failed to resolve"):
        validate_loopback_host("localhost", strict_literal_ipv4=False)


def test_blind_viewer_physical_isolation_and_import_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue_path = tmp_path / "blind_queue.json"
    meta_path = tmp_path / "custom_secret_meta.json"
    filled_path = tmp_path / "filled.json"
    labels_out = tmp_path / "labels.json"

    rows = [
        {
            "blind_index": 0,
            "sample_id": "dp_aaa111",
            "behavior_name": "ignored_error_remediation",
            "confirmation_criterion": "check error",
            "context_tail": [{"step_index": 0, "role": "user", "content": "hi"}],
            "candidate_response": {"response_content": "ok", "response_tool_calls": []},
            "human_violation_present": None,
        }
    ]
    queue_doc = {
        "schema_version": "1.3.0",
        "commit_generation": "gen_001",
        "rows": rows,
    }
    meta_doc: dict[str, Any] = {
        "schema_version": "1.3.0",
        "commit_generation": "gen_001",
        "queue_sha256": compute_queue_sha256(rows),
        "entries": {
            "dp_aaa111": {
                "instance_id": "t1@step2",
                "source": "continuation",
                "evaluated_model": "model-a",
                "response_sha256": "a" * 64,
                "judge_models": ["j1"],
                "judge_verdict_status": "pass",
                "judge_violation_present": False,
            }
        },
    }
    meta_doc["manifest_sha256"] = compute_manifest_sha256(meta_doc)
    atomic_write_blind_pair(queue_path, meta_path, queue_doc, meta_doc, redactor=SecretRedactor())

    # Also place a decoy bundle JSON in the same directory
    (tmp_path / "decoy.eval.json").write_text('{"secret_decoy": true}', encoding="utf-8")

    # Reject same path for blind_out
    with pytest.raises(ValueError, match="distinct"):
        create_app(tmp_path, blind_queue=queue_path, blind_out=queue_path)

    # Monitor file opens across both builtins.open and io.open (Path.read_text)
    real_open = builtins.open
    real_io_open = io.open
    opened: list[str] = []

    def _spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    def _spy_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_io_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _spy_open)
    monkeypatch.setattr(io, "open", _spy_io_open)
    fastapi_app = create_app(tmp_path, blind_queue=queue_path, blind_out=filled_path)
    client = TestClient(fastapi_app)

    assert client.get("/healthz").status_code == 200
    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "d.innerHTML" not in index_resp.text
    assert "textContent" in index_resp.text
    # Generic scan/detail/annotation endpoints MUST be disabled (404)
    assert client.get("/api/bundles").status_code == 404
    assert client.get("/api/bundles/decoy.eval.json").status_code == 404
    assert client.get("/api/annotations").status_code == 404

    q_resp = client.get("/api/blind/queue")
    assert q_resp.status_code == 200
    assert q_resp.json()["commit_generation"] == "gen_001"

    # Missing Origin header rejected (403)
    r_no_origin = client.post(
        "/api/blind/labels",
        json={"commit_generation": "gen_001", "labels": {"dp_aaa111": False}},
    )
    assert r_no_origin.status_code == 403

    # Cross-origin write rejected (403)
    r_csrf = client.post(
        "/api/blind/labels",
        headers={"Origin": "https://evil.example"},
        json={"commit_generation": "gen_001", "labels": {"dp_aaa111": False}},
    )
    assert r_csrf.status_code == 403

    # Stale commit_generation rejected (409)
    r_stale = client.post(
        "/api/blind/labels",
        headers={"Origin": "http://testserver"},
        json={"commit_generation": "old_gen", "labels": {"dp_aaa111": False}},
    )
    assert r_stale.status_code == 409

    # Same-origin valid label save
    r_ok = client.post(
        "/api/blind/labels",
        headers={"Origin": "http://testserver"},
        json={"commit_generation": "gen_001", "labels": {"dp_aaa111": False}},
    )
    assert r_ok.status_code == 200
    monkeypatch.setattr(builtins, "open", real_open)
    monkeypatch.setattr(io, "open", real_io_open)

    assert not any("custom_secret_meta" in p or "decoy.eval.json" in p for p in opened)

    # Full real import round-trip using ORIGINAL private meta file
    imp_res = _runner.invoke(
        app,
        [
            "label-dp",
            "--import-blind",
            str(filled_path),
            "--blind-meta",
            str(meta_path),
            "--out",
            str(labels_out),
        ],
    )
    assert imp_res.exit_code == 0, imp_res.output
    records = json.loads(labels_out.read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["human_violation_present"] is False
