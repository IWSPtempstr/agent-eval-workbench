"""v2.0 T-047 tests: lazy CLI import, view cache, gate read counts, redactor equivalence."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_eval_workbench.analysis.gate import execute_gate
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

REPO_ROOT = Path(__file__).resolve().parents[1]


def _installed_entry_target() -> str:
    from importlib import metadata

    eps = metadata.entry_points(group="console_scripts")
    for entry in eps:
        if entry.name == "agenteval":
            return entry.value
    return "agent_eval_workbench.cli:main"


def test_cli_entry_import_median_under_300ms_and_no_heavy_modules() -> None:
    target = _installed_entry_target()
    assert target == "agent_eval_workbench.cli:main"
    script = (
        "import importlib, json, sys, time\n"
        f"target = {target!r}\n"
        "mod, _, attr = target.partition(':')\n"
        "t0 = time.perf_counter()\n"
        "obj = importlib.import_module(mod)\n"
        "getattr(obj, attr)\n"
        "ms = (time.perf_counter() - t0) * 1000.0\n"
        "bad = [name for name in ('fastapi', 'uvicorn', 'httpx', 'jsonschema') "
        "if name in sys.modules]\n"
        "print(json.dumps({'ms': ms, 'bad': bad}))\n"
    )
    samples: list[float] = []
    for _ in range(5):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        payload = json.loads(proc.stdout.strip())
        assert payload["bad"] == []
        samples.append(float(payload["ms"]))
    assert statistics.median(samples) < 300.0


def _sample_bundle(content: str = "alpha") -> dict[str, Any]:
    return {
        "trajectories": [
            {
                "schema_version": "1.2.0",
                "trace_id": "trace-view-000001",
                "task_id": "task-view",
                "benchmark": "custom",
                "domain": "retail",
                "trial_index": 0,
                "seed": 7,
                "status": "completed",
                "agent_meta": {"adapter_type": "reference", "agent_id": "a", "model_name": "m"},
                "steps": [
                    {
                        "step_index": 0,
                        "span_id": "span-view-000001",
                        "actor_type": "agent",
                        "actor_id": "a",
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [],
                        "tool_outputs": [],
                    }
                ],
            }
        ],
        "evaluations": [
            {
                "source_trace_id": "trace-view-000001",
                "evaluator_version": "eval-v1",
                "verdict": "pass",
                "benchmark_passed": True,
                "workbench_passed": True,
                "guardrail_violated": False,
            }
        ],
        "costs": [{"source_trace_id": "trace-view-000001", "execution_cost_usd": 0.01}],
    }


def _install_io_spies(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[str]]:
    opened: list[str] = []
    loaded: list[str] = []
    real_path_read = Path.read_text
    real_json_loads = json.loads

    def spy_read(self: Path, *args: Any, **kwargs: Any) -> str:
        opened.append(str(self))
        return real_path_read(self, *args, **kwargs)

    def spy_loads(text: str, *args: Any, **kwargs: Any) -> Any:
        if isinstance(text, str):
            loaded.append(text)
        return real_json_loads(text, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy_read)
    monkeypatch.setattr(json, "loads", spy_loads)
    return opened, loaded


def test_view_cache_hit_atomic_same_size_replacement_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    bundle = root / "one.eval.json"
    bundle.write_text(json.dumps(_sample_bundle("alpha")), encoding="utf-8")
    opened, loaded = _install_io_spies(monkeypatch)
    app_obj = TestClient(create_view_app(root))
    first = app_obj.get("/")
    assert first.status_code == 200 and "alpha" in first.text
    first_open = len(opened)
    first_load = len(loaded)
    assert first_open >= 1 and first_load >= 1
    second = app_obj.get("/")
    assert second.status_code == 200 and "alpha" in second.text
    assert len(opened) == first_open
    assert len(loaded) == first_load
    # Bundle endpoint also reuses the cached parsed document.
    doc1 = app_obj.get("/api/bundles/one.eval.json")
    assert doc1.status_code == 200
    doc2 = app_obj.get("/api/bundles/one.eval.json")
    assert doc2.status_code == 200
    assert len(opened) == first_open and len(loaded) == first_load

    # Same-size atomic replacement (primary path: write temp + os.replace).
    replacement = json.dumps(_sample_bundle("omega"))
    assert len(replacement) == len(json.dumps(_sample_bundle("alpha")))
    tmp_file = root / ".one.tmp"
    tmp_file.write_text(replacement, encoding="utf-8")
    os.replace(tmp_file, bundle)
    third = app_obj.get("/")
    assert third.status_code == 200 and "omega" in third.text and "alpha" not in third.text
    after_change_open = len(opened)
    after_change_load = len(loaded)
    fourth = app_obj.get("/")
    assert fourth.status_code == 200
    assert len(opened) == after_change_open
    assert len(loaded) == after_change_load

    # Distinct app instances/roots never share cache entries.
    root_b = tmp_path / "runs_b"
    root_b.mkdir()
    (root_b / "one.eval.json").write_text(json.dumps(_sample_bundle("bravo")), encoding="utf-8")
    client_b = TestClient(create_view_app(root_b))
    response_b = client_b.get("/")
    assert response_b.status_code == 200 and "bravo" in response_b.text
    assert "omega" not in response_b.text

    # Cache key includes redactor policy: literal redaction cannot be bypassed.
    literal = "VIEWLITERAL99"
    root_c = tmp_path / "runs_c"
    root_c.mkdir()
    (root_c / "one.eval.json").write_text(
        json.dumps(_sample_bundle(f"leak {literal}")), encoding="utf-8"
    )
    redacted_client = TestClient(
        create_view_app(
            root_c, redactor=SecretRedactor(include_env=False, extra_literals=[literal])
        )
    )
    plain_client = TestClient(create_view_app(root_c, redactor=SecretRedactor(include_env=False)))
    redacted_html = redacted_client.get("/").text
    plain_html = plain_client.get("/").text
    assert literal not in redacted_html and REDACTED_TOKEN in redacted_html
    assert literal in plain_html


def create_view_app(root: Path, *, redactor: SecretRedactor | None = None) -> Any:
    from agent_eval_workbench.server.app import create_app

    return create_app(root, redactor=redactor)


def test_blind_mode_never_uses_general_view_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agent_eval_workbench.server.app as app_mod

    queue = tmp_path / "blind.json"
    out = tmp_path / "filled.json"
    queue.write_text(
        json.dumps({"schema_version": "1.3.0", "commit_generation": "g1", "rows": []}),
        encoding="utf-8",
    )

    def fail_scan(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("general bundle scanner must not run in blind mode")

    monkeypatch.setattr(app_mod, "_discover_bundle_files", fail_scan)
    client = TestClient(app_mod.create_app(tmp_path, blind_queue=queue, blind_out=out))
    assert client.get("/").status_code == 200
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/blind/queue").json()["commit_generation"] == "g1"
    assert client.get("/api/bundles").status_code == 404


def test_gate_reads_and_parses_each_input_at_most_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = tmp_path / "cand.eval.json"
    baseline = tmp_path / "base.eval.json"
    candidate.write_text(json.dumps(_sample_bundle("alpha")), encoding="utf-8")
    baseline.write_text(json.dumps(_sample_bundle("bravo")), encoding="utf-8")
    opened, loaded = _install_io_spies(monkeypatch)
    buffer = StringIO()
    with redirect_stdout(buffer):
        code = execute_gate(
            candidate,
            baseline=baseline,
            k=1,
            min_pass_hat_k=0.60,
            max_cost_per_solved=0.05,
            markdown=True,
        )
    assert code == 0, buffer.getvalue()
    assert sum(1 for path in opened if path == str(candidate)) <= 1
    assert sum(1 for path in opened if path == str(baseline)) <= 1
    candidate_text = candidate.read_text(encoding="utf-8").strip()
    baseline_text = baseline.read_text(encoding="utf-8").strip()
    assert sum(1 for text in loaded if text == candidate_text) <= 1
    assert sum(1 for text in loaded if text == baseline_text) <= 1


def _reference_redact_text(redactor: SecretRedactor, text: str) -> str:
    from agent_eval_workbench.security import _SECRET_PATTERNS

    cleaned = text
    for literal in redactor._literals:
        if literal in cleaned:
            cleaned = cleaned.replace(literal, REDACTED_TOKEN)
    cleaned = _SECRET_PATTERNS[0].sub(REDACTED_TOKEN, cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(rf"\1{REDACTED_TOKEN}", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(rf"\1{REDACTED_TOKEN}\3", cleaned)
    return cleaned


def _reference_redact_obj(redactor: SecretRedactor, obj: Any) -> Any:
    from collections.abc import Mapping

    from agent_eval_workbench.security import _SENSITIVE_DICT_KEYS

    if isinstance(obj, str):
        return _reference_redact_text(redactor, obj)
    if isinstance(obj, Mapping):
        out: dict[Any, Any] = {}
        for key, value in obj.items():
            if isinstance(key, str) and key.lower() in _SENSITIVE_DICT_KEYS:
                out[key] = REDACTED_TOKEN if value else value
            else:
                out[key] = _reference_redact_obj(redactor, value)
        return out
    if isinstance(obj, list):
        return [_reference_redact_obj(redactor, item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_reference_redact_obj(redactor, item) for item in obj)
    return obj


def test_secret_redactor_env_literal_and_fast_slow_differential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_literal = "abcdefgh"
    redactor = SecretRedactor(include_env=True, env={"MY_UNIT_API_KEY": env_literal})
    assert env_literal in redactor._literals
    assert redactor.redact_text("prefix " + env_literal + " suffix") == (
        "prefix " + REDACTED_TOKEN + " suffix"
    )
    assert redactor.contains_secret("prefix " + env_literal) is True
    assert redactor._fast_no_match_possible("安全文本") is False

    empty_env = SecretRedactor(include_env=True, env={})
    assert empty_env._fast_no_match_possible("安全文本") is True
    assert empty_env.redact_text("安全文本") == "安全文本"
    assert empty_env.contains_secret("安全文本") is False

    secret_sk = "sk-" + "a1b2c3d4" * 3
    nested = json.dumps(
        {"api_key": secret_sk, "nested": json.dumps({"secret_key": "inner-secret-value"})}
    )
    payload = {
        "api_key": "nested-token-value",
        "messages": [
            {
                "content": "Bearer " + "t0k3nAbCdEfGhIjKlMn",
                "arguments": nested,
            }
        ],
        "plain": "hello world",
        "unicode": "安全文本\n\t()[]",
    }
    for red in (
        SecretRedactor(include_env=False),
        SecretRedactor(include_env=True, env={"SAMPLE_TOKEN": "envonlysecretvalue"}),
        EmptyRedactor(),
    ):
        assert red.redact_obj(payload) == _reference_redact_obj(red, payload)
        for text in (
            "hello world",
            "安全文本",
            "sk-" + "0123456789abcdef",
            "Authori" + "zation: Bear" + "er abcdefghijklmnop",
            "openai_" + "api_key=" + "abcdefghijklmnop",
            nested,
            "pure punctuation !!! [[]] ----",
        ):
            assert red.redact_text(text) == _reference_redact_text(red, text)
            assert red.contains_secret(text) == _reference_contains(red, text)


class EmptyRedactor(SecretRedactor):
    def __init__(self) -> None:
        super().__init__(include_env=False)


def _reference_contains(redactor: SecretRedactor, text: str) -> bool:
    from agent_eval_workbench.security import _SECRET_PATTERNS

    if not text:
        return False
    if any(literal in text for literal in redactor._literals):
        return True
    if _SECRET_PATTERNS[0].search(text):
        return True
    if REDACTED_TOKEN not in text and _SECRET_PATTERNS[1].search(text):
        return True
    match_kv = _SECRET_PATTERNS[2].search(text)
    return bool(match_kv and match_kv.group(2) != REDACTED_TOKEN)


def test_redactor_empty_no_trigger_fast_path_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redactor = SecretRedactor(include_env=False)
    assert redactor._fast_no_match_possible("安全文本 !!!") is True
    assert redactor.redact_text("安全文本 !!!") == "安全文本 !!!"
    # Once any trigger char appears the slow path still matches reference behavior.
    assert redactor._fast_no_match_possible("安全文本 abc") is False
    assert redactor.redact_text("安全文本 abc") == _reference_redact_text(redactor, "安全文本 abc")
