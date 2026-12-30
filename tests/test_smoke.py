"""Phase 0 smoke, CLI skeleton, and security guardrail tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

import agent_eval_workbench
from agent_eval_workbench.cli import app
from agent_eval_workbench.security import (
    REDACTED_TOKEN,
    SecretLeakError,
    SecretRedactor,
    scan_paths_for_secrets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_package_version_and_cli_version() -> None:
    assert agent_eval_workbench.__version__ == "2.2.0"
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "agenteval 2.2.0" in result.stdout


def test_cli_exposes_b_track_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    expected_subcommands = (
        "ingest",
        "diff",
        "bundle",
        "view",
        "gate",
        "mine",
        "eval-dp",
        "label-dp",
        "proxy",
        "baseline",
        "mcp",
        "skills",
    )
    for subcmd in expected_subcommands:
        assert subcmd in result.stdout, f"Missing subcommand {subcmd!r} in CLI help"
    removed = runner.invoke(app, ["run"])
    assert removed.exit_code != 0
    assert "no such command" in removed.output.lower()


def test_secret_redactor_scrubs_patterns_and_env_literals() -> None:
    # Build synthetic test tokens dynamically so literal scanners never flag test source.
    fake_sk = "sk-" + ("A1b2C3d4" * 3)
    fake_bearer = "eyJhbGciOiJIUzI1NiJ9.syntheticPayloadToken987654"
    fake_env_secret = "custom-gateway-secret-value-998877"

    redactor = SecretRedactor(env={"CUSTOM_GATEWAY_API_KEY": fake_env_secret})

    raw_payload = {
        "headers": {
            "Authorization": f"Bearer {fake_bearer}",
            "X-Trace": "trace-001",
        },
        "message": f"Failed connecting with key {fake_sk} and {fake_env_secret}",
        "openai_api_key": fake_env_secret,
    }
    scrubbed = redactor.redact_obj(raw_payload)

    assert scrubbed["headers"]["Authorization"] == REDACTED_TOKEN
    assert scrubbed["openai_api_key"] == REDACTED_TOKEN
    assert fake_sk not in scrubbed["message"]
    assert fake_env_secret not in scrubbed["message"]
    assert REDACTED_TOKEN in scrubbed["message"]

    with pytest.raises(SecretLeakError):
        redactor.assert_no_secrets(f"leaked {fake_sk}", context="unit-test")


def test_gitignore_blocks_sensitive_and_cache_paths() -> None:
    must_ignore = [
        ".env",
        ".env.local",
        "private.key",
        "runs/trial_01.eval.json",
        "data/cache/tau2/db.json",
        "ui/node_modules/vue/index.js",
    ]
    for rel_path in must_ignore:
        proc = subprocess.run(
            ["git", "check-ignore", "-q", rel_path],
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 0, f"Expected {rel_path!r} to be gitignored!"


def test_sdd_four_spec_documents_exist_and_repo_has_zero_secrets() -> None:
    spec_dir = REPO_ROOT / "docs" / "specs" / "agent-eval-workbench"
    for name in ("proposal.md", "design.md", "tasks.md", "acceptance.md"):
        doc_path = spec_dir / name
        assert doc_path.is_file(), f"Missing SDD spec document: {doc_path}"
        assert doc_path.stat().st_size > 500

    ignored = {
        ".git",
        "__pycache__",
        "node_modules",
        "data",
        "build",
        ".pytest_cache",
        ".ruff_cache",
        ".code-review-graph",
    }
    tracked_candidates = [
        p for p in REPO_ROOT.rglob("*") if p.is_file() and not (ignored & set(p.parts))
    ]
    leaks = scan_paths_for_secrets(tracked_candidates)
    assert leaks == [], f"Detected potential secrets in workspace files: {leaks}"
