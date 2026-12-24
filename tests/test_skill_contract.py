"""Contract tests for the dual built-in Skills and package-data mirrors (T-023)."""

from __future__ import annotations

import re
from pathlib import Path

import typer.main
import yaml

from agent_eval_workbench.cli import app
from agent_eval_workbench.security import SecretRedactor

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_SKILLS_DIR = REPO_ROOT / "skills"
PKG_SKILLS_DIR = REPO_ROOT / "src" / "agent_eval_workbench" / "_skills"
EXPECTED_RELPATHS = (
    "agenteval-analyst/SKILL.md",
    "agenteval-run/SKILL.md",
)
EXISTING_CLI_SUBCOMMANDS = (
    "run",
    "diff",
    "replay",
    "calibrate",
    "bundle",
    "view",
    "gate",
    "proxy",
    "mine",
    "eval-dp",
)


def _collect_skill_files(base: Path) -> list[str]:
    return sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob("*")
        if p.is_file() and not p.is_symlink()
    )


def _parse_frontmatter(text: str) -> dict[str, object]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter delimiter"
    parts = text.split("---\n", 2)
    assert len(parts) == 3, "SKILL.md must have opening and closing YAML frontmatter delimiters"
    data = yaml.safe_load(parts[1])
    assert isinstance(data, dict), "YAML frontmatter must decode to a mapping"
    return data


def test_skill_directories_exact_set_and_byte_parity() -> None:
    root_files = _collect_skill_files(ROOT_SKILLS_DIR)
    pkg_files = _collect_skill_files(PKG_SKILLS_DIR)
    assert root_files == list(EXPECTED_RELPATHS)
    assert pkg_files == list(EXPECTED_RELPATHS)
    for rel in EXPECTED_RELPATHS:
        assert (ROOT_SKILLS_DIR / rel).read_bytes() == (PKG_SKILLS_DIR / rel).read_bytes()


def test_skills_line_budget_frontmatter_and_zero_secrets() -> None:
    redactor = SecretRedactor(include_env=False)
    for rel in EXPECTED_RELPATHS:
        expected_name = rel.split("/", 1)[0]
        text = (ROOT_SKILLS_DIR / rel).read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 200, f"{rel} exceeds 200 lines ({len(lines)})"
        meta = _parse_frontmatter(text)
        assert meta.get("name") == expected_name
        desc = meta.get("description")
        assert isinstance(desc, str) and len(desc.strip()) >= 20
        assert not redactor.contains_secret(text), f"Potential secret found in {rel}"


def test_pyproject_declares_skill_package_data() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"_skills/*/SKILL.md"' in text
    assert '"py.typed"' in text
    assert '"_web_assets/*.html"' in text


def test_agenteval_run_cli_flags_exist_in_real_cli() -> None:
    text = (ROOT_SKILLS_DIR / "agenteval-run" / "SKILL.md").read_text(encoding="utf-8")
    click_app = typer.main.get_command(app)
    flags_by_sub: dict[str, set[str]] = {}
    for sub in EXISTING_CLI_SUBCOMMANDS:
        cmd = click_app.commands[sub]
        opts: set[str] = set()
        for param in cmd.params:
            opts.update(getattr(param, "opts", ()))
            opts.update(getattr(param, "secondary_opts", ()))
        flags_by_sub[sub] = opts

    # Verify every concrete `agenteval <sub> ... --flag` example uses real flags.
    joined = re.sub(r"\\\n\s*", " ", text)
    checked = 0
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped.startswith("agenteval "):
            continue
        tokens = stripped.split()
        if len(tokens) < 2 or tokens[1] not in flags_by_sub:
            continue
        sub = tokens[1]
        for tok in tokens[2:]:
            if tok.startswith("--"):
                flag = tok.split("=", 1)[0]
                assert flag in flags_by_sub[sub], (
                    f"Flag {flag} in agenteval-run/SKILL.md missing from `agenteval {sub}`"
                )
                checked += 1
    assert checked >= 20, f"Expected >=20 verified CLI flags, got {checked}"


def test_agenteval_analyst_lists_all_nine_tools_and_dual_axis_discipline() -> None:
    text = (ROOT_SKILLS_DIR / "agenteval-analyst" / "SKILL.md").read_text(encoding="utf-8")
    for tool in (
        "get_metrics",
        "get_calibration",
        "list_failures",
        "get_trace_slice",
        "get_violations",
        "get_state_diff",
        "verify_citations",
        "run_counterfactual_replay",
        "get_decision_point_report",
    ):
        assert f"`{tool}`" in text
    assert "replay_supported" in text
    assert "unverified_hypothesis" in text
    assert "not_applicable" in text
    assert "live_disabled" in text
    for phrase in (
        "violation_present",
        "remediation_quality",
        "inconclusive_single_turn",
        "avoided_violation_but_low_quality_count",
        "uncalibrated",
    ):
        assert phrase in text
    run_text = (ROOT_SKILLS_DIR / "agenteval-run" / "SKILL.md").read_text(encoding="utf-8")
    for phrase in (
        "agenteval mine",
        "agenteval eval-dp",
        "--max-violation-rate",
        "--min-pass-rate",
        "--max-inconclusive-rate",
        "--max-ungradable-rate",
    ):
        assert phrase in run_text
