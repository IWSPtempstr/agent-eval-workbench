"""Tests for packaged Skill discovery and race-safe installation (T-024)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent_eval_workbench.cli.common import CLIConfigError
from agent_eval_workbench.cli.skills_io import (
    ALLOWED_SKILLS,
    install_skills,
    read_skill_markdown,
    resolve_install_root,
    skills_resource_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_read_skill_markdown_matches_repo_root_source() -> None:
    root_path = skills_resource_path()
    assert root_path.is_dir()
    for name in ALLOWED_SKILLS:
        content = read_skill_markdown(name)
        expected = (REPO_ROOT / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
        assert content == expected


def test_resolve_install_root_auto_and_dir_rules(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()

    # Zero hosts detected.
    with pytest.raises(CLIConfigError, match="no supported host"):
        resolve_install_root("auto", None, home_dir=home)

    # Single host detected.
    (home / ".claude").mkdir()
    assert resolve_install_root("auto", None, home_dir=home) == home / ".claude" / "skills"

    # Multiple hosts detected -> ambiguous error.
    (home / ".codex").mkdir()
    with pytest.raises(CLIConfigError, match="multiple host"):
        resolve_install_root("auto", None, home_dir=home)

    # Explicit dir rules.
    with pytest.raises(CLIConfigError, match="requires --dest"):
        resolve_install_root("dir", None, home_dir=home)
    with pytest.raises(CLIConfigError, match="only be used with --target dir"):
        resolve_install_root("claude", tmp_path / "custom", home_dir=home)
    assert resolve_install_root("dir", tmp_path / "custom", home_dir=home) == tmp_path / "custom"


def test_install_skills_default_both_and_no_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "skills"
    results = install_skills(target="dir", dest=dest)
    assert [r.skill for r in results] == list(ALLOWED_SKILLS)
    assert all(r.status == "installed" for r in results)

    for name in ALLOWED_SKILLS:
        installed = dest / name / "SKILL.md"
        expected = (REPO_ROOT / "skills" / name / "SKILL.md").read_bytes()
        assert installed.read_bytes() == expected

    # Second default install refuses overwrite before writing anything.
    with pytest.raises(CLIConfigError, match="already exists"):
        install_skills(target="dir", dest=dest)

    # Modify file and verify force overwrites regular file cleanly.
    target_file = dest / "agenteval-run" / "SKILL.md"
    target_file.write_text("stale", encoding="utf-8")
    forced = install_skills(target="dir", dest=dest, skill="agenteval-run", force=True)
    assert len(forced) == 1 and forced[0].status == "overwritten"
    assert (
        target_file.read_bytes()
        == (REPO_ROOT / "skills" / "agenteval-run" / "SKILL.md").read_bytes()
    )


def test_install_skills_prechecks_all_targets_before_writing(tmp_path: Path) -> None:
    dest = tmp_path / "skills"
    second_dir = dest / "agenteval-analyst"
    second_dir.mkdir(parents=True)
    sentinel = second_dir / "SKILL.md"
    sentinel.write_text("preserve-me", encoding="utf-8")

    with pytest.raises(CLIConfigError, match="already exists"):
        install_skills(target="dir", dest=dest)

    # First skill must NOT have been partially installed!
    assert not (dest / "agenteval-run" / "SKILL.md").exists()
    assert sentinel.read_text(encoding="utf-8") == "preserve-me"


def test_install_skills_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    dest = tmp_path / "skills"
    outside = tmp_path / "outside.md"
    outside.write_text("outside-sentinel", encoding="utf-8")

    for bad_name in ("../escape", "agenteval-run/../evil", "a/b", "unknown-skill"):
        with pytest.raises(CLIConfigError):
            install_skills(target="dir", dest=dest, skill=bad_name)

    # Symlink target file refused even with --force.
    skill_dir = dest / "agenteval-run"
    skill_dir.mkdir(parents=True)
    link_file = skill_dir / "SKILL.md"
    os.symlink(outside, link_file)
    with pytest.raises(CLIConfigError, match="symlink"):
        install_skills(target="dir", dest=dest, skill="agenteval-run", force=True)
    assert outside.read_text(encoding="utf-8") == "outside-sentinel"
    link_file.unlink()
    skill_dir.rmdir()

    # Symlink target directory refused.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    os.symlink(outside_dir, skill_dir)
    with pytest.raises(CLIConfigError, match="symlink"):
        install_skills(target="dir", dest=dest, skill="agenteval-run", force=True)
    assert not list(outside_dir.iterdir())


def test_install_skills_concurrent_no_overwrite_race(tmp_path: Path) -> None:
    dest = tmp_path / "skills"
    barrier_results: list[str] = []

    def worker(_: int) -> str:
        try:
            res = install_skills(target="dir", dest=dest, skill="agenteval-run", force=False)
            return res[0].status
        except CLIConfigError:
            return "precheck_exists"

    with ThreadPoolExecutor(max_workers=6) as pool:
        barrier_results = list(pool.map(worker, range(6)))

    assert barrier_results.count("installed") == 1
    assert all(s in {"installed", "error", "precheck_exists"} for s in barrier_results)
    installed = dest / "agenteval-run" / "SKILL.md"
    assert (
        installed.read_bytes() == (REPO_ROOT / "skills" / "agenteval-run" / "SKILL.md").read_bytes()
    )
    # Ensure no leftover temporary sibling files remain.
    assert [p.name for p in installed.parent.iterdir()] == ["SKILL.md"]
