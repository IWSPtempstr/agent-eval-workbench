"""Skill resource loading and race-safe atomic installation (`agenteval skills`)."""

from __future__ import annotations

import os
import stat
import tempfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from agent_eval_workbench.cli_common import CLIConfigError

ALLOWED_SKILLS: tuple[str, ...] = ("agenteval-run", "agenteval-analyst")
HOST_SKILL_DIRS: dict[str, tuple[str, ...]] = {
    "claude": (".claude", "skills"),
    "codex": (".codex", "skills"),
    "cursor": (".cursor", "skills"),
}
HOST_CONFIG_MARKERS: dict[str, str] = {
    "claude": ".claude",
    "codex": ".codex",
    "cursor": ".cursor",
}


@dataclass(frozen=True)
class InstallItemResult:
    skill: str
    target_path: Path
    status: str  # "installed" | "overwritten" | "skipped_exists" | "error"
    message: str


def read_skill_markdown(skill_name: str) -> str:
    """Load the packaged SKILL.md verbatim via importlib.resources."""
    if skill_name not in ALLOWED_SKILLS:
        raise CLIConfigError(f"unknown skill {skill_name!r}; allowed: {', '.join(ALLOWED_SKILLS)}")
    resource = resources.files("agent_eval_workbench").joinpath("_skills", skill_name, "SKILL.md")
    try:
        return resource.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError) as exc:
        raise CLIConfigError(f"packaged skill resource missing for {skill_name!r}") from exc


def skills_resource_path() -> Path:
    """Return the filesystem directory path for packaged built-in skills."""
    root = resources.files("agent_eval_workbench").joinpath("_skills")
    return Path(str(root))


def _validate_skill_selection(skill: str | None) -> list[str]:
    if skill is None:
        return list(ALLOWED_SKILLS)
    cleaned = skill.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise CLIConfigError(f"invalid skill name: {skill!r}")
    if cleaned not in ALLOWED_SKILLS:
        raise CLIConfigError(f"unknown skill {cleaned!r}; allowed: {', '.join(ALLOWED_SKILLS)}")
    return [cleaned]


def resolve_install_root(
    target: str,
    dest: Path | None,
    *,
    home_dir: Path | None = None,
) -> Path:
    """Resolve destination skills root enforcing explicit auto/dir semantics."""
    home = Path.home() if home_dir is None else Path(home_dir)
    mode = target.strip().lower()
    if mode not in {"auto", "claude", "codex", "cursor", "dir"}:
        raise CLIConfigError(
            f"invalid --target {target!r}; choose auto, claude, codex, cursor, or dir"
        )
    if mode == "dir":
        if dest is None:
            raise CLIConfigError("--target dir requires --dest PATH")
        return Path(dest)
    if dest is not None:
        raise CLIConfigError("--dest may only be used with --target dir")
    if mode == "auto":
        detected = [
            name for name, marker in HOST_CONFIG_MARKERS.items() if (home / marker).is_dir()
        ]
        if len(detected) == 0:
            raise CLIConfigError(
                "no supported host directory detected; "
                "pass --target <host> or --target dir --dest PATH"
            )
        if len(detected) > 1:
            raise CLIConfigError(
                f"multiple host directories detected ({', '.join(detected)}); "
                "pass --target <host> or --target dir --dest PATH"
            )
        mode = detected[0]
    return home.joinpath(*HOST_SKILL_DIRS[mode])


def _ensure_safe_dir(path: Path, *, root_real: Path) -> None:
    """Ensure path is a real non-symlink directory within root_real."""
    if path.is_symlink():
        raise CLIConfigError(f"refusing symlink directory: {path}")
    if path.exists():
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise CLIConfigError(f"target path is not a directory: {path}")
        if not path.resolve(strict=True).is_relative_to(root_real):
            raise CLIConfigError(f"directory escapes target root: {path}")
        return
    # Walk up to verify no symlink parent inside root before creating.
    rel = path.relative_to(root_real) if path.is_relative_to(root_real) else None
    if rel is not None:
        cur = root_real
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise CLIConfigError(f"refusing symlink parent directory: {cur}")


def _precheck_targets(
    root: Path,
    selected: list[str],
    *,
    force: bool,
) -> tuple[Path, list[tuple[str, Path, bool]]]:
    if root.is_symlink():
        raise CLIConfigError(f"refusing symlink target root: {root}")
    if root.exists() and not root.is_dir():
        raise CLIConfigError(f"target root is not a directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    root_real = root.resolve(strict=True)

    plan: list[tuple[str, Path, bool]] = []
    for skill in selected:
        skill_dir = root_real / skill
        _ensure_safe_dir(skill_dir, root_real=root_real)
        dest_file = skill_dir / "SKILL.md"
        existed = False
        if dest_file.is_symlink():
            raise CLIConfigError(f"refusing symlink destination file: {dest_file}")
        if os.path.lexists(dest_file):
            st = os.lstat(dest_file)
            if not stat.S_ISREG(st.st_mode):
                raise CLIConfigError(f"destination is not a regular file: {dest_file}")
            if not force:
                raise CLIConfigError(
                    f"destination already exists: {dest_file} (pass --force to overwrite)"
                )
            existed = True
        plan.append((skill, dest_file, existed))
    return root_real, plan


def _write_temp_sibling(dest_file: Path, content: bytes) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=".skill.", dir=str(dest_file.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return Path(tmp_name)


def install_skills(
    *,
    target: str = "auto",
    dest: Path | None = None,
    skill: str | None = None,
    force: bool = False,
    home_dir: Path | None = None,
) -> list[InstallItemResult]:
    """Install packaged built-in skills atomically without accidental overwrites."""
    selected = _validate_skill_selection(skill)
    root = resolve_install_root(target, dest, home_dir=home_dir)
    root_real, plan = _precheck_targets(root, selected, force=force)
    payloads = {name: read_skill_markdown(name).encode("utf-8") for name in selected}

    results: list[InstallItemResult] = []
    for name, dest_file, existed in plan:
        try:
            _ensure_safe_dir(dest_file.parent, root_real=root_real)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            _ensure_safe_dir(dest_file.parent, root_real=root_real)
            tmp_path = _write_temp_sibling(dest_file, payloads[name])
            try:
                if force:
                    if dest_file.is_symlink():
                        raise CLIConfigError(f"refusing symlink destination file: {dest_file}")
                    if os.path.lexists(dest_file) and not stat.S_ISREG(os.lstat(dest_file).st_mode):
                        raise CLIConfigError(f"destination is not a regular file: {dest_file}")
                    os.replace(tmp_path, dest_file)
                    status = "overwritten" if existed else "installed"
                else:
                    # Kernel-level atomic no-overwrite publish (prevents TOCTOU races).
                    os.link(tmp_path, dest_file)
                    os.unlink(tmp_path)
                    status = "installed"
            except FileExistsError:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                results.append(
                    InstallItemResult(
                        skill=name,
                        target_path=dest_file,
                        status="error",
                        message=f"destination already exists (concurrent write): {dest_file}",
                    )
                )
                continue
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            results.append(
                InstallItemResult(
                    skill=name,
                    target_path=dest_file,
                    status=status,
                    message=str(dest_file),
                )
            )
        except (CLIConfigError, OSError) as exc:
            results.append(
                InstallItemResult(
                    skill=name,
                    target_path=dest_file,
                    status="error",
                    message=str(exc),
                )
            )
    return results
