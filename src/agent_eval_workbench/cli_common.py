"""Shared helpers, error types, and exit-code mapping for the Rich CLI."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import typer

from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_ERROR = 2
EXIT_GATEWAY = 3


class CLIConfigError(RuntimeError):
    """Invalid CLI input, configuration, or schema error (exit code 2)."""


class CassetteMismatchCliError(RuntimeError):
    """Offline cassette request mismatch (exit code 1)."""


class GatewayUnavailableCliError(RuntimeError):
    """Online gateway is unreachable or credentials are absent (exit code 3)."""


def emit_error(message: str, *, code: int) -> None:
    """Print a redacted error message and terminate with the mapped exit code."""

    safe = SecretRedactor().redact_text(str(message))
    typer.echo(safe, err=True)
    raise typer.Exit(code=code)


def run_guarded(action: Callable[[], int]) -> None:
    """Execute a CLI action and map domain errors onto unified exit codes."""

    from pydantic import ValidationError

    try:
        code = action()
    except typer.Exit:
        raise
    except CassetteMismatchCliError as exc:
        emit_error(f"cassette_mismatch: {exc}", code=EXIT_FAIL)
        return
    except GatewayUnavailableCliError as exc:
        emit_error(f"gateway_unavailable: {exc}", code=EXIT_GATEWAY)
        return
    except CLIConfigError as exc:
        emit_error(f"error: {exc}", code=EXIT_ERROR)
        return
    except (ValidationError, ValueError, TypeError, KeyError) as exc:
        safe = SecretRedactor().redact_text(str(exc))
        emit_error(f"error: {safe}", code=EXIT_ERROR)
        return
    except (FileNotFoundError, PermissionError, IsADirectoryError, OSError) as exc:
        safe = SecretRedactor().redact_text(str(exc))
        emit_error(f"error: {safe}", code=EXIT_ERROR)
        return
    except json.JSONDecodeError as exc:
        emit_error(f"error: invalid JSON: {exc.msg}", code=EXIT_ERROR)
        return
    raise typer.Exit(code=code)


def parse_json_document(path: str | Path, *, jsonl_allowed: bool = True) -> Any:
    """Read a JSON document (or JSONL as a fallback) with clean config errors."""

    source = Path(path)
    if not source.is_file():
        raise CLIConfigError(f"file not found: {source}")
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CLIConfigError(f"unable to read {source}: {exc}") from exc
    stripped = text.strip()
    if not stripped:
        raise CLIConfigError(f"file is empty: {source}")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        if not jsonl_allowed:
            raise CLIConfigError(f"invalid JSON in {source}: {exc.msg}") from exc
        items: list[Any] = []
        for line_no, line in enumerate(stripped.splitlines(), start=1):
            token = line.strip()
            if not token:
                continue
            try:
                items.append(json.loads(token))
            except json.JSONDecodeError:
                raise CLIConfigError(
                    f"invalid JSON/JSONL in {source} at line {line_no}: {exc.msg}"
                ) from None
        if not items:
            raise CLIConfigError(f"file contains no JSON records: {source}") from None
        return items


def parse_json_stdin_style(text: str) -> Any:
    """Parse inline JSON text."""

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CLIConfigError(f"invalid JSON value: {exc.msg}") from exc


def resolve_output_file(path: str | Path) -> Path:
    """Resolve an output path, treating directories and extensionless paths as dirs."""

    candidate = Path(path)
    if candidate.exists() and candidate.is_dir():
        return candidate
    return candidate


def is_directory_output(path: str | Path) -> bool:
    """Return True when an output target should be treated as a directory."""

    candidate = Path(path)
    if candidate.exists() and candidate.is_dir():
        return True
    return candidate.suffix.lower() not in {".html", ".json"}


def redacted_bundle(bundle: EvalBundle, redactor: SecretRedactor | None = None) -> EvalBundle:
    """Return a redacted, re-addressed EvalBundle ready for persistence."""

    active = redactor or SecretRedactor()
    raw = bundle.model_dump(mode="json")
    raw.pop("bundle_id", None)
    cleaned = active.redact_obj(raw)
    text = canonical_json(cleaned)
    active.assert_no_secrets(text, context="eval bundle")
    return EvalBundle.model_validate(cleaned)


def redact_payload(payload: Any, redactor: SecretRedactor | None = None, *, context: str) -> Any:
    """Redact and verify an arbitrary JSON-like payload before writing."""

    active = redactor or SecretRedactor()
    cleaned = active.redact_obj(payload)
    active.assert_no_secrets(canonical_json(cleaned), context=context)
    return cleaned


def write_text_atomic(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically, creating parent directories as needed."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return path


def write_json_file(
    path: str | Path, payload: Any, *, redactor: SecretRedactor | None = None
) -> Path:
    """Write a redacted, canonical JSON payload."""

    cleaned = redact_payload(payload, redactor, context=f"json output {path}")
    return write_text_atomic(Path(path), canonical_json(cleaned) + "\n")


def write_eval_bundle(
    bundle: EvalBundle,
    out: str | Path,
    *,
    redactor: SecretRedactor | None = None,
) -> Path:
    """Persist a redacted EvalBundle to a file or immutable cassette directory."""

    active = redactor or SecretRedactor()
    clean = redacted_bundle(bundle, active)
    target = Path(out)
    if target.exists() and target.is_dir() or target.suffix == "":
        from agent_eval_workbench.sandbox.cassette import CassetteStore

        target.mkdir(parents=True, exist_ok=True)
        store = CassetteStore.json_store(target, redactor=active)
        key = store.put(clean)
        return target / f"{key}.eval.json"
    return write_json_file(target, clean.model_dump(mode="json"), redactor=active)


def load_json_or_jsonl(path: str | Path) -> Any:
    """Alias for parse_json_document used by command modules."""

    return parse_json_document(path)


def coerce_sequence(value: Any) -> list[Any]:
    """Return a list for either a scalar record or a sequence of records."""

    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    return [value]


def first_non_none(mapping: Mapping[str, Any] | None, *keys: str) -> Any:
    """Return the first present, non-None value among mapping keys."""

    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def safe_subset_mapping(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Extract the allowed keys that are present in a mapping."""

    return {key: mapping[key] for key in keys if key in mapping}
