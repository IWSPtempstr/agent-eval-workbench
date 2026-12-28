"""Security guardrails and secret redaction invariants.

Enforces the strict zero-key-leakage redline across logs, cassette bundles,
exception traces, and exported HTML reports.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REDACTED_TOKEN = "[REDACTED_SECRET]"

# Characters that can participate in any registered literal or secret regex match.
# Only non-empty strings without these characters may take the fast no-match path,
# and only when the complete effective literal set (including env-derived literals)
# is empty.
_SECRET_TRIGGER_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=_.-:\\'\""
)

_SENSITIVE_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY",
    "_SECRET",
    "_SECRET_KEY",
    "_ACCESS_TOKEN",
    "_AUTH_TOKEN",
    "_TOKEN",
    "_PASSWORD",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / OpenRouter / Anthropic / aggregator sk-* style keys
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    # Authorization: Bearer <token>
    re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._\-+/=]{12,}"),
    # Key-value inline assignments such as api_key="...", OPENAI_API_KEY=...
    re.compile(
        r"(?i)(\b(?:openai_api_key|api_key|access_token|secret_key)\s*[:=]\s*['\"]?)"
        r"([A-Za-z0-9._\-]{12,})(['\"]?)"
    ),
)

_SENSITIVE_DICT_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "openai_api_key",
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "access_token",
        "secret_key",
    }
)


class SecretLeakError(RuntimeError):
    """Raised when an unredacted secret is detected prior to persistence."""


class SecretRedactor:
    """Deterministic multi-layer redactor for strings and nested JSON-like structures."""

    def __init__(
        self,
        extra_literals: Iterable[str] = (),
        *,
        include_env: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        literals: set[str] = {s for s in extra_literals if len(s) >= 8}
        if include_env:
            source_env = os.environ if env is None else env
            for key, value in source_env.items():
                upper_key = key.upper()
                if upper_key.endswith(_SENSITIVE_ENV_SUFFIXES) and len(value.strip()) >= 8:
                    literals.add(value.strip())
        # Replace longer literals first to prevent partial prefix leaks.
        self._literals: tuple[str, ...] = tuple(sorted(literals, key=len, reverse=True))

    def _fast_no_match_possible(self, text: str) -> bool:
        """Return True only when no literal or regex trigger can match this text."""

        if self._literals:
            return False
        return not any(ch in _SECRET_TRIGGER_CHARS for ch in text)

    def redact_text(self, text: str) -> str:
        """Scrub registered secret literals and common token patterns from text."""
        if not text:
            return text
        if self._fast_no_match_possible(text):
            return text
        cleaned = text
        for literal in self._literals:
            if literal in cleaned:
                cleaned = cleaned.replace(literal, REDACTED_TOKEN)

        cleaned = _SECRET_PATTERNS[0].sub(REDACTED_TOKEN, cleaned)
        cleaned = _SECRET_PATTERNS[1].sub(rf"\1{REDACTED_TOKEN}", cleaned)
        cleaned = _SECRET_PATTERNS[2].sub(rf"\1{REDACTED_TOKEN}\3", cleaned)
        return cleaned

    def redact_obj(self, obj: Any) -> Any:
        """Recursively scrub secrets from nested mappings, sequences, and primitives."""
        if isinstance(obj, str):
            return self.redact_text(obj)
        if isinstance(obj, Mapping):
            sanitized: dict[Any, Any] = {}
            for key, value in obj.items():
                if isinstance(key, str) and key.lower() in _SENSITIVE_DICT_KEYS:
                    sanitized[key] = REDACTED_TOKEN if value else value
                else:
                    sanitized[key] = self.redact_obj(value)
            return sanitized
        if isinstance(obj, list):
            return [self.redact_obj(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(self.redact_obj(item) for item in obj)
        return obj

    def contains_secret(self, text: str) -> bool:
        """Return True if raw text triggers any literal or regex secret detector."""
        if not text:
            return False
        if self._fast_no_match_possible(text):
            return False
        if any(literal in text for literal in self._literals):
            return True
        if _SECRET_PATTERNS[0].search(text):
            return True
        if REDACTED_TOKEN not in text and _SECRET_PATTERNS[1].search(text):
            return True
        match_kv = _SECRET_PATTERNS[2].search(text)
        return bool(match_kv and match_kv.group(2) != REDACTED_TOKEN)

    def assert_no_secrets(self, text: str, *, context: str = "payload") -> None:
        """Raise SecretLeakError if unredacted credentials appear in text."""
        if self.contains_secret(text):
            raise SecretLeakError(f"Potential secret detected in {context}; persistence aborted.")


def _redact_arguments_string(value: str, redactor: SecretRedactor) -> str:
    stripped = value.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
        except (TypeError, ValueError):
            return redactor.redact_text(value)
        redacted = redactor.redact_obj(parsed)
        try:
            return json.dumps(redacted, ensure_ascii=False)
        except (TypeError, ValueError):
            return redactor.redact_text(value)
    return redactor.redact_text(value)


def sanitize_embedded_json_fields(obj: Any, redactor: SecretRedactor | None = None) -> Any:
    """Recursively redact JSON-encoded argument strings nested inside tool calls."""

    active_redactor = redactor or SecretRedactor()
    if isinstance(obj, Mapping):
        return {
            key: (
                _redact_arguments_string(value, active_redactor)
                if str(key) == "arguments" and isinstance(value, str)
                else sanitize_embedded_json_fields(value, active_redactor)
            )
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [sanitize_embedded_json_fields(item, active_redactor) for item in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_embedded_json_fields(item, active_redactor) for item in obj)
    return obj


def scan_paths_for_secrets(
    paths: Iterable[Path],
    *,
    redactor: SecretRedactor | None = None,
) -> list[str]:
    """Scan text files for accidental secret leakage, returning relative violation strings."""
    active_redactor = redactor or SecretRedactor()
    findings: list[str] = []
    literals = active_redactor._literals
    for path in paths:
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        needs_line_scan = bool(literals) and any(literal in content for literal in literals)
        if not needs_line_scan:
            needs_line_scan = any(pattern.search(content) for pattern in _SECRET_PATTERNS)
        if not needs_line_scan:
            continue
        for line_no, line in enumerate(content.splitlines(), start=1):
            if active_redactor.contains_secret(line):
                findings.append(f"{path}:{line_no}")
    return findings
