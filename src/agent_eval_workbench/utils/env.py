"""Environment sanitization primitives for isolated child processes."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

from agent_eval_workbench.security import SecretRedactor

DEFAULT_SUBPROCESS_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "TMPDIR",
    "SYSTEMROOT",
)
_SENSITIVE_ENV_MARKERS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
)
_SENSITIVE_ENV_SUFFIXES = (
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
)
_SENSITIVE_ENV_EXACT = frozenset(
    {
        "AUTHORIZATION",
        "KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "COHERE_API_KEY",
    }
)


def is_sensitive_env_var(name: str) -> bool:
    """Return True for environment variable names that could carry secrets."""
    upper = str(name).strip().upper()
    if not upper:
        return False
    if upper.startswith("AWS_"):
        return True
    if upper in _SENSITIVE_ENV_EXACT:
        return True
    if upper.endswith(_SENSITIVE_ENV_SUFFIXES):
        return True
    return any(marker in upper for marker in _SENSITIVE_ENV_MARKERS)


def scrub_subprocess_env(
    env: Mapping[str, str] | None = None,
    *,
    allowlist: Iterable[str] | None = None,
    extra: Mapping[str, str] | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, str]:
    """Build a child-process env from an explicit safe allowlist plus non-sensitive extras."""
    source = os.environ if env is None else env
    allowed = {
        str(name).upper()
        for name in (DEFAULT_SUBPROCESS_ENV_ALLOWLIST if allowlist is None else allowlist)
    }
    active_redactor = redactor or SecretRedactor()
    scrubbed: dict[str, str] = {}
    for key, value in source.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key.upper() not in allowed or is_sensitive_env_var(key):
            continue
        if active_redactor.contains_secret(value):
            continue
        scrubbed[key] = value
    if extra is not None:
        for key, value in extra.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            if is_sensitive_env_var(key):
                continue
            if active_redactor.contains_secret(value):
                continue
            scrubbed[key] = value
    return scrubbed


__all__ = [
    "DEFAULT_SUBPROCESS_ENV_ALLOWLIST",
    "is_sensitive_env_var",
    "scrub_subprocess_env",
]
