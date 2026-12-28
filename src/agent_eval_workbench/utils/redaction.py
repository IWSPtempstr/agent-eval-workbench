"""Deep JSON-aware secret redaction shared by analysis and storage layers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from agent_eval_workbench.security import (
    _SENSITIVE_DICT_KEYS,
    REDACTED_TOKEN,
    SecretRedactor,
)

_SENSITIVE_KEY_ALTERNATION = "|".join(re.escape(key) for key in sorted(_SENSITIVE_DICT_KEYS))
_INLINE_SECRET_RE = re.compile(
    rf"(?i)([\"']?(?:{_SENSITIVE_KEY_ALTERNATION})[\"']?\s*[:=]\s*)"
    r"(?:\"([^\"]*)\"|'([^']*)'|([^\s,}\]]+))"
)


def _mask_inline_secrets(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        prefix = match.group(1)
        value = match.group(2) or match.group(3) or match.group(4) or ""
        if match.group(2) is not None:
            masked = f'"{REDACTED_TOKEN if value else value}"'
        elif match.group(3) is not None:
            masked = f"'{REDACTED_TOKEN if value else value}'"
        else:
            masked = REDACTED_TOKEN if value else value
        return prefix + masked

    return _INLINE_SECRET_RE.sub(_replace, text)


def _redact_string(
    value: str,
    active: SecretRedactor,
    *,
    json_depth: int,
    max_depth: int,
) -> str:
    stripped = value.strip()
    looks_encoded = stripped[:1] in ("{", "[", '"')
    if looks_encoded:
        if json_depth >= max_depth:
            return REDACTED_TOKEN
        try:
            decoded = json.loads(stripped)
        except (json.JSONDecodeError, ValueError, TypeError):
            decoded = None
        if isinstance(decoded, (dict, list)):
            redacted = _redact_value(
                decoded, active, json_depth=json_depth + 1, max_depth=max_depth
            )
            return json.dumps(redacted, ensure_ascii=False, separators=(",", ":"))
        if isinstance(decoded, str) and decoded != value:
            inner = _redact_string(decoded, active, json_depth=json_depth + 1, max_depth=max_depth)
            return json.dumps(inner, ensure_ascii=False)
    return _mask_inline_secrets(active.redact_text(value))


def _redact_value(
    value: Any,
    active: SecretRedactor,
    *,
    json_depth: int,
    max_depth: int,
) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, str):
        return _redact_string(value, active, json_depth=json_depth, max_depth=max_depth)
    if isinstance(value, Mapping):
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            clean_key = active.redact_text(key) if isinstance(key, str) else key
            if isinstance(key, str) and key.casefold() in _SENSITIVE_DICT_KEYS:
                sanitized[clean_key] = REDACTED_TOKEN if item else item
            else:
                sanitized[clean_key] = _redact_value(
                    item, active, json_depth=json_depth, max_depth=max_depth
                )
        return sanitized
    if isinstance(value, list):
        return [
            _redact_value(item, active, json_depth=json_depth, max_depth=max_depth)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _redact_value(item, active, json_depth=json_depth, max_depth=max_depth)
            for item in value
        )
    return value


def redact_deep(
    value: Any,
    redactor: SecretRedactor | None = None,
    *,
    max_depth: int = 6,
) -> Any:
    """Redact nested containers, sensitive keys, and JSON-encoded string fields."""

    active = redactor or SecretRedactor()
    return _redact_value(value, active, json_depth=0, max_depth=max_depth)


__all__ = ["redact_deep"]
