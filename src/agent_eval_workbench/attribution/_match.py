"""Argument-matching primitives shared by attribution and trajectory tooling."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel

from agent_eval_workbench.schemas.primitives import canonical_json

ArgMatchMode = Literal["exact", "ignore", "subset", "superset"]
_ARG_MODES = frozenset({"exact", "ignore", "subset", "superset"})


def _normalize_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _normalize_json(value.model_dump())
    if isinstance(value, Mapping):
        return {str(key): _normalize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def normalize_arguments(value: Any) -> Any:
    """Normalize arguments, decoding JSON strings when possible."""

    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return value
    return _normalize_json(value)


def _json_subset(actual: Any, reference: Any) -> bool:
    if isinstance(actual, Mapping) and isinstance(reference, Mapping):
        return all(
            key in reference and _json_subset(item, reference[key]) for key, item in actual.items()
        )
    return canonical_json(actual) == canonical_json(reference)


def arguments_match(actual: Any, reference: Any, mode: ArgMatchMode = "exact") -> bool:
    """Match actual tool arguments against reference arguments."""

    if mode not in _ARG_MODES:
        raise ValueError(f"unsupported arg match mode: {mode!r}")
    if mode == "ignore":
        return True
    normalized_actual = normalize_arguments(actual)
    normalized_reference = normalize_arguments(reference)
    if mode == "exact":
        return canonical_json(normalized_actual) == canonical_json(normalized_reference)
    if mode == "subset":
        return _json_subset(normalized_actual, normalized_reference)
    return _json_subset(normalized_reference, normalized_actual)


__all__ = ["ArgMatchMode", "arguments_match", "normalize_arguments"]
