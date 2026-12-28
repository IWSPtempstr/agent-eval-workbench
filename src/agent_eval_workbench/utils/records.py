"""Record-field access helpers shared across evaluation and attribution modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def field_of(obj: Any, *names: str, default: Any = None) -> Any:
    """Return the first non-None field from a mapping or attribute-bearing object."""

    if isinstance(obj, Mapping):
        return next((obj[name] for name in names if obj.get(name) is not None), default)
    return next((v for n in names if (v := getattr(obj, n, None)) is not None), default)


__all__ = ["field_of"]
