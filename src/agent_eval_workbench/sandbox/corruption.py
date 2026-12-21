"""Deterministic payload corruption helper for processed sandbox results."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any


def _corrupt_value(value: Any, selector: int) -> Any:
    if isinstance(value, Mapping):
        corrupted = {key: copy.deepcopy(item) for key, item in value.items()}
        if corrupted:
            keys = sorted(corrupted, key=str)
            target = keys[selector % len(keys)]
            original = corrupted[target]
            if isinstance(original, str):
                corrupted[target] = original[: len(original) // 2] + "~corrupted"
            elif isinstance(original, Mapping):
                corrupted[target] = {"truncated": True, "keys": len(original)}
            elif isinstance(original, list):
                corrupted[target] = original[: max(len(original) // 2, 0)]
            else:
                corrupted[target] = "corrupted"
            return corrupted
        return {"__corrupted__": True, "selector": selector}
    if isinstance(value, list):
        if not value:
            return ["__corrupted__", selector]
        corrupted_list = copy.deepcopy(value)
        corrupted_list.pop(selector % len(corrupted_list))
        return corrupted_list
    if isinstance(value, str):
        if len(value) <= 1:
            return value + "~corrupted"
        return value[: len(value) // 2] + "~corrupted"
    if isinstance(value, tuple):
        return _corrupt_value(list(value), selector)
    if value is None:
        return "~corrupted"
    return None
