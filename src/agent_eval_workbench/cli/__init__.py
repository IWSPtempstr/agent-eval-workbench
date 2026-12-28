"""Thin `agenteval` CLI/command subpackage with lazy attribute loading."""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS = {
    "app": "agent_eval_workbench.cli.app",
    "main": "agent_eval_workbench.cli.app",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = ["app", "main"]
