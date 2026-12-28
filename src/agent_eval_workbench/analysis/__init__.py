"""Deterministic read-only analysis tools (lazy exports)."""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS: dict[str, str] = {
    **{
        name: "agent_eval_workbench.analysis.io_safety"
        for name in (
            "AnalysisError",
            "is_sensitive_filename",
            "is_sensitive_path",
            "redact_deep",
            "resolve_and_read_json",
            "validate_root_dir",
        )
    },
    **{
        name: "agent_eval_workbench.analysis.retro_patch"
        for name in (
            "validate_retro_patch",
            "validate_retro_patch_tool",
        )
    },
    **{
        name: "agent_eval_workbench.analysis.tools"
        for name in (
            "get_calibration",
            "get_decision_point_report",
            "get_metrics",
            "get_state_diff",
            "get_trace_slice",
            "get_violations",
            "list_failures",
            "verify_citations",
        )
    },
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = sorted(_LAZY_EXPORTS)
