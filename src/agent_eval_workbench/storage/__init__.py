"""Storage helpers for cassette storage and isolated anchor execution artifacts."""

from __future__ import annotations

from agent_eval_workbench.storage.cassette_gate import metadata_mismatch

_LAZY_EXPORTS: dict[str, str] = {
    **{
        name: "agent_eval_workbench.storage.anchor_sandbox"
        for name in (
            "AnchorAstValidator",
            "AnchorCandidate",
            "AnchorSandboxError",
            "AnchorSubprocessRunner",
        )
    },
    **{
        name: "agent_eval_workbench.storage.cassette"
        for name in (
            "CassetteError",
            "CassetteImmutableError",
            "CassetteIntegrityError",
            "CassetteNotFoundError",
            "CassetteReadOnlyError",
            "CassetteStore",
            "compute_cassette_id",
        )
    },
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = ["metadata_mismatch", *_LAZY_EXPORTS]
