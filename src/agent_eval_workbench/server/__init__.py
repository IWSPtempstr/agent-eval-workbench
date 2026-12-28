"""Local-only FastAPI viewer/proxy server package (lazy exports)."""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS: dict[str, str] = {
    **{
        name: "agent_eval_workbench.server.app"
        for name in ("DEFAULT_HOST", "create_app", "validate_loopback_host")
    },
    **{
        name: "agent_eval_workbench.server.proxy"
        for name in ("ProxyConfig", "RecordingProxyState", "create_proxy_app")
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
