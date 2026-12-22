"""Native pytest plugin (`pytest --agent-eval`) for deterministic agent regression gates."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1"})


class AgentEvalOfflineNetworkError(RuntimeError):
    """Raised when an offline `--agent-eval` test attempts non-loopback network access."""


def _is_loopback_host(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii")
        except UnicodeDecodeError:
            return False
    text = str(host).strip().strip("[]").lower()
    if text in _LOOPBACK_HOSTS:
        return True
    if text.startswith("127."):
        return True
    return False


def _blocked_address(address: Any) -> bool:
    if isinstance(address, (str, bytes)):
        return False
    if isinstance(address, tuple) and address:
        return not _is_loopback_host(address[0])
    return False


def _check_httpx_request(request: Any) -> None:
    try:
        host = request.url.host
    except Exception:  # noqa: BLE001 - malformed request URLs are handled by httpx
        return
    if not _is_loopback_host(host):
        raise AgentEvalOfflineNetworkError(
            f"offline agent_eval network guard blocked httpx request to {host!r}; "
            "pass --agent-eval-live for live network tests"
        )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --agent-eval CLI options with pytest."""
    group = parser.getgroup("agent-eval", "Agent Eval & Attribution Workbench gates")
    group.addoption(
        "--agent-eval",
        action="store_true",
        default=False,
        help="Enable @pytest.mark.agent_eval regression gate tests (offline network guard).",
    )
    group.addoption(
        "--agent-eval-bundle",
        action="store",
        default=None,
        help="Optional path to a recorded .eval.json cassette bundle for offline assertions.",
    )
    group.addoption(
        "--agent-eval-live",
        action="store_true",
        default=False,
        help="Enable @pytest.mark.agent_eval_live live integration tests and live network.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers and expose plugin settings on config."""
    config.addinivalue_line(
        "markers",
        "agent_eval: mark test as an agent evaluation regression gate (enabled via --agent-eval)",
    )
    config.addinivalue_line(
        "markers",
        "agent_eval_live: mark non-deterministic live agent evaluation test "
        "(enabled via --agent-eval-live)",
    )
    bundle_value = config.getoption("--agent-eval-bundle")
    config._agent_eval_bundle_path = Path(bundle_value) if bundle_value else None  # type: ignore[attr-defined]
    config._agent_eval_live_enabled = bool(config.getoption("--agent-eval-live"))  # type: ignore[attr-defined]


def resolve_agent_eval_bundle_path(config: pytest.Config) -> Path | None:
    """Return the configured --agent-eval-bundle path, if any."""

    value = config.getoption("--agent-eval-bundle")
    if not value:
        return None
    return Path(value)


def agent_eval_bundle_exists(config: pytest.Config) -> bool:
    """Return True when --agent-eval-bundle is configured and the file exists."""

    path = resolve_agent_eval_bundle_path(config)
    return bool(path is not None and path.exists())


def is_agent_eval_live_enabled(config: pytest.Config) -> bool:
    """Return whether --agent-eval-live was explicitly passed."""

    return bool(config.getoption("--agent-eval-live"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip offline and live marker tests unless their explicit flags are passed."""
    offline_enabled = bool(config.getoption("--agent-eval"))
    live_enabled = bool(config.getoption("--agent-eval-live"))
    offline_skip = pytest.mark.skip(reason="need --agent-eval option to run agent_eval gate tests")
    live_skip = pytest.mark.skip(
        reason="need --agent-eval-live option to run live agent_eval tests"
    )
    for item in items:
        if "agent_eval" in item.keywords and not offline_enabled:
            item.add_marker(offline_skip)
        if "agent_eval_live" in item.keywords and not live_enabled:
            item.add_marker(live_skip)


@pytest.fixture(autouse=True)
def _agent_eval_offline_network_guard(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Block non-loopback socket/httpx access in offline @pytest.mark.agent_eval tests."""

    config = request.config
    offline_enabled = bool(config.getoption("--agent-eval"))
    live_enabled = bool(config.getoption("--agent-eval-live"))
    if not offline_enabled or live_enabled or request.node.get_closest_marker("agent_eval") is None:
        yield
        return
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    original_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        if _blocked_address(address):
            host = address[0] if isinstance(address, tuple) and address else address
            raise AgentEvalOfflineNetworkError(
                f"offline agent_eval network guard blocked socket connect to {host!r}; "
                "pass --agent-eval-live for live network tests"
            )
        return original_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        if _blocked_address(address):
            host = address[0] if isinstance(address, tuple) and address else address
            raise AgentEvalOfflineNetworkError(
                f"offline agent_eval network guard blocked socket connect to {host!r}"
            )
        return original_connect_ex(self, address)

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        if _blocked_address(address):
            host = address[0] if isinstance(address, tuple) and address else address
            raise AgentEvalOfflineNetworkError(
                f"offline agent_eval network guard blocked socket connection to {host!r}"
            )
        return original_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_loopback_host(host):
            raise AgentEvalOfflineNetworkError(
                f"offline agent_eval network guard blocked DNS lookup for {host!r}"
            )
        return original_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    try:
        import httpx
    except Exception:  # noqa: BLE001 - httpx is an optional dependency at runtime
        httpx = None  # type: ignore[assignment]
    if httpx is not None:
        original_sync_send = httpx.Client.send
        original_async_send = httpx.AsyncClient.send

        def guarded_sync_send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            _check_httpx_request(request)
            return original_sync_send(self, request, *args, **kwargs)

        async def guarded_async_send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            _check_httpx_request(request)
            return await original_async_send(self, request, *args, **kwargs)

        monkeypatch.setattr(httpx.Client, "send", guarded_sync_send)
        monkeypatch.setattr(httpx.AsyncClient, "send", guarded_async_send)
    yield


@pytest.fixture
def agent_eval_bundle_path(pytestconfig: pytest.Config) -> Path | None:
    """Expose the recorded bundle path passed via --agent-eval-bundle."""

    return resolve_agent_eval_bundle_path(pytestconfig)


@pytest.fixture
def agent_eval_bundle_present(pytestconfig: pytest.Config) -> bool:
    """Expose whether --agent-eval-bundle points at an existing file."""

    return agent_eval_bundle_exists(pytestconfig)


@pytest.fixture
def agent_eval_live_enabled(pytestconfig: pytest.Config) -> bool:
    """Expose whether live agent eval tests are enabled."""

    return is_agent_eval_live_enabled(pytestconfig)


__all__ = [
    "AgentEvalOfflineNetworkError",
    "agent_eval_bundle_exists",
    "is_agent_eval_live_enabled",
    "resolve_agent_eval_bundle_path",
]
