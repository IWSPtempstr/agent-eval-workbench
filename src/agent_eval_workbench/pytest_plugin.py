"""Native pytest plugin (`pytest --agent-eval`) for deterministic agent regression gates."""

from __future__ import annotations

from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --agent-eval CLI options with pytest."""
    group = parser.getgroup("agent-eval", "Agent Eval & Attribution Workbench gates")
    group.addoption(
        "--agent-eval",
        action="store_true",
        default=False,
        help="Enable @pytest.mark.agent_eval regression gate tests.",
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
        help="Enable @pytest.mark.agent_eval_live live integration tests.",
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


@pytest.fixture
def agent_eval_bundle_path(pytestconfig: pytest.Config) -> Path | None:
    """Expose the recorded bundle path passed via --agent-eval-bundle."""

    return resolve_agent_eval_bundle_path(pytestconfig)


@pytest.fixture
def agent_eval_live_enabled(pytestconfig: pytest.Config) -> bool:
    """Expose whether live agent eval tests are enabled."""

    return is_agent_eval_live_enabled(pytestconfig)
