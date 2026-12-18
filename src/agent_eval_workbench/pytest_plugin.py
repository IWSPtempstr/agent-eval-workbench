"""Native pytest plugin (`pytest --agent-eval`) for deterministic agent regression gates."""

from __future__ import annotations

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


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "agent_eval: mark test as an agent evaluation regression gate (enabled via --agent-eval)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.agent_eval tests unless --agent-eval is explicitly passed."""
    if config.getoption("--agent-eval"):
        return
    skip_marker = pytest.mark.skip(reason="need --agent-eval option to run agent_eval gate tests")
    for item in items:
        if "agent_eval" in item.keywords:
            item.add_marker(skip_marker)
