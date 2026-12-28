"""Cassette CLI metadata comparison shared by gate and ingestion commands."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Historical benchmark aliases preserved for backward-compatible cassette metadata.
_BENCHMARK_MAP = {
    "tau2": "tau2-bench",
    "tau2-bench": "tau2-bench",
    "who_and_when": "who-and-when",
    "who-and-when": "who-and-when",
    "custom": "custom",
}


def parse_domains(value: str | None) -> list[str]:
    """Parse a comma-separated domain option into a trimmed token list."""

    if not value:
        return []
    return [token.strip() for token in value.split(",") if token.strip()]


def metadata_mismatch(stored: Mapping[str, Any], current: Mapping[str, Any]) -> str | None:
    """Return a human-readable mismatch reason, or None when recorded metadata matches."""

    if not stored:
        return None
    for key in ("benchmark", "adapter", "model", "seed", "trials", "max_steps"):
        if key not in stored:
            continue
        expected, actual = stored.get(key), current.get(key)
        if key == "benchmark":
            expected = _BENCHMARK_MAP.get(str(expected), str(expected))
            actual = _BENCHMARK_MAP.get(str(actual), str(actual))
        if expected != actual:
            return f"metadata mismatch on {key}: recorded={expected!r}, requested={actual!r}"
    for key in ("input_sha256", "harness_spec_sha256"):
        if key not in stored:
            continue
        recorded, requested = stored.get(key), current.get(key)
        if key == "input_sha256" and (recorded is None or requested is None):
            continue
        if recorded != requested:
            return f"metadata mismatch on {key}"
    if "domains" in stored or "domain" in stored:
        expected_domains = stored.get("domains")
        if expected_domains is None and stored.get("domain") is not None:
            expected_domains = stored.get("domain")
        if isinstance(expected_domains, str):
            expected_domains = parse_domains(expected_domains)
        if expected_domains is None:
            expected_domains = []
        actual_domains = current.get("domains") or []
        if actual_domains and sorted(str(item) for item in expected_domains) != sorted(
            str(item) for item in actual_domains
        ):
            return "metadata mismatch on domain"
    return None


_metadata_mismatch = metadata_mismatch

__all__ = ["metadata_mismatch", "parse_domains"]
