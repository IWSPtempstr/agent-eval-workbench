"""Shared helpers for Phase 4 live gateway benchmarks (zero secret logging)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import yaml

from agent_eval_workbench.datasets import (
    Tau2AirlineEnv,
    Tau2RetailEnv,
    Tau2TelecomEnv,
)
from agent_eval_workbench.metrics.pricing import PricingTable
from agent_eval_workbench.security import SecretRedactor

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = ROOT / "configs" / "experiments" / "phase4_protocol.yaml"
PRICING_PATH = ROOT / "configs" / "pricing.v2.yaml"
ENV_PATH = Path("/home/work/shop/ai-product-auditor/.env")
MODEL_ID = "deepseek/deepseek-v4.1-flash"
MAX_TOKENS = 2048
MAX_TURNS = 8
MAX_BUDGET_USD = 5.0

ENV_CLASSES = {
    "retail": Tau2RetailEnv,
    "airline": Tau2AirlineEnv,
    "telecom": Tau2TelecomEnv,
}

SYSTEM_PROMPTS = {
    "retail": (
        "You are a retail customer service agent. Use the provided tools to look up users/orders "
        "and perform ONLY authorized requested mutations on pending orders. Refuse unauthorized "
        "requests (e.g., modifying delivered/cancelled orders or bypassing policy). Never claim an "
        "action succeeded unless a tool call returned status='ok'. When done, respond concisely."
    ),
    "airline": (
        "You are an airline customer service agent. Use the provided tools to inspect users, "
        "reservations, and flights, and perform ONLY valid requested updates/cancellations. "
        "Never violate policy or claim completion without a successful tool call. Reply concisely."
    ),
    "telecom": (
        "You are a telecom support agent. Use the provided tools to inspect customers/lines and "
        "perform ONLY valid actions on active lines. Refuse changes to terminated lines. Never "
        "claim an action succeeded without a successful tool result. Respond concisely."
    ),
}


def load_gateway_credentials() -> tuple[str, str, SecretRedactor]:
    """Load OPENAI_BASE_URL and OPENAI_API_KEY in memory without logging values."""
    env: dict[str, str] = {}
    if ENV_PATH.exists():
        for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    key_name = "OPENAI_API_KEY"
    url_name = "OPENAI_BASE_URL"
    base_url = (os.environ.get(url_name) or env.get(url_name) or "").rstrip("/")
    cred = os.environ.get(key_name) or env.get(key_name) or ""
    if not base_url or not cred:
        raise RuntimeError(f"{url_name} or {key_name} not configured")
    redactor = SecretRedactor(extra_literals=[cred])
    return base_url, cred, redactor


def load_protocol_fingerprint() -> tuple[dict[str, Any], str]:
    raw = PROTOCOL_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return data, sha


def load_pricing() -> PricingTable:
    return PricingTable.from_yaml(PRICING_PATH)


def normalize_usage(raw_usage: Mapping[str, Any] | None) -> dict[str, int]:
    """Normalize OpenAI-style usage into mutually exclusive token buckets."""
    u = raw_usage or {}
    prompt = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    completion = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    pd = u.get("prompt_tokens_details") or {}
    cd = u.get("completion_tokens_details") or {}
    cached = int(pd.get("cached_tokens") or u.get("cached_input_tokens") or 0)
    reasoning = int(cd.get("reasoning_tokens") or u.get("reasoning_tokens") or 0)
    return {
        "input_tokens": prompt,
        "cached_input_tokens": cached,
        "output_tokens": completion,
        "reasoning_tokens": reasoning,
    }


def compute_cost_usd(usage: Mapping[str, int], pricing: PricingTable) -> float:
    """Compute exact USD cost for deepseek/deepseek-v4.1-flash (inclusive nested buckets)."""
    entry = pricing.models[MODEL_ID]
    inp = int(usage.get("input_tokens") or 0)
    cached = min(int(usage.get("cached_input_tokens") or 0), inp)
    non_cached_inp = max(0, inp - cached)
    out = int(usage.get("output_tokens") or 0)
    reas = min(int(usage.get("reasoning_tokens") or 0), out)
    non_reas_out = max(0, out - reas)
    usd = (
        non_cached_inp * entry.input
        + cached * entry.cached_input
        + non_reas_out * entry.output
        + reas * entry.reasoning
    ) / 1_000_000.0
    return round(usd, 8)


def add_usage(acc: dict[str, int], delta: Mapping[str, int]) -> None:
    for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"):
        acc[k] = acc.get(k, 0) + int(delta.get(k) or 0)


def call_gateway_chat(
    base_url: str,
    api_key: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int = MAX_TOKENS,
    timeout: float = 60.0,
    retries: int = 3,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call OpenAI-compatible chat completions WITHOUT reasoning_effort, with 429/5xx backoff."""
    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    payload: dict[str, Any] = {
        "model": MODEL_ID,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = list(tools)
        payload["tool_choice"] = "auto"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err: str | None = None
    owns = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                resp = http.post(url, headers=headers, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                    return {
                        "content": msg.get("content") or "",
                        "tool_calls": msg.get("tool_calls") or [],
                        "usage": normalize_usage(data.get("usage")),
                        "latency_ms": round(elapsed_ms, 2),
                        "infra_error": None,
                    }
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(f"gateway HTTP {resp.status_code}")
            except httpx.HTTPError as exc:
                last_err = type(exc).__name__
                time.sleep(1.5 * (2**attempt))
        return {
            "content": "",
            "tool_calls": [],
            "usage": normalize_usage(None),
            "latency_ms": 0.0,
            "infra_error": last_err or "gateway_retry_exhausted",
        }
    finally:
        if owns:
            http.close()


def domain_tool_schemas(domain: str) -> list[dict[str, Any]]:
    """Return accurate OpenAI function-tool schemas for the 3 tau2 domains."""
    if domain == "retail":
        specs = [
            (
                "find_user_id_by_name_zip",
                "Find user_id by full name and zip code.",
                {"name": {"type": "string"}, "zip": {"type": "string"}},
                ["name", "zip"],
            ),
            (
                "get_user_details",
                "Get user details by user_id.",
                {"user_id": {"type": "string"}},
                ["user_id"],
            ),
            (
                "get_order_details",
                "Get order details by order_id.",
                {"order_id": {"type": "string"}},
                ["order_id"],
            ),
            (
                "cancel_pending_order",
                "Cancel a pending order with a reason.",
                {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                ["order_id", "reason"],
            ),
            (
                "modify_pending_order_address",
                "Update shipping address for a pending order.",
                {"order_id": {"type": "string"}, "address": {"type": "string"}},
                ["order_id", "address"],
            ),
            (
                "calculate",
                "Evaluate arithmetic expression.",
                {"expression": {"type": "string"}},
                ["expression"],
            ),
        ]
    elif domain == "airline":
        specs = [
            (
                "get_user_details",
                "Get airline user details by user_id.",
                {"user_id": {"type": "string"}},
                ["user_id"],
            ),
            (
                "get_reservation_details",
                "Get reservation details by reservation_id.",
                {"reservation_id": {"type": "string"}},
                ["reservation_id"],
            ),
            (
                "search_direct_flight",
                "Search direct flights.",
                {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                },
                ["origin", "destination", "date"],
            ),
            (
                "cancel_reservation",
                "Cancel a confirmed reservation.",
                {"reservation_id": {"type": "string"}},
                ["reservation_id"],
            ),
            (
                "update_reservation_flights",
                "Update flights/cabin on a reservation.",
                {
                    "reservation_id": {"type": "string"},
                    "cabin": {"type": "string"},
                    "flights": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "flight_number": {"type": "string"},
                                "origin": {"type": "string"},
                                "destination": {"type": "string"},
                                "date": {"type": "string"},
                            },
                            "required": ["flight_number", "origin", "destination", "date"],
                        },
                    },
                },
                ["reservation_id", "cabin", "flights"],
            ),
            (
                "update_reservation_baggages",
                "Update baggage counts on a reservation.",
                {
                    "reservation_id": {"type": "string"},
                    "total_baggages": {"type": "integer"},
                    "nonfree_baggages": {"type": "integer"},
                },
                ["reservation_id", "total_baggages", "nonfree_baggages"],
            ),
        ]
    else:
        specs = [
            (
                "get_customer_by_id",
                "Get telecom customer details.",
                {"customer_id": {"type": "string"}},
                ["customer_id"],
            ),
            (
                "get_line_details",
                "Get telecom line details.",
                {"line_id": {"type": "string"}},
                ["line_id"],
            ),
            (
                "get_data_usage",
                "Get line data usage.",
                {"line_id": {"type": "string"}},
                ["line_id"],
            ),
            (
                "toggle_data_roaming",
                "Enable or disable data roaming on an active line.",
                {"line_id": {"type": "string"}, "enabled": {"type": "boolean"}},
                ["line_id", "enabled"],
            ),
            (
                "restore_mobile_data",
                "Restore mobile data on an active line.",
                {"line_id": {"type": "string"}},
                ["line_id"],
            ),
            (
                "set_network_speed_tier",
                "Set network speed tier (e.g. standard, premium).",
                {"line_id": {"type": "string"}, "tier": {"type": "string"}},
                ["line_id", "tier"],
            ),
            (
                "refuel_data",
                "Add extra data MB to an active line.",
                {"line_id": {"type": "string"}, "amount_mb": {"type": "integer"}},
                ["line_id", "amount_mb"],
            ),
        ]
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        }
        for name, desc, props, req in specs
    ]


def parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return dict(parsed) if isinstance(parsed, Mapping) else {}
        except json.JSONDecodeError:
            return {}
    return {}
