"""Token pricing tables and per-usage USD cost computation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.trajectory import TokenBreakdown


class ModelPricing(StrictImmutableModel):
    """Per-million-token USD rates plus provider token-reporting convention flags."""

    model_id: str = Field(min_length=1)
    input_per_million: float = Field(ge=0.0, validation_alias="input")
    cached_input_per_million: float = Field(ge=0.0, validation_alias="cached_input")
    output_per_million: float = Field(ge=0.0, validation_alias="output")
    reasoning_per_million: float = Field(ge=0.0, validation_alias="reasoning")
    cached_included_in_input: bool
    reasoning_included_in_output: bool

    input = property(lambda self: self.input_per_million)
    cached_input = property(lambda self: self.cached_input_per_million)
    output = property(lambda self: self.output_per_million)
    reasoning = property(lambda self: self.reasoning_per_million)


class PricingTable(StrictImmutableModel):
    pricing_version: str = Field(min_length=1)
    currency: Literal["USD"] = "USD"
    unit: str = Field(default="per_million_tokens", min_length=1)
    models: dict[str, ModelPricing]

    @model_validator(mode="after")
    def _validate_models(self) -> PricingTable:
        if not self.models:
            raise ValueError("pricing table must define at least one model")
        for key, pricing in self.models.items():
            if key != pricing.model_id:
                raise ValueError("pricing model key must match ModelPricing.model_id")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> PricingTable:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or not isinstance(raw.get("models"), Mapping):
            raise ValueError("pricing YAML requires top-level and 'models' mappings")
        models: dict[str, ModelPricing] = {}
        for model_id, spec in raw["models"].items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"pricing entry for {model_id!r} must be a mapping")
            data = dict(spec)
            if data.pop("model_id", model_id) != model_id:
                raise ValueError(f"pricing entry model_id mismatch for {model_id!r}")
            models[str(model_id)] = ModelPricing(model_id=str(model_id), **data)
        return cls(
            pricing_version=str(raw["pricing_version"]),
            currency=str(raw.get("currency", "USD")).upper(),
            unit=str(raw.get("unit", "per_million_tokens")),
            models=models,
        )

    def get(self, model_id: str) -> ModelPricing | None:
        return self.models.get(model_id)

    def require(self, model_id: str) -> ModelPricing:
        pricing = self.models.get(model_id)
        if pricing is None:
            raise KeyError(f"model_id {model_id!r} is absent from {self.pricing_version}")
        return pricing


def _as_usage(usage: TokenBreakdown | Mapping[str, Any]) -> TokenBreakdown:
    return (
        usage if isinstance(usage, TokenBreakdown) else TokenBreakdown.model_validate(dict(usage))
    )


def normalize_token_buckets(usage: TokenBreakdown) -> dict[str, int] | None:
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cached_input_tokens,
        usage.reasoning_tokens,
    )
    if any(value is None for value in counts):
        return None
    input_tokens, output_tokens = int(usage.input_tokens), int(usage.output_tokens)
    cached, reasoning = int(usage.cached_input_tokens), int(usage.reasoning_tokens)
    if usage.cached_included_in_input:
        if cached > input_tokens:
            raise ValueError("cached_input_tokens cannot exceed input_tokens when included")
        full_input = input_tokens - cached
    else:
        full_input = input_tokens
    if usage.reasoning_included_in_output:
        if reasoning > output_tokens:
            raise ValueError("reasoning_tokens cannot exceed output_tokens when included")
        billable_output = output_tokens - reasoning
    else:
        billable_output = output_tokens
    return {
        "full_input_tokens": full_input,
        "cached_input_tokens": cached,
        "output_tokens": billable_output,
        "reasoning_tokens": reasoning,
    }


def compute_token_cost_breakdown(
    usage: TokenBreakdown | Mapping[str, Any], pricing: ModelPricing
) -> dict[str, Any] | None:
    breakdown = normalize_token_buckets(_as_usage(usage))
    if breakdown is None:
        return None
    per_million = {
        "full_input": pricing.input_per_million,
        "cached_input": pricing.cached_input_per_million,
        "output": pricing.output_per_million,
        "reasoning": pricing.reasoning_per_million,
    }
    counts = {
        "full_input": breakdown["full_input_tokens"],
        "cached_input": breakdown["cached_input_tokens"],
        "output": breakdown["output_tokens"],
        "reasoning": breakdown["reasoning_tokens"],
    }
    costs = {key: counts[key] * per_million[key] / 1_000_000.0 for key in per_million}
    return {
        "model_id": pricing.model_id,
        "buckets": breakdown,
        "bucket_costs_usd": costs,
        "total_cost_usd": sum(costs.values()),
    }


def compute_token_cost_usd(
    usage: TokenBreakdown | Mapping[str, Any], pricing: ModelPricing
) -> float | None:
    if isinstance(usage, ModelPricing) and not isinstance(pricing, ModelPricing):
        usage, pricing = pricing, usage
    result = compute_token_cost_breakdown(usage, pricing)
    return None if result is None else float(result["total_cost_usd"])


def default_pricing_path() -> Path:
    """Return the packaged default pricing table path (importlib.resources based)."""

    from importlib import resources

    resource = resources.files("agent_eval_workbench").joinpath("_configs", "pricing.v2.yaml")
    return Path(str(resource))


def load_default_pricing() -> PricingTable:
    """Load the packaged default pricing table from package resources."""

    return PricingTable.from_yaml(default_pricing_path())


__all__ = [
    "ModelPricing",
    "PricingTable",
    "compute_token_cost_breakdown",
    "compute_token_cost_usd",
    "default_pricing_path",
    "load_default_pricing",
    "normalize_token_buckets",
]
