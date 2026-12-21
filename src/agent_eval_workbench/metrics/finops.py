"""Token pricing, dual-ledger FinOps rollups, and Pareto frontiers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from agent_eval_workbench.metrics.safety_latency import (
    FinOpsRecord,
    ParetoCandidate,
    ParetoResult,
    compute_pareto_frontier,
)
from agent_eval_workbench.metrics.stability import DEFAULT_METRIC_VERSION
from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.results import CostResult, MetricsResult
from agent_eval_workbench.schemas.trajectory import TokenBreakdown

_GRADABLE_VERDICTS = frozenset({"pass", "fail"})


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


def _component_cost(
    table: PricingTable, usage: TokenBreakdown | None, model_id: str | None
) -> float | None:
    if usage is None:
        return None if model_id is not None else 0.0
    if model_id is None:
        raise ValueError("model_id is required when token usage is present")
    return compute_token_cost_usd(usage, table.require(model_id))


def _sum_optional(values: Sequence[float | None]) -> float | None:
    if any(value is None for value in values):
        return None
    return float(sum(value for value in values if value is not None))


def _run_components(
    record: FinOpsRecord, table: PricingTable
) -> tuple[dict[str, float | None], dict[str, Any]]:
    agent = _component_cost(table, record.agent_usage, record.agent_model_id)
    simulator = _component_cost(table, record.simulator_usage, record.simulator_model_id)
    judge = _component_cost(table, record.judge_usage, record.judge_model_id)
    retry_model = record.infra_retry_model_id or record.agent_model_id
    retry = _component_cost(table, record.infra_retry_usage, retry_model)
    raw_retry = 0.0 if record.infra_retry_usage is None else retry
    infra_bucket = (
        _sum_optional([raw_retry, agent]) if record.status == "infra_error" else raw_retry
    )
    sim_fault = agent if record.status == "simulator_fault" else 0.0
    valid = agent if record.is_valid_eval else 0.0
    components = {
        "agent": agent,
        "simulator": simulator,
        "judge": judge,
        "infra_retry_cost": infra_bucket,
        "sim_fault_spend": sim_fault,
        "valid_eval_spend": valid,
    }
    breakdown: dict[str, Any] = {
        "agent": None,
        "simulator": None,
        "judge": None,
        "infra_retry": None,
    }
    for key, usage, model in (
        ("agent", record.agent_usage, record.agent_model_id),
        ("simulator", record.simulator_usage, record.simulator_model_id),
        ("judge", record.judge_usage, record.judge_model_id),
        ("infra_retry", record.infra_retry_usage, retry_model),
    ):
        if usage is not None and model is not None:
            breakdown[key] = compute_token_cost_breakdown(usage, table.require(model))
    return components, breakdown


def _build_run_cost(
    item: FinOpsRecord,
    table: PricingTable,
    components: dict[str, float | None],
    breakdown: dict[str, Any],
) -> CostResult:
    valid, infra, sim_fault = (
        components["valid_eval_spend"],
        components["infra_retry_cost"],
        components["sim_fault_spend"],
    )
    billed = _sum_optional([valid, infra, sim_fault])
    execution = _sum_optional([components["agent"], components["simulator"]])
    judge = components["judge"]
    if judge not in (None, 0.0) and item.eval_id is None:
        raise ValueError("eval_id is required when judge usage produces cost")
    include_eval = item.eval_id is not None and judge is not None
    return CostResult(
        source_trace_id=item.source_trace_id,
        eval_id=item.eval_id,
        pricing_version=table.pricing_version,
        currency=table.currency,
        execution_cost_usd=execution,
        eval_cost_usd=judge if include_eval else None,
        total_billed_spend=billed,
        valid_eval_spend=valid,
        agent_cost_usd=components["agent"],
        simulator_cost_usd=components["simulator"],
        infra_retry_cost_usd=infra,
        sim_fault_spend=sim_fault,
        judge_cost_usd=judge if include_eval else None,
        judge_cost=judge if include_eval else None,
        token_cost_breakdown=breakdown,
    )


def compute_run_cost(
    record: FinOpsRecord | Mapping[str, Any], pricing_table: PricingTable
) -> CostResult:
    item = record if isinstance(record, FinOpsRecord) else FinOpsRecord.model_validate(record)
    components, breakdown = _run_components(item, pricing_table)
    return _build_run_cost(item, pricing_table, components, breakdown)


class FinOpsReport(StrictImmutableModel):
    cost_result: CostResult
    metrics: MetricsResult
    run_costs: list[CostResult] = Field(default_factory=list)

    cps_status = property(lambda self: self.metrics.cps_status)
    raw_cps = property(lambda self: self.metrics.raw_cps)
    calibrated_est_cps = property(lambda self: self.metrics.calibrated_est_cps)
    cost_per_run = property(lambda self: self.metrics.cost_per_run)
    wasted_spend_pct = property(lambda self: self.metrics.wasted_spend_pct)
    valid_eval_spend = property(lambda self: self.cost_result.valid_eval_spend)
    total_billed_spend = property(lambda self: self.cost_result.total_billed_spend)


def _layer3_valid(
    layer3_valid: bool | None, calibration: Any | None, calibration_status: str | None
) -> bool:
    if layer3_valid is not None:
        return layer3_valid
    status = calibration_status
    if status is None and calibration is not None:
        status = getattr(calibration, "calibration_status", None)
    return status in {"calibrated", "valid"}


def compute_finops(
    records: Sequence[FinOpsRecord | Mapping[str, Any]],
    pricing_table: PricingTable,
    *,
    eval_bundle_id: str = "finops-bundle",
    cohort_id: str = "finops-cohort",
    source_trace_id: str | None = None,
    eval_id: str | None = None,
    cohort_mode: Literal["fixed_cohort", "available_case"] = "available_case",
    metric_version: str = DEFAULT_METRIC_VERSION,
    calibration: Any | None = None,
    calibration_status: str | None = None,
    theta_rg: float | None = None,
    layer3_valid: bool | None = None,
) -> FinOpsReport:
    items = [
        item if isinstance(item, FinOpsRecord) else FinOpsRecord.model_validate(item)
        for item in records
    ]
    computed = [_run_components(item, pricing_table) for item in items]
    run_costs = [
        _build_run_cost(item, pricing_table, comp, brk)
        for item, (comp, brk) in zip(items, computed, strict=True)
    ]
    comps = [comp for comp, _ in computed]
    agent_total = _sum_optional([c["agent"] for c in comps])
    simulator_total = _sum_optional([c["simulator"] for c in comps])
    judge_total = _sum_optional([c["judge"] for c in comps])
    valid_spend = _sum_optional([c["valid_eval_spend"] for c in comps])
    infra_total = _sum_optional([c["infra_retry_cost"] for c in comps])
    sim_fault_total = _sum_optional([c["sim_fault_spend"] for c in comps])
    billed = _sum_optional([valid_spend, infra_total, sim_fault_total])
    valid_count = sum(1 for item in items if item.is_valid_eval)
    gradable_count = sum(
        1 for item in items if item.is_valid_eval and item.verdict in _GRADABLE_VERDICTS
    )
    pass_count = sum(1 for item in items if item.is_valid_eval and item.verdict == "pass")
    if valid_count == 0 or valid_spend is None:
        cps_status, raw_cps = "insufficient_data", None
    elif pass_count == 0:
        cps_status, raw_cps = "unsolved", None
    else:
        cps_status, raw_cps = "valid", valid_spend / pass_count
    theta = theta_rg if theta_rg is not None else getattr(calibration, "theta_rg", None)
    calibrated = None
    if (
        _layer3_valid(layer3_valid, calibration, calibration_status)
        and theta is not None
        and theta > 0.0
        and valid_spend is not None
        and gradable_count > 0
    ):
        calibrated = valid_spend / (gradable_count * theta)
    cost_per_run = (
        valid_spend / valid_count if (valid_spend is not None and valid_count > 0) else None
    )
    wasted = None
    if billed is not None and valid_spend is not None and billed > 0.0:
        wasted = max(0.0, min(100.0, (billed - valid_spend) / billed * 100.0))
    metrics = MetricsResult(
        eval_bundle_id=eval_bundle_id,
        cohort_id=cohort_id,
        metric_version=metric_version,
        cohort_mode=cohort_mode,
        cps_status=cps_status,
        raw_cps=raw_cps,
        calibrated_est_cps=calibrated,
        cost_per_run=cost_per_run,
        wasted_spend_pct=wasted,
    )
    resolved_eval_id = eval_id or eval_bundle_id
    aggregate = CostResult(
        source_trace_id=source_trace_id or eval_bundle_id,
        eval_id=resolved_eval_id,
        pricing_version=pricing_table.pricing_version,
        currency=pricing_table.currency,
        execution_cost_usd=_sum_optional([agent_total, simulator_total]),
        eval_cost_usd=judge_total,
        total_billed_spend=billed,
        valid_eval_spend=valid_spend,
        agent_cost_usd=agent_total,
        simulator_cost_usd=simulator_total,
        infra_retry_cost_usd=infra_total,
        sim_fault_spend=sim_fault_total,
        judge_cost_usd=judge_total,
        judge_cost=judge_total,
        raw_cps=raw_cps,
        calibrated_est_cps=calibrated,
        cost_per_run=cost_per_run,
        wasted_spend_pct=wasted,
        valid_run_count=valid_count,
        billed_run_count=len(items),
        token_cost_breakdown={
            "agent": agent_total,
            "simulator": simulator_total,
            "judge": judge_total,
            "infra_retry": infra_total,
        },
    )
    return FinOpsReport(cost_result=aggregate, metrics=metrics, run_costs=run_costs)


__all__ = [
    "FinOpsRecord",
    "FinOpsReport",
    "ModelPricing",
    "ParetoCandidate",
    "ParetoResult",
    "PricingTable",
    "compute_finops",
    "compute_pareto_frontier",
    "compute_run_cost",
    "compute_token_cost_breakdown",
    "compute_token_cost_usd",
    "normalize_token_buckets",
]
