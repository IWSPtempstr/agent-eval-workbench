"""Token pricing, dual-ledger FinOps rollups, and Pareto frontiers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from agent_eval_workbench.metrics.pricing import (
    ModelPricing,
    PricingTable,
    compute_token_cost_breakdown,
    compute_token_cost_usd,
    normalize_token_buckets,
)
from agent_eval_workbench.metrics.safety_latency import (
    FinOpsRecord,
    ParetoCandidate,
    ParetoResult,
    compute_pareto_frontier,
)
from agent_eval_workbench.metrics.stability import DEFAULT_METRIC_VERSION
from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.schemas.results import CostResult, MetricsResult

_GRADABLE_VERDICTS = frozenset({"pass", "fail"})


def _component_cost(table: PricingTable, usage: Any, model_id: str | None) -> float | None:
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
    # Every actually-incurred agent dollar is billed exactly once.  Failed and
    # non-evaluable runs must not silently vanish from the total ledger.
    valid = infra_bucket = sim_fault = non_eval = 0.0
    if record.status == "infra_error":
        infra_bucket = _sum_optional([raw_retry, agent])
    elif record.status == "simulator_fault":
        infra_bucket = raw_retry
        sim_fault = agent
    elif record.is_valid_eval:
        infra_bucket = raw_retry
        valid = agent
    else:
        infra_bucket = raw_retry
        non_eval = agent
    components = {
        "agent": agent,
        "simulator": simulator,
        "judge": judge,
        "infra_retry_cost": infra_bucket,
        "sim_fault_spend": sim_fault,
        "valid_eval_spend": valid,
        "non_eval_agent_spend": non_eval,
    }
    breakdown: dict[str, Any] = {
        "agent": None,
        "simulator": None,
        "judge": None,
        "infra_retry": None,
        "non_eval_agent_spend": non_eval,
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
    billed = _sum_optional([valid, infra, sim_fault, components["non_eval_agent_spend"]])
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
    ungradable_spend_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    cps_status = property(lambda self: self.metrics.cps_status)
    raw_cps = property(lambda self: self.metrics.raw_cps)
    calibrated_est_cps = property(lambda self: self.metrics.calibrated_est_cps)
    cost_per_run = property(lambda self: self.metrics.cost_per_run)
    wasted_spend_pct = property(lambda self: self.metrics.wasted_spend_pct)
    valid_eval_spend = property(lambda self: self.cost_result.valid_eval_spend)
    total_billed_spend = property(lambda self: self.cost_result.total_billed_spend)
    non_eval_agent_spend = property(
        lambda self: (self.cost_result.token_cost_breakdown or {}).get("non_eval_agent_spend")
    )


def _calibration_attr(calibration: Any, name: str) -> Any:
    if calibration is None:
        return None
    if isinstance(calibration, Mapping):
        return calibration.get(name)
    return getattr(calibration, name, None)


def _layer3_valid(
    layer3_valid: bool | None, calibration: Any | None, calibration_status: str | None
) -> bool:
    if layer3_valid is not None:
        return layer3_valid
    status = calibration_status
    if status is None:
        status = _calibration_attr(calibration, "calibration_status")
    return status in {"calibrated", "valid"}


def _valid_theta(theta: Any) -> bool:
    try:
        value = float(theta)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and 0.0 < value <= 1.0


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
    non_eval_total = _sum_optional([c["non_eval_agent_spend"] for c in comps])
    billed = _sum_optional([valid_spend, infra_total, sim_fault_total, non_eval_total])
    valid_count = sum(1 for item in items if item.is_valid_eval)
    gradable_count = sum(
        1 for item in items if item.is_valid_eval and item.verdict in _GRADABLE_VERDICTS
    )
    pass_count = sum(1 for item in items if item.is_valid_eval and item.verdict == "pass")
    ungradable_spend = _sum_optional(
        [
            comp["valid_eval_spend"]
            for item, comp in zip(items, comps, strict=True)
            if item.is_valid_eval and item.verdict == "ungradable"
        ]
    )
    ungradable_pct = None
    if valid_spend is not None and valid_spend > 0.0 and ungradable_spend is not None:
        ungradable_pct = max(0.0, min(100.0, ungradable_spend / valid_spend * 100.0))
    if valid_count == 0 or valid_spend is None:
        cps_status, raw_cps = "insufficient_data", None
    elif pass_count == 0:
        cps_status, raw_cps = "unsolved", None
    else:
        cps_status, raw_cps = "valid", valid_spend / pass_count
    calibration_bundle = _calibration_attr(calibration, "eval_bundle_id")
    bundle_matches = calibration_bundle is None or calibration_bundle == eval_bundle_id
    theta = theta_rg if theta_rg is not None else _calibration_attr(calibration, "theta_rg")
    calibrated = None
    if (
        _layer3_valid(layer3_valid, calibration, calibration_status)
        and bundle_matches
        and _valid_theta(theta)
        and valid_spend is not None
        and gradable_count > 0
    ):
        calibrated = valid_spend / (gradable_count * float(theta))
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
            "non_eval_agent_spend": non_eval_total,
        },
    )
    return FinOpsReport(
        cost_result=aggregate,
        metrics=metrics,
        run_costs=run_costs,
        ungradable_spend_pct=ungradable_pct,
    )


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
