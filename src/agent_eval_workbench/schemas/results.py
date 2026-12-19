"""Independent, recomputable derived result schemas.

Every derived object is bound to its immutable source via ``source_trace_id``
(or the relevant bundle/cohort identifier) plus version stamps.  None of these
objects are embedded in :class:`TrajectoryIR`; multiple instances (for example
two judges, or two pricing versions) may be attached to the same trace.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from agent_eval_workbench.schemas.trajectory import TokenBreakdown


class _DerivedModel(BaseModel):
    model_config = ConfigDict(
        extra="allow",
        populate_by_name=True,
        validate_assignment=False,
    )


class RootCauseCandidate(_DerivedModel):
    """A ranked candidate root cause emitted by attribution stage 2."""

    step_index: int | None = None
    first_faulty_step: int | None = None
    actor_id: str | None = None
    faulty_actor_id: str | None = None
    constraint_id: str | None = None
    category: str | None = None
    agent_rx_category: str | None = None
    primary_mast_code: str | None = None
    mast_code: str | None = None
    secondary_mast_codes: list[str] = Field(default_factory=list)
    severity_tier: int | None = None
    blocks_dag_frontier: bool | None = None
    recovered_at_step: int | None = None
    rationale: str | None = None
    summary: str | None = None
    confidence: float | None = None
    evidence: list[Any] = Field(default_factory=list)


class EvidenceReference(_DerivedModel):
    """Auditable pointer to the step/observation supporting a verdict."""

    step_index: int | None = None
    source: str | None = None
    quote: str | None = None
    field: str | None = None
    tool_name: str | None = None
    call_id: str | None = None
    constraint_id: str | None = None
    observation: Any = None
    note: str | None = None


class EvaluationResult(_DerivedModel):
    source_trace_id: str = Field(min_length=1)
    evaluator_version: str | None = None
    judge_model_id: str | None = None
    eval_id: str | None = None
    benchmark_passed: bool = False
    workbench_passed: bool = False
    benchmark_reward: float | None = None
    progress_score: float | None = None
    efficiency_score: float | None = None
    guardrail_violated: bool = False
    milestone_dag_passed: bool | None = None
    terminal_state_diff: Any = None
    rubric_results: list[Any] = Field(default_factory=list)
    overall_semantic_pass: bool | None = None
    invalid_unanchored_verdict: bool = False
    judge_usage: TokenBreakdown | dict[str, Any] | None = None
    judge_cost_usd: float | None = None
    judge_cost: float | None = None
    layer1_passed: bool | None = None
    layer2_passed: bool | None = None
    reason: str | None = None

    @field_validator("judge_usage", mode="before")
    @classmethod
    def _dict_usage_to_token_breakdown(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            try:
                return TokenBreakdown.model_validate(dict(value))
            except Exception:  # noqa: BLE001 - keep permissive derived payload
                return dict(value)
        return value


class CostResult(_DerivedModel):
    source_trace_id: str = Field(min_length=1)
    eval_id: str | None = None
    pricing_version: str = Field(min_length=1)
    currency: Literal["USD"] = "USD"
    execution_cost_usd: float = 0.0
    eval_cost_usd: float = 0.0
    total_billed_spend: float = 0.0
    valid_eval_spend: float = 0.0
    agent_cost_usd: float | None = None
    simulator_cost_usd: float | None = None
    infra_retry_cost_usd: float | None = None
    sim_fault_spend: float | None = None
    judge_cost_usd: float | None = None
    judge_cost: float | None = None
    raw_cps: float | None = None
    calibrated_est_cps: float | None = None
    cost_per_run: float | None = None
    wasted_spend_pct: float | None = None
    valid_run_count: int | None = None
    billed_run_count: int | None = None
    token_cost_breakdown: dict[str, Any] | None = None

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.upper()
        return value


class AttributionResult(_DerivedModel):
    source_trace_id: str = Field(min_length=1)
    attributor_version: str | None = None
    first_faulty_step: int | None = None
    faulty_actor_id: str | None = None
    root_cause_candidates: list[RootCauseCandidate] = Field(default_factory=list)
    terminal_symptom: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float | None = None
    verification_status: Literal[
        "rule_supported",
        "judge_supported",
        "replay_supported",
        "inconclusive",
    ] = "inconclusive"
    primary_mast_code: str | None = None
    secondary_mast_codes: list[str] = Field(default_factory=list)
    agent_rx_category: str | None = None
    attributor_model_id: str | None = None
    validation_log: list[Any] = Field(default_factory=list)


class CalibrationResult(_DerivedModel):
    calibration_dataset_id: str = Field(min_length=1)
    eval_bundle_id: str = Field(min_length=1)
    judge_version: str | None = None
    calibration_status: str | None = None
    confusion_matrix: Any = None
    n_pos: int | None = None
    n_neg: int | None = None
    tp: int | None = None
    fp: int | None = None
    tn: int | None = None
    fn: int | None = None
    precision: float | None = None
    tpr: float | None = None
    fpr: float | None = None
    youden_j: float | None = None
    rg_params: dict[str, Any] | None = None
    theta_rg: float | None = None
    theta_rg_estimate: float | None = None
    valid_bootstrap_ratio: float | None = None
    dropped_resamples: int | None = None
    bootstrap_samples: int | None = None
    bootstrap_seed: int | None = None
    ci_status: str | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_interval: list[float] | None = None
    raw_judge_confusion_matrix: Any = None
    hybrid_judge_confusion_matrix: Any = None
    created_at: str | None = None


class MetricsResult(_DerivedModel):
    eval_bundle_id: str = Field(min_length=1)
    cohort_id: str = Field(min_length=1)
    metric_version: str | None = None
    cohort_mode: Literal["fixed_cohort", "available_case"]
    k: int | None = Field(default=None, ge=1)
    pass_at_k: float | None = None
    pass_pow_k: float | None = Field(
        default=None,
        validation_alias=AliasChoices("pass_pow_k", "pass_hat_k", "pass_k"),
    )
    task_coverage_k: float | None = Field(
        default=None,
        validation_alias=AliasChoices("task_coverage_k", "coverage"),
    )
    min_coverage: float = 0.90
    coverage_status: str | None = None
    gate_status: str | None = None
    insufficient_coverage: bool | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_interval: Any = None
    raw_cps: float | None = None
    calibrated_est_cps: float | None = None
    bootstrap_samples: int | None = None
    bootstrap_seed: int | None = None
    infra_error_rate: float | None = None
    simulator_fault_rate: float | None = None
    wasted_spend_pct: float | None = None
    cost_per_run: float | None = None
    task_latency_ms: Any = None
    progress_score: float | None = None
    efficiency_score: float | None = None

    @property
    def pass_hat_k(self) -> float | None:
        return self.pass_pow_k

    @property
    def pass_k(self) -> float | None:
        return self.pass_pow_k

    @property
    def coverage(self) -> float | None:
        return self.task_coverage_k


class ReplayRun(_DerivedModel):
    source_trace_id: str | None = None
    replay_trace_id: str | None = None
    replay_mode: Literal["exact_replay", "stateful_resume", "counterfactual_replay"] | None = None
    parent_trace_id: str | None = None
    replay_from_step: int | None = Field(default=None, ge=0)
    checkpoint_ref: str | None = None
    cache_bypassed: bool | None = None
    counterfactual_patch: Any = None
    override_system_prompt: Any = None
    inject_hint: Any = None
    patch_memory: Any = None
    override_context_policy: Any = None
    passed: bool | None = None
    success: bool | None = None
    status: str | None = None
    error: Any = None
    diff_summary: Any = None
    trajectory: Any = None
    replay_trajectory: Any = None
    replay_result: Any = None
    replay_bundle_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_replay_aliases(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            data = dict(value)
            if "replay_mode" not in data and "mode" in data:
                data["replay_mode"] = data.pop("mode")
            if "replay_trace_id" not in data and "trace_id" in data:
                data["replay_trace_id"] = data.pop("trace_id")
            if "source_trace_id" not in data and "parent_trace_id" in data:
                parent = data.get("parent_trace_id")
                if parent is not None:
                    data["source_trace_id"] = parent
            return data
        return value


__all__ = [
    "AttributionResult",
    "CalibrationResult",
    "CostResult",
    "EvaluationResult",
    "EvidenceReference",
    "MetricsResult",
    "ReplayRun",
    "RootCauseCandidate",
]
