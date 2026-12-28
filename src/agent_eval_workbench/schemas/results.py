"""Independent, recomputable derived result schemas.

Every derived object is bound to its immutable source via required trace,
bundle, cohort, or dataset identifiers plus explicit version stamps.  Results
never live inside :class:`TrajectoryIR`; multiple versions can coexist for the
same source and are distinguished by their deterministic result fingerprint.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import AliasChoices, Field, field_validator, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel, content_id
from agent_eval_workbench.schemas.trajectory import TokenBreakdown

_ID = Field(min_length=1, pattern=r"\S")


class _DerivedModel(StrictImmutableModel):
    """Strict, frozen, content-fingerprinted base for derived results."""

    def compute_result_fingerprint(self) -> str:
        """Return the stable SHA-256 content address of this derived result."""

        return content_id(self.model_dump(mode="json"))

    @property
    def result_fingerprint(self) -> str:
        return self.compute_result_fingerprint()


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
    source_trace_id: str = _ID
    eval_id: str | None = Field(default=None, pattern=r"\S")
    evaluator_version: str = _ID
    judge_model_id: str | None = Field(pattern=r"\S")
    benchmark_passed: bool | None = None
    workbench_passed: bool | None = None
    verdict: Literal["pass", "fail", "ungradable"] | None = None
    ungradable_reason: str | None = Field(default=None, pattern=r"\S")
    score_label_source: Literal["benchmark_passed", "workbench_passed"] | None = None
    benchmark_reward: float | None = None
    progress_score: float | None = None
    efficiency_score: float | None = None
    guardrail_violated: bool | None = None
    milestone_dag_passed: bool | None = None
    terminal_state_diff: Any = None
    rubric_results: list[Any] = Field(default_factory=list)
    overall_semantic_pass: bool | None = None
    invalid_unanchored_verdict: bool | None = None
    judge_usage: TokenBreakdown | None = None
    judge_cost_usd: float | None = None
    judge_cost: float | None = None
    layer1_passed: bool | None = None
    layer2_passed: bool | None = None
    reason: str | None = None

    @field_validator("judge_usage", mode="before")
    @classmethod
    def _normalize_judge_usage(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            data = dict(value)
            for key in (
                "input_tokens",
                "output_tokens",
                "cached_input_tokens",
                "reasoning_tokens",
            ):
                data.setdefault(key, None)
            data.setdefault("cached_included_in_input", True)
            data.setdefault("reasoning_included_in_output", True)
            return TokenBreakdown.model_validate(data)
        return value

    @model_validator(mode="after")
    def _validate_three_state_verdict(self) -> EvaluationResult:
        if self.verdict == "ungradable":
            if self.ungradable_reason is None:
                raise ValueError("verdict='ungradable' requires non-empty ungradable_reason")
            if self.workbench_passed is not None:
                raise ValueError("verdict='ungradable' requires workbench_passed to be None")
            return self
        if self.ungradable_reason is not None:
            raise ValueError("ungradable_reason is only valid when verdict='ungradable'")
        if self.verdict == "pass" and self.workbench_passed is False:
            raise ValueError("verdict='pass' contradicts workbench_passed=False")
        if self.verdict == "fail" and self.workbench_passed is True:
            raise ValueError("verdict='fail' contradicts workbench_passed=True")
        if self.verdict in ("pass", "fail") and self.score_label_source is not None:
            expected = self.verdict == "pass"
            label = getattr(self, self.score_label_source)
            if label is not expected:
                raise ValueError(
                    f"verdict={self.verdict!r} requires {self.score_label_source}={expected} "
                    "when score_label_source is specified"
                )
        return self


class CostResult(_DerivedModel):
    source_trace_id: str = _ID
    eval_id: str | None = Field(default=None, pattern=r"\S")
    pricing_version: str = _ID
    currency: Literal["USD"] = "USD"
    execution_cost_usd: float | None = None
    eval_cost_usd: float | None = None
    total_billed_spend: float | None = None
    valid_eval_spend: float | None = None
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
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _require_eval_id_for_eval_costs(self) -> CostResult:
        if self.eval_id is None and any(
            value is not None
            for value in (self.eval_cost_usd, self.judge_cost_usd, self.judge_cost)
        ):
            raise ValueError(
                "eval_id is required when eval_cost_usd, judge_cost_usd, or judge_cost is set"
            )
        return self


class AttributionResult(_DerivedModel):
    _OMIT_NONE_FIELDS: ClassVar[frozenset[str]] = frozenset({"learning_signature_dim"})

    source_trace_id: str = _ID
    attributor_version: str | None = Field(default=None, pattern=r"\S")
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
    learning_signature_dim: str | None = None
    validation_log: list[Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_attributor_version(self) -> AttributionResult:
        if self.verification_status != "inconclusive" and self.attributor_version is None:
            raise ValueError(
                "attributor_version is required when verification_status is not 'inconclusive'"
            )
        return self


class CalibrationResult(_DerivedModel):
    calibration_dataset_id: str = _ID
    eval_bundle_id: str = _ID
    judge_version: str = _ID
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
    eval_bundle_id: str = _ID
    cohort_id: str = _ID
    metric_version: str | None = Field(default=None, pattern=r"\S")
    cohort_mode: Literal["fixed_cohort", "available_case"]
    k: int | None = Field(default=None, ge=1)
    pass_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    pass_pow_k: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("pass_pow_k", "pass_hat_k", "pass_k"),
    )
    task_coverage_k: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("task_coverage_k", "coverage"),
    )
    min_coverage: float = Field(default=0.90, ge=0.0, le=1.0)
    gradable_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    ungradable_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    min_gradable_coverage: float = Field(default=0.90, ge=0.0, le=1.0)
    score_label_source: Literal["benchmark_passed", "workbench_passed"] | None = None
    cps_status: Literal["valid", "unsolved", "insufficient_data"] | None = None
    coverage_status: str | None = None
    gate_status: str | None = None
    insufficient_coverage: bool | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_interval: Any = None
    raw_cps: float | None = Field(default=None, ge=0.0)
    calibrated_est_cps: float | None = Field(default=None, ge=0.0)
    bootstrap_samples: int | None = None
    bootstrap_seed: int | None = None
    infra_error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    simulator_fault_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    wasted_spend_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    cost_per_run: float | None = Field(default=None, ge=0.0)
    task_latency_ms: Any = None
    progress_score: float | None = Field(default=None, ge=0.0, le=1.0)
    efficiency_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_metrics(self) -> MetricsResult:
        if self.gradable_rate is not None and self.ungradable_rate is not None:
            if abs(self.gradable_rate + self.ungradable_rate - 1.0) > 1e-6:
                raise ValueError("gradable_rate + ungradable_rate must equal 1.0")
        if self.cps_status in {"unsolved", "insufficient_data"} and self.raw_cps is not None:
            raise ValueError(
                "raw_cps must be None when cps_status is 'unsolved' or 'insufficient_data'"
            )
        if self.cps_status == "valid" and self.raw_cps is None:
            raise ValueError("raw_cps is required when cps_status is 'valid'")
        if self.raw_cps is not None and self.cps_status != "valid":
            raise ValueError("cps_status must be 'valid' when raw_cps is provided")
        metric_values = (
            self.pass_at_k,
            self.pass_pow_k,
            self.task_coverage_k,
            self.gradable_rate,
            self.ungradable_rate,
            self.raw_cps,
            self.calibrated_est_cps,
            self.infra_error_rate,
            self.simulator_fault_rate,
            self.wasted_spend_pct,
            self.cost_per_run,
            self.task_latency_ms,
            self.progress_score,
            self.efficiency_score,
            self.ci_lower,
            self.ci_upper,
            self.confidence_interval,
        )
        if self.metric_version is None and any(value is not None for value in metric_values):
            raise ValueError("metric_version is required when any metric value is present")
        return self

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
    source_trace_id: str = _ID
    replay_trace_id: str = _ID
    replay_mode: Literal["exact_replay", "stateful_resume", "counterfactual_replay"]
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
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if "replay_mode" not in data and "mode" in data:
            data["replay_mode"] = data.pop("mode")
        if "replay_trace_id" not in data and "trace_id" in data:
            data["replay_trace_id"] = data.pop("trace_id")
        if "source_trace_id" not in data and data.get("parent_trace_id") is not None:
            data["source_trace_id"] = data["parent_trace_id"]
        return data

    @model_validator(mode="after")
    def _validate_replay_parent_trace(self) -> ReplayRun:
        if (
            self.source_trace_id is not None
            and self.parent_trace_id is not None
            and self.source_trace_id != self.parent_trace_id
        ):
            raise ValueError("source_trace_id and parent_trace_id must be equal when both are set")
        return self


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
