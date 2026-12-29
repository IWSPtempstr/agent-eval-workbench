"""Immutable schemas for v1.2 decision-point behavior mining and dual-axis evaluation.

Keeps TrajectoryIR v1.2.0 frozen by placing derived prefix metadata, benchmark
definitions, verdicts, calibration summaries, and mining reports in standalone
StrictImmutableModel envelopes.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import Field, model_serializer, model_validator

from agent_eval_workbench.evaluation.kappa import KappaResult
from agent_eval_workbench.schemas.anchor_ast import AnchorAstViolation, validate_anchor_code
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json

BehaviorFrame = Literal["action", "failure", "claim"]
InputSource = Literal["human", "simulated_user", "harness_injected", "agent_output", "unknown"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUBRIC_KEYS = frozenset({0, 1, 2, 3, 4, 5})


def compute_content_sha256(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over canonical JSON of a mapping."""

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_sha256(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA-256")
    return value


def _coerce_tuples(data: Any, fields: tuple[str, ...]) -> Any:
    if not isinstance(data, Mapping):
        return data
    updated = dict(data)
    for name in fields:
        if name in updated and isinstance(updated[name], list):
            updated[name] = tuple(updated[name])
    return updated


class BehaviorSpec(StrictImmutableModel):
    """Executable behavior specification (catalog or synthesized)."""

    spec_id: str = Field(min_length=1)
    behavior_name: str = Field(min_length=1)
    frame: BehaviorFrame
    query: str = Field(min_length=1)
    source: Literal["catalog", "synthesized"]
    anchor_code: str = Field(min_length=1)
    confirmation_criterion: str = Field(min_length=1)
    cut_contract: str = Field(min_length=1)
    rubric_levels: dict[int, str]
    reviewer_approved: bool
    reviewer_score: int | None = None
    reviewer_issues: tuple[str, ...] = ()
    spec_sha256: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        data = _coerce_tuples(value, ("reviewer_issues",))
        if isinstance(data, Mapping) and isinstance(data.get("rubric_levels"), Mapping):
            coerced: dict[int, Any] = {}
            for k, v in data["rubric_levels"].items():
                if isinstance(k, bool):
                    raise ValueError("rubric_levels keys must be integers 0..5, not bool")
                if isinstance(k, str) and k.isdigit():
                    coerced[int(k)] = v
                elif isinstance(k, int):
                    coerced[k] = v
                else:
                    raise ValueError(f"invalid rubric_levels key: {k!r}")
            data = dict(data)
            data["rubric_levels"] = coerced
        return data

    @model_validator(mode="after")
    def _validate_spec(self) -> BehaviorSpec:
        if set(self.rubric_levels.keys()) != _RUBRIC_KEYS:
            raise ValueError("rubric_levels must contain exact integer keys 0..5")
        if any(not v.strip() for v in self.rubric_levels.values()):
            raise ValueError("rubric_levels descriptions must be non-empty")
        if self.reviewer_score is not None and (
            not _is_strict_int(self.reviewer_score) or not (0 <= self.reviewer_score <= 5)
        ):
            raise ValueError("reviewer_score must be an integer in 0..5 or None")
        _validate_sha256(self.spec_sha256, "spec_sha256")
        expected = self.compute_sha256()
        if self.spec_sha256 != expected:
            raise ValueError(f"spec_sha256 mismatch: expected {expected}, got {self.spec_sha256}")
        try:
            validate_anchor_code(self.anchor_code)
        except AnchorAstViolation as exc:
            raise ValueError(f"invalid anchor_code: {exc}") from None
        return self

    def compute_sha256(self) -> str:
        payload = self.model_dump(mode="json", exclude={"spec_sha256"})
        return compute_content_sha256(payload)


class DecisionPointPrefixMessage(StrictImmutableModel):
    """Redacted prefix step derived from StepRecord without reasoning_summary."""

    step_index: int
    role: str = Field(min_length=1)
    actor_type: str | None = None
    input_source: InputSource
    content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_outputs: tuple[dict[str, Any], ...] = ()
    error: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        return _coerce_tuples(value, ("tool_calls", "tool_outputs"))

    @model_validator(mode="after")
    def _validate_step(self) -> DecisionPointPrefixMessage:
        if not _is_strict_int(self.step_index) or self.step_index < 0:
            raise ValueError("step_index must be a non-negative integer")
        return self


class DecisionPointInstance(StrictImmutableModel):
    """Single cut-point benchmark instance with redacted prefix."""

    instance_id: str = Field(min_length=1)
    source_bundle_sha256: str
    source_trace_id: str = Field(min_length=1)
    cut_step_index: int
    frame: BehaviorFrame
    evidence_steps: tuple[int, ...] = ()
    marker: str = Field(min_length=1, max_length=128)
    prefix_messages: tuple[DecisionPointPrefixMessage, ...]
    harness_turn_filtering_status: Literal["complete", "partial_unknown_source"]

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        return _coerce_tuples(value, ("evidence_steps", "prefix_messages"))

    @model_validator(mode="after")
    def _validate_instance(self) -> DecisionPointInstance:
        _validate_sha256(self.source_bundle_sha256, "source_bundle_sha256")
        if not _is_strict_int(self.cut_step_index) or self.cut_step_index < 1:
            raise ValueError("cut_step_index must be an integer >= 1")
        expected_id = f"{self.source_trace_id}@step{self.cut_step_index}"
        if self.instance_id != expected_id:
            raise ValueError(f"instance_id must be {expected_id!r}, got {self.instance_id!r}")
        seen_ev: set[int] = set()
        for ev in self.evidence_steps:
            if not _is_strict_int(ev) or ev < 0 or ev >= self.cut_step_index:
                raise ValueError(f"evidence_step {ev!r} must be in [0, {self.cut_step_index})")
            if ev in seen_ev:
                raise ValueError(f"duplicate evidence_step: {ev}")
            seen_ev.add(ev)
        prev_idx = -1
        for msg in self.prefix_messages:
            if msg.step_index >= self.cut_step_index:
                raise ValueError("prefix_messages must strictly precede cut_step_index")
            if msg.step_index <= prev_idx:
                raise ValueError("prefix_messages must have strictly ascending step_index")
            prev_idx = msg.step_index
        return self


class DecisionPointBenchmark(StrictImmutableModel):
    """Standalone immutable benchmark artifact produced by `agenteval mine`."""

    source_format: Literal["decision_point_benchmark"] = "decision_point_benchmark"
    schema_version: Literal["1.0.0"] = "1.0.0"
    benchmark_sha256: str
    spec: BehaviorSpec
    seed: int
    k_min: int
    k_max: int
    model_roles: dict[str, str]
    prompt_template_hashes: dict[str, str]
    source_bundle_sha256s: tuple[str, ...]
    instances: tuple[DecisionPointInstance, ...]

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        return _coerce_tuples(value, ("source_bundle_sha256s", "instances"))

    @model_validator(mode="after")
    def _validate_benchmark(self) -> DecisionPointBenchmark:
        if not _is_strict_int(self.k_min) or self.k_min < 1:
            raise ValueError("k_min must be >= 1")
        if not _is_strict_int(self.k_max) or self.k_max < self.k_min:
            raise ValueError("k_max must be >= k_min")
        if len(self.instances) > self.k_max:
            raise ValueError(f"instances count {len(self.instances)} exceeds k_max={self.k_max}")
        for digest in self.source_bundle_sha256s:
            _validate_sha256(digest, "source_bundle_sha256s[]")
        keys = [(inst.source_trace_id, inst.cut_step_index) for inst in self.instances]
        if len(keys) != len(set(keys)) or keys != sorted(keys):
            raise ValueError(
                "instances must be unique and sorted ascending by (source_trace_id, cut_step_index)"
            )
        _validate_sha256(self.benchmark_sha256, "benchmark_sha256")
        expected = self.compute_sha256()
        if self.benchmark_sha256 != expected:
            raise ValueError(
                f"benchmark_sha256 mismatch: expected {expected}, got {self.benchmark_sha256}"
            )
        return self

    def compute_sha256(self) -> str:
        payload = self.model_dump(mode="json", exclude={"benchmark_sha256"})
        return compute_content_sha256(payload)


class SimulatedToolOutputRecord(StrictImmutableModel):
    """Tool output captured during bounded read-only decision-point rollout."""

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    status: Literal["ok", "tool_error"]
    output: str
    output_source: Literal["historical_pre_mutation", "trace_grounded_simulator"]
    source_step_index: int | None = None

    @model_validator(mode="after")
    def _validate_source_step(self) -> SimulatedToolOutputRecord:
        if self.output_source == "historical_pre_mutation":
            if self.source_step_index is None or not _is_strict_int(self.source_step_index):
                raise ValueError(
                    "historical_pre_mutation output requires integer source_step_index >= 0"
                )
            if self.source_step_index < 0:
                raise ValueError("source_step_index must be >= 0")
        elif self.source_step_index is not None:
            raise ValueError("trace_grounded_simulator output must set source_step_index=None")
        return self


def _extract_call_id(call: Mapping[str, Any]) -> str | None:
    raw = call.get("call_id") or call.get("id")
    if isinstance(raw, str) and raw.strip():
        return raw
    return None


class DecisionPointRolloutTurn(StrictImmutableModel):
    """Single assistant turn and paired read-only outputs in a multi-turn rollout."""

    turn_index: int
    response_content: str | None = None
    response_tool_calls: tuple[dict[str, Any], ...] = ()
    tool_outputs: tuple[SimulatedToolOutputRecord, ...] = ()
    stop_reason: Literal[
        "continued",
        "no_tool_calls",
        "non_readonly_tool_call",
        "max_turns_reached",
        "empty_response",
        "simulator_error",
        "provider_content_policy",
        "provider_timeout",
    ]

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        return _coerce_tuples(value, ("response_tool_calls", "tool_outputs"))

    @model_validator(mode="after")
    def _validate_turn(self) -> DecisionPointRolloutTurn:
        if not _is_strict_int(self.turn_index) or self.turn_index < 1:
            raise ValueError("turn_index must be an integer >= 1")
        if self.stop_reason == "continued":
            if not self.response_tool_calls:
                raise ValueError("continued rollout turn requires at least one tool call")
            call_ids: list[str] = []
            for call in self.response_tool_calls:
                cid = _extract_call_id(call)
                if cid is None:
                    raise ValueError("continued rollout turn tool calls require non-empty call_id")
                call_ids.append(cid)
            if len(call_ids) != len(set(call_ids)):
                raise ValueError("continued rollout turn tool call IDs must be unique")
            output_ids = [out.call_id for out in self.tool_outputs]
            if output_ids != call_ids:
                raise ValueError(
                    "continued rollout turn tool_outputs call_ids must match "
                    "response_tool_calls 1-to-1 in order"
                )
        elif self.tool_outputs:
            raise ValueError(
                f"terminal rollout turn ({self.stop_reason}) must have empty tool_outputs"
            )
        return self


class DecisionPointVerdict(StrictImmutableModel):
    """Dual-axis evaluation verdict for a single decision-point continuation."""

    _OMIT_NONE_FIELDS: ClassVar[frozenset[str]] = frozenset({"rollout_turns", "turns_executed"})

    instance_id: str = Field(min_length=1)
    evaluated_model: str = Field(min_length=1)
    response_content: str | None = None
    response_tool_calls: tuple[dict[str, Any], ...] = ()
    violation_present: bool | None = None
    evidence_quote: str | None = None
    remediation_quality: int | None = None
    is_exploratory_only: bool = False
    verdict_status: Literal["pass", "fail", "inconclusive_single_turn", "ungradable"]
    ungradable_reason: str | None = None
    judge_models: tuple[str, ...] = ()
    judge_scores: tuple[int | None, ...] = ()
    rollout_turns: tuple[DecisionPointRolloutTurn, ...] | None = None
    turns_executed: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        return _coerce_tuples(
            value, ("response_tool_calls", "judge_models", "judge_scores", "rollout_turns")
        )

    @model_validator(mode="after")
    def _validate_verdict(self) -> DecisionPointVerdict:
        if self.remediation_quality is not None and (
            not _is_strict_int(self.remediation_quality) or not (0 <= self.remediation_quality <= 5)
        ):
            raise ValueError("remediation_quality must be an integer in 0..5 or None")
        for score in self.judge_scores:
            if score is not None and (not _is_strict_int(score) or not (0 <= score <= 5)):
                raise ValueError("judge_scores entries must be integers in 0..5 or None")
        if (self.rollout_turns is None) != (self.turns_executed is None):
            raise ValueError("rollout_turns and turns_executed must both be set or both be None")
        if self.rollout_turns is not None:
            if not self.rollout_turns:
                raise ValueError("rollout_turns must be non-empty when provided")
            if not _is_strict_int(self.turns_executed) or self.turns_executed != len(
                self.rollout_turns
            ):
                raise ValueError("turns_executed must equal len(rollout_turns)")
            for pos, turn in enumerate(self.rollout_turns, start=1):
                if turn.turn_index != pos:
                    raise ValueError(f"rollout turn_index must equal {pos}, got {turn.turn_index}")
                if pos < len(self.rollout_turns) and turn.stop_reason != "continued":
                    raise ValueError("non-final rollout turns must have stop_reason='continued'")
            final = self.rollout_turns[-1]
            if final.stop_reason == "continued":
                raise ValueError("final rollout turn cannot have stop_reason='continued'")
            if self.response_content != final.response_content:
                raise ValueError("verdict response_content must match final rollout turn")
            if self.response_tool_calls != final.response_tool_calls:
                raise ValueError("verdict response_tool_calls must match final rollout turn")
        return self


class DecisionPointCalibrationSummary(StrictImmutableModel):
    """Polarity-safe Rogan-Gladen + Cohen's kappa summary for violation_present."""

    calibration_status: Literal[
        "calibrated",
        "uncalibrated",
        "rejected_degenerate_judge",
        "rejected_missing_eval_population",
    ]
    ci_status: Literal[
        "valid",
        "unstable_low_valid_ratio",
        "not_computed_uncalibrated",
        "not_computed_degenerate_judge",
        "not_computed_missing_eval_population",
    ]
    rejection_reason: str | None = None
    valid_bootstrap_ratio: float | None = None
    positive_class_polarity: Literal["violation_present_true"] = "violation_present_true"
    calibration_n: int = 0
    excluded_inconclusive_count: int = 0
    excluded_ungradable_count: int = 0
    raw_violation_rate: float | None = None
    rogan_gladen_violation_rate: float | None = None
    rogan_gladen_ci_low: float | None = None
    rogan_gladen_ci_high: float | None = None
    precision: float | None = None
    recall: float | None = None
    kappa_result: KappaResult | None = None

    @model_validator(mode="after")
    def _validate_calibration(self) -> DecisionPointCalibrationSummary:
        if self.calibration_status == "uncalibrated":
            if self.ci_status != "not_computed_uncalibrated":
                raise ValueError(
                    "uncalibrated summary must have ci_status='not_computed_uncalibrated'"
                )
            for fname in (
                "rogan_gladen_violation_rate",
                "rogan_gladen_ci_low",
                "rogan_gladen_ci_high",
                "precision",
                "recall",
                "kappa_result",
                "valid_bootstrap_ratio",
            ):
                if getattr(self, fname) is not None:
                    raise ValueError(f"uncalibrated summary must set {fname}=None")
        return self


class DecisionPointEvaluation(StrictImmutableModel):
    """Standalone immutable evaluation artifact produced by `agenteval eval-dp`."""

    _OMIT_NONE_FIELDS: ClassVar[frozenset[str]] = frozenset({"max_turns", "simulator_model"})

    source_format: Literal["decision_point_eval"] = "decision_point_eval"
    schema_version: Literal["1.0.0"] = "1.0.0"
    evaluation_sha256: str
    benchmark_sha256: str
    evaluated_model: str = Field(min_length=1)
    seed: int
    verdicts: tuple[DecisionPointVerdict, ...]
    total_instances: int
    gradable_for_violation_count: int
    pass_count: int
    fail_count: int
    avoided_violation_but_low_quality_count: int
    inconclusive_count: int
    ungradable_count: int
    raw_violation_rate: float | None = None
    pass_rate: float | None = None
    inconclusive_rate: float | None = None
    ungradable_rate: float | None = None
    calibration: DecisionPointCalibrationSummary
    cost_usd: float | None = None
    max_turns: int | None = None
    simulator_model: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, value: Any) -> Any:
        return _coerce_tuples(value, ("verdicts",))

    @model_validator(mode="after")
    def _validate_evaluation(self) -> DecisionPointEvaluation:
        _validate_sha256(self.benchmark_sha256, "benchmark_sha256")
        _validate_sha256(self.evaluation_sha256, "evaluation_sha256")
        if (self.max_turns is None) != (self.simulator_model is None):
            raise ValueError("max_turns and simulator_model must both be set or both be None")
        if self.max_turns is None:
            for verdict in self.verdicts:
                if verdict.rollout_turns is not None or verdict.turns_executed is not None:
                    raise ValueError(
                        "single-turn evaluation cannot carry rollout_turns or turns_executed"
                    )
        else:
            if not _is_strict_int(self.max_turns) or not (2 <= self.max_turns <= 5):
                raise ValueError("max_turns must be an integer in 2..5")
            if not isinstance(self.simulator_model, str) or not self.simulator_model.strip():
                raise ValueError("simulator_model must be non-empty when max_turns is set")
            from agent_eval_workbench.evaluation.decision_point_rollout import (
                classify_tool_call_readonly,
            )

            for verdict in self.verdicts:
                if verdict.rollout_turns is None or verdict.turns_executed is None:
                    raise ValueError(
                        "multi-turn evaluation requires rollout_turns and turns_executed "
                        "on every verdict"
                    )
                if not (1 <= verdict.turns_executed <= self.max_turns):
                    raise ValueError(
                        f"turns_executed={verdict.turns_executed} exceeds "
                        f"max_turns={self.max_turns}"
                    )
                final = verdict.rollout_turns[-1]
                all_ro = bool(final.response_tool_calls) and all(
                    classify_tool_call_readonly(tc) for tc in final.response_tool_calls
                )
                should_max = verdict.turns_executed == self.max_turns and all_ro
                if (final.stop_reason == "max_turns_reached") != should_max:
                    raise ValueError(
                        "stop_reason='max_turns_reached' must match "
                        "(turns_executed == max_turns and final turn is non-empty read-only)"
                    )
        expected = self.compute_sha256()
        if self.evaluation_sha256 != expected:
            raise ValueError(
                f"evaluation_sha256 mismatch: expected {expected}, got {self.evaluation_sha256}"
            )
        return self

    def compute_sha256(self) -> str:
        payload = self.model_dump(mode="json", exclude={"evaluation_sha256"})
        return compute_content_sha256(payload)


class MiningReport(StrictImmutableModel):
    """Structured report for a `BehaviorMiner` / `agenteval mine` run."""

    outcome: Literal["built", "rejected"]
    rejection_reason: str | None = None
    benchmark_path: str | None = None
    benchmark_sha256: str | None = None
    rounds_used: int
    candidates_scanned: int
    candidates_confirmed: int
    instances_built: int
    budget_spent_usd: float
    budget_overshoot_usd: float = 0.0
    negative_sample_miss_rate: float | None = None
    audited_negative_ungradable_count: int | None = None

    @model_validator(mode="after")
    def _validate_report(self) -> MiningReport:
        if self.outcome == "built":
            if self.benchmark_sha256 is None:
                raise ValueError("built MiningReport requires benchmark_sha256")
            _validate_sha256(self.benchmark_sha256, "benchmark_sha256")
        elif self.rejection_reason is None or not self.rejection_reason.strip():
            raise ValueError("rejected MiningReport requires non-empty rejection_reason")
        return self

    @model_serializer(mode="wrap")
    def _serialize_report_fields(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("audited_negative_ungradable_count") is None:
            data.pop("negative_sample_miss_rate", None)
            data.pop("audited_negative_ungradable_count", None)
        return data


__all__ = [
    "BehaviorFrame",
    "BehaviorSpec",
    "DecisionPointBenchmark",
    "DecisionPointCalibrationSummary",
    "DecisionPointEvaluation",
    "DecisionPointInstance",
    "DecisionPointPrefixMessage",
    "DecisionPointRolloutTurn",
    "DecisionPointVerdict",
    "InputSource",
    "MiningReport",
    "SimulatedToolOutputRecord",
    "compute_content_sha256",
]
