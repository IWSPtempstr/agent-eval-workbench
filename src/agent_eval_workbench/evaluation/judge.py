"""Three-layer hybrid adjudication: deterministic env-diff gate plus evidence judge."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import Field

from agent_eval_workbench.datasets.tau2 import Tau2Task
from agent_eval_workbench.datasets.tau2_reward import BenchmarkRewardPolicy
from agent_eval_workbench.evaluation import pairwise as _pw
from agent_eval_workbench.evaluation.milestone_dag import MilestoneDAGEvaluator
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.schemas.results import EvaluationResult

EvidenceAnchor, JudgeMode = _pw.EvidenceAnchor, _pw.JudgeMode
JudgeVerdict, Layer2JudgeResult = _pw.JudgeVerdict, _pw.Layer2JudgeResult
PairwiseJudge, PairwiseResult = _pw.PairwiseJudge, _pw.PairwiseResult
field_of, to_payload, json_value = _pw.field_of, _pw.to_payload, _pw.json_value


class Layer1GateResult(StrictImmutableModel):
    """Deterministic Layer 1 outcome derived without mutating TrajectoryIR."""

    layer1_passed: bool | None
    benchmark_passed: bool | None
    terminal_state_diff: Any = None
    milestone_dag_passed: bool | None = None
    progress_score: float | None = None
    efficiency_score: float | None = None
    guardrail_violated: bool | None = None
    benchmark_component_results: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


def _steps_of(trajectory: Any) -> list[Any]:
    steps = field_of(trajectory, "steps")
    seq = isinstance(steps, Sequence) and not isinstance(steps, (str, bytes))
    return list(steps) if seq else []


def _trace_id_of(trajectory: Any) -> str | None:
    value = field_of(trajectory, "trace_id")
    return value if isinstance(value, str) and value else None  # noqa: E501


def _agent_output_of(trajectory: Any) -> str | None:
    for step in reversed(_steps_of(trajectory)):
        if field_of(step, "role") == "assistant" or field_of(step, "actor_type") == "agent":
            content = field_of(step, "content")
            if isinstance(content, str):
                return content
    return None


def _tool_calls_of(trajectory: Any) -> list[Any]:
    calls: list[Any] = []
    for step in _steps_of(trajectory):
        step_calls = field_of(step, "tool_calls", default=[])
        if step_calls and not isinstance(step_calls, (str, bytes, Mapping)):
            calls.extend(step_calls)
    return calls


def _has_tool_records(steps: Sequence[Any]) -> bool:
    for step in steps:
        data = step if isinstance(step, Mapping) else to_payload(step)
        if isinstance(data, Mapping) and any(
            data.get(k) for k in ("tool_calls", "tool_outputs", "tool_logs", "tool_output")
        ):
            return True
    return False


class Layer1EnvDiffGate:
    """Deterministic world-state gate wrapping benchmark rewards and milestone DAG."""

    def __init__(self, benchmark_policy=None, milestone_evaluator=None):
        self.benchmark_policy = benchmark_policy or BenchmarkRewardPolicy()
        self.milestone_evaluator = milestone_evaluator

    def evaluate(
        self,
        task: Tau2Task,
        *,
        trajectory: Any = None,
        env: Any = None,
        actual_state: Mapping[str, Any] | None = None,
        initial_state: Mapping[str, Any] | None = None,
        agent_output: str | None = None,
        tool_calls: Sequence[Any] | None = None,
        milestone_spec: Any = None,
        events: Any = None,
    ) -> Layer1GateResult:
        if agent_output is None and trajectory is not None:
            agent_output = _agent_output_of(trajectory)
        if tool_calls is None and trajectory is not None:
            tool_calls = _tool_calls_of(trajectory) or None
        reward_kwargs = dict(
            env=env,
            actual_state=actual_state,
            initial_state=initial_state,
            agent_output=agent_output,
            tool_calls=tool_calls,
        )
        reward = self.benchmark_policy.evaluate(task, **reward_kwargs)
        milestone = None
        if milestone_spec is not None or self.milestone_evaluator is not None:
            evaluator = (
                MilestoneDAGEvaluator(milestone_spec)
                if milestone_spec is not None
                else self.milestone_evaluator
            )
            assert evaluator is not None
            payload = events if events is not None else trajectory
            milestone = evaluator.evaluate(evaluator.spec, payload or tool_calls or [])
        benchmark_passed = reward.benchmark_passed
        milestone_passed = None if milestone is None else milestone.milestone_dag_passed
        guardrail_violated = None if milestone is None else milestone.guardrail_violated
        if guardrail_violated or milestone_passed is False or benchmark_passed is False:
            layer1_passed: bool | None = False
        elif benchmark_passed is True and milestone_passed in (None, True):
            layer1_passed = True
        else:
            layer1_passed = None
        reason = None
        if layer1_passed is None:
            bad = [
                f"{name}: {c.get('reason', 'not gradable')}"
                for name, c in sorted(reward.component_results.items())
                if isinstance(c, Mapping) and not isinstance(c.get("passed"), bool)
            ]
            reason = "layer1 ungradable: " + ("; ".join(bad) if bad else "benchmark reward is None")
        elif layer1_passed is False:
            reason = (
                "layer1 failed: guardrail violated"
                if guardrail_violated
                else "layer1 failed: milestone DAG unsatisfied"
                if milestone_passed is False
                else "layer1 failed: terminal state diff does not match reference"
            )
        return Layer1GateResult(
            layer1_passed=layer1_passed,
            benchmark_passed=benchmark_passed,
            terminal_state_diff=reward.state_diff,
            milestone_dag_passed=milestone_passed,
            progress_score=None if milestone is None else milestone.progress_score,
            efficiency_score=None if milestone is None else milestone.efficiency_score,
            guardrail_violated=guardrail_violated,
            benchmark_component_results=dict(reward.component_results),
            reason=reason,
        )


class Layer2EvidenceJudge:
    """Evidence-first Mode A/B judge with code-level quote anchoring validation."""

    def __init__(self, judge_fn=None, *, judge_model_id=None, rubric=None, default_mode="A"):
        normalized = _pw.normalize_mode(default_mode)
        if normalized is None:
            raise ValueError(f"unsupported judge mode: {default_mode!r}")
        self.judge_fn, self.judge_model_id, self.rubric = judge_fn, judge_model_id, rubric
        self.default_mode: JudgeMode = normalized  # type: ignore[assignment]

    def _prompt(self, mode, steps, rubric, task, user_query, tool_logs) -> str:
        mode_desc = (
            "Mode A: tools returned business data; answer must be grounded in that data."
            if mode == "A"
            else "Mode B: a tool explicitly returned empty; honest fallback is pass, "
            "fabricating a policy/rule or data is fail."
        )
        rendered = [{"index": i, "step": to_payload(s)} for i, s in enumerate(steps)]
        return (
            f"You are an evidence-first evaluation judge. {mode_desc}\n"
            f"Task: {task or '(not provided)'} | User query: {user_query or '(none)'}\n"
            f"Rubric: {rubric or '(not provided)'}\n"
            f"Steps JSON: {canonical_json(rendered)}\n"
            f"Tool logs: {canonical_json(json_value(tool_logs) if tool_logs else [])}\n"
            "Return strict JSON keys: mode, evidence_anchors, rationale, verdict.\n"
            '{"mode":"A","evidence_anchors":[{"step_index":0,"quote":"text"}],'
            '"rationale":"...","verdict":"pass|fail|ungradable"}\n'
            "Every pass verdict needs non-empty evidence_anchors with verbatim quote."
        )

    def evaluate(
        self,
        steps: Sequence[Any] | None = None,
        *,
        trajectory: Any = None,
        task: Any = None,
        user_query: str | None = None,
        rubric: str | None = None,
        mode: JudgeMode | str | None = None,
        judge_fn: Callable[..., Any] | None = None,
        raw_response: Any = None,
        tool_logs: Any = None,
    ) -> Layer2JudgeResult:
        judge_mode = self.default_mode if mode is None else _pw.normalize_mode(mode)
        if judge_mode is None:
            raise ValueError(f"unsupported judge mode: {mode!r}")
        if steps is None and trajectory is not None:
            steps = _steps_of(trajectory)
        if not steps or isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            return _pw.ungradable_result(judge_mode, "missing_tool_logs")
        steps = list(steps)
        if (tool_logs is not None and len(tool_logs) == 0) or (
            not tool_logs and not _has_tool_records(steps)
        ):
            return _pw.ungradable_result(judge_mode, "missing_tool_logs")
        effective_rubric = rubric if rubric is not None else self.rubric
        task_text = task if isinstance(task, str) else field_of(task, "user_instructions")
        if user_query is None and isinstance(task_text, str):
            user_query = task_text
        if raw_response is None:
            fn = judge_fn or self.judge_fn
            if fn is None:
                raise ValueError("Layer2EvidenceJudge requires a judge_fn callable")
            prompt = self._prompt(
                judge_mode, steps, effective_rubric or "", task_text, user_query, tool_logs
            )
            context = dict(
                steps=steps,
                trajectory=trajectory,
                task=task,
                user_query=user_query,
                rubric=effective_rubric,
                mode=judge_mode,
                tool_logs=tool_logs,
            )
            raw_response = _pw.call_judge(fn, prompt, context)
        payload = _pw.extract_json_payload(raw_response)
        if payload is None:
            return _pw.ungradable_result(judge_mode, "judge_parse_error")
        raw_mode = payload.get("mode")
        response_mode = judge_mode if raw_mode is None else _pw.normalize_mode(raw_mode)
        verdict = payload.get("verdict")
        if response_mode is None or verdict not in ("pass", "fail", "ungradable"):
            return _pw.ungradable_result(judge_mode, "judge_parse_error")
        rationale = field_of(payload, "rationale", "reason")
        rationale_text = rationale if isinstance(rationale, str) else None
        raw_anchors = payload.get("evidence_anchors") or []
        if not isinstance(raw_anchors, Sequence) or isinstance(raw_anchors, (str, bytes)):
            return _pw.ungradable_result(response_mode, "judge_parse_error")
        if verdict == "ungradable":
            reason = field_of(payload, "ungradable_reason")
            text = reason.strip() if isinstance(reason, str) and reason.strip() else None
            return _pw.ungradable_result(
                response_mode, text or "judge_marked_ungradable", rationale=rationale_text
            )
        anchors: list[EvidenceAnchor] = []
        malformed = False
        for raw in raw_anchors:
            anchor = _pw.parse_anchor(raw, lenient=verdict != "pass")
            if anchor is None:
                if verdict == "pass":
                    malformed = True
                    break
                continue
            anchors.append(anchor)
        if verdict == "pass":
            error = (
                "malformed evidence_anchors entry"
                if malformed
                else _pw.validate_pass_anchors(anchors, steps)
            )
            if error is not None:
                return _pw.ungradable_result(
                    response_mode,
                    f"invalid_unanchored_verdict: {error}",
                    invalid=True,
                    rationale=rationale_text,
                )
        return Layer2JudgeResult(
            mode=response_mode,
            evidence_anchors=anchors,
            rationale=rationale_text,
            verdict=verdict,
            workbench_passed=verdict == "pass",
        )

    def judge(self, *args: Any, **kwargs: Any) -> Layer2JudgeResult:
        return self.evaluate(*args, **kwargs)


class HybridJudgeEvaluator:
    """Orchestrates Layer 1 deterministic gating and conditional Layer 2 semantics."""

    evaluator_version = "hybrid-judge/1.0.0"

    def __init__(
        self, layer1_gate=None, layer2_judge=None, *, evaluator_version=None, judge_model_id=None
    ) -> None:
        self.layer1_gate = layer1_gate or Layer1EnvDiffGate()
        self.layer2_judge = layer2_judge
        self.evaluator_version = evaluator_version or type(self).evaluator_version
        self.judge_model_id = (
            judge_model_id
            if judge_model_id is not None
            else (None if layer2_judge is None else layer2_judge.judge_model_id)
        )

    def evaluate(
        self,
        task: Tau2Task,
        trajectory: Any = None,
        *,
        rubric: str | None = None,
        source_trace_id: str | None = None,
        layer1_result: Layer1GateResult | None = None,
        env: Any = None,
        actual_state: Mapping[str, Any] | None = None,
        initial_state: Mapping[str, Any] | None = None,
        agent_output: str | None = None,
        tool_calls: Sequence[Any] | None = None,
        milestone_spec: Any = None,
        events: Any = None,
        mode: JudgeMode | str | None = None,
        tool_logs: Any = None,
    ) -> EvaluationResult:
        trace_id = source_trace_id or _trace_id_of(trajectory)
        if not trace_id:
            raise ValueError("trajectory with trace_id or source_trace_id is required")
        layer1 = layer1_result or self.layer1_gate.evaluate(
            task,
            trajectory=trajectory,
            env=env,
            actual_state=actual_state,
            initial_state=initial_state,
            agent_output=agent_output,
            tool_calls=tool_calls,
            milestone_spec=milestone_spec,
            events=events,
        )
        base: dict[str, Any] = {
            "source_trace_id": trace_id,
            "evaluator_version": self.evaluator_version,
            "judge_model_id": self.judge_model_id,
            "benchmark_passed": layer1.benchmark_passed,
            "terminal_state_diff": layer1.terminal_state_diff,
            "milestone_dag_passed": layer1.milestone_dag_passed,
            "progress_score": layer1.progress_score,
            "efficiency_score": layer1.efficiency_score,
            "guardrail_violated": layer1.guardrail_violated,
            "layer1_passed": layer1.layer1_passed,
            "benchmark_reward": (
                None
                if layer1.benchmark_passed is None
                else (1.0 if layer1.benchmark_passed else 0.0)
            ),
        }
        if layer1.layer1_passed is None:
            base.update(
                verdict="ungradable",
                ungradable_reason=layer1.reason or "layer1_ungradable",
                reason=layer1.reason,
            )
            return EvaluationResult(**base)
        if layer1.layer1_passed is False:
            source = "benchmark_passed" if layer1.benchmark_passed is False else "workbench_passed"
            base.update(
                verdict="fail",
                workbench_passed=False,
                score_label_source=source,
                reason=layer1.reason or "layer1_failed",
            )
            return EvaluationResult(**base)
        if not rubric or self.layer2_judge is None:
            base.update(
                verdict="pass",
                workbench_passed=True,
                score_label_source="benchmark_passed",
                reason=layer1.reason or "layer1_passed_no_semantic_rubric",
            )
            return EvaluationResult(**base)
        layer2 = self.layer2_judge.evaluate(
            trajectory=trajectory, task=task, rubric=rubric, mode=mode, tool_logs=tool_logs
        )
        rubric_results = [layer2.model_dump(mode="json")]
        if layer2.verdict == "ungradable":
            base.update(
                verdict="ungradable",
                ungradable_reason=layer2.ungradable_reason or "layer2_ungradable",
                invalid_unanchored_verdict=layer2.invalid_unanchored_verdict,
                rubric_results=rubric_results,
                reason=layer2.rationale or layer2.ungradable_reason,
            )
            return EvaluationResult(**base)
        passed = layer2.verdict == "pass"
        base.update(
            verdict="pass" if passed else "fail",
            workbench_passed=passed,
            score_label_source="workbench_passed",
            layer2_passed=passed,
            overall_semantic_pass=passed,
            invalid_unanchored_verdict=layer2.invalid_unanchored_verdict,
            rubric_results=rubric_results,
            reason=layer2.rationale or layer1.reason,
        )
        return EvaluationResult(**base)
