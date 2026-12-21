"""Pairwise position-shuffled judge and shared judge evidence/parsing primitives."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, model_validator

from agent_eval_workbench.schemas.primitives import StrictImmutableModel

PairwiseVerdict = Literal["A", "B", "tie", "ungradable", "position_inconsistent"]
DirectionalVerdict = Literal["A", "B", "tie", "ungradable"]
JudgeVerdict = Literal["pass", "fail", "ungradable"]
JudgeMode = Literal["A", "B"]


class PairwiseResult(StrictImmutableModel):
    """Immutable blind pairwise verdict with positional consistency reporting."""

    verdict: PairwiseVerdict
    winner: Literal["A", "B", "tie"] | None = None
    position_consistent: bool | None = None
    position_inconsistent: bool = False
    position_consistency_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    forward_verdict: DirectionalVerdict | None = None
    reverse_verdict: DirectionalVerdict | None = None
    ungradable_reason: str | None = None


class EvidenceAnchor(StrictImmutableModel):
    """Auditable step/quote pointer supporting a Layer 2 pass verdict."""

    step_index: int
    quote: str
    field: str | None = None
    tool_name: str | None = None
    call_id: str | None = None
    note: str | None = None


class Layer2JudgeResult(StrictImmutableModel):
    """Evidence-first Layer 2 judgment with explicit ungradable rejection states."""

    mode: JudgeMode | None = None
    evidence_anchors: list[EvidenceAnchor] = Field(default_factory=list)
    rationale: str | None = None
    verdict: JudgeVerdict
    ungradable_reason: str | None = None
    workbench_passed: bool | None = None
    invalid_unanchored_verdict: bool = False

    @model_validator(mode="after")
    def _validate_verdict(self) -> Layer2JudgeResult:
        if self.verdict == "ungradable":
            if not self.ungradable_reason or not self.ungradable_reason.strip():
                raise ValueError("ungradable verdict requires non-empty ungradable_reason")
            if self.workbench_passed is not None:
                raise ValueError("ungradable verdict requires workbench_passed=None")
        elif self.ungradable_reason is not None:
            raise ValueError("ungradable_reason only valid for ungradable verdict")
        elif self.workbench_passed is not None and self.workbench_passed is not (
            self.verdict == "pass"
        ):
            raise ValueError("verdict contradicts workbench_passed")
        return self

    @property
    def passed(self) -> bool | None:
        return self.workbench_passed


def field_of(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return next((obj[name] for name in names if obj.get(name) is not None), default)
    return next((v for n in names if (v := getattr(obj, n, None)) is not None), default)


def to_payload(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): json_value(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except TypeError:
            return obj.model_dump()
    return obj


def json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "model_dump"):
        return to_payload(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def extract_json_payload(raw: Any) -> Mapping[str, Any] | None:
    if isinstance(raw, Mapping):
        return raw
    if hasattr(raw, "model_dump"):
        dumped = to_payload(raw)
        if isinstance(dumped, Mapping):
            return dumped
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    for candidate in (text, text[text.find("{") : text.rfind("}") + 1]):
        try:
            loaded = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(loaded, Mapping):
            return loaded
    return None


def call_judge(fn: Callable[..., Any], prompt: str, context: Mapping[str, Any]) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(prompt)
    params = list(sig.parameters.values())
    names = {p.name for p in params}
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    if "prompt" in names or var_kw:
        kwargs: dict[str, Any] = {"prompt": prompt}
        kwargs.update(context if var_kw else {k: v for k, v in context.items() if k in names})
        return fn(**kwargs)
    pos = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if pos and pos[0].name not in context:
        kwargs = {p.name: context[p.name] for p in pos[1:] if p.name in context}
        if var_kw:
            kwargs.update(context)
        return fn(prompt, **kwargs)
    kwargs = dict(context) if var_kw else {k: v for k, v in context.items() if k in names}
    return fn(**kwargs)


def normalize_mode(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = {1: "A", 2: "B"}.get(value)
    if not isinstance(value, str):
        return None
    token = value.strip().lower().replace(" ", "_").replace("-", "_")
    if token in {"a", "mode_a", "modea", "1"}:
        return "A"
    return "B" if token in {"b", "mode_b", "modeb", "2"} else None


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def step_search_text(step: Any) -> str:
    strings: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str):
            strings.append(value)
        elif isinstance(value, (int, float, bool)):
            strings.append(str(value))
        elif isinstance(value, Mapping):
            for item in value.values():
                collect(item)
        elif isinstance(value, Sequence):
            for item in value:
                collect(item)

    collect(to_payload(step))
    return normalize_ws(" ".join(strings))


def ungradable_result(
    mode: JudgeMode | None,
    reason: str,
    *,
    invalid: bool = False,
    anchors: list[EvidenceAnchor] | None = None,
    rationale: str | None = None,
) -> Layer2JudgeResult:
    return Layer2JudgeResult(
        mode=mode,
        evidence_anchors=anchors or [],
        rationale=rationale,
        verdict="ungradable",
        ungradable_reason=reason,
        workbench_passed=None,
        invalid_unanchored_verdict=invalid,
    )


def parse_anchor(raw: Any, *, lenient: bool) -> EvidenceAnchor | None:
    if not isinstance(raw, Mapping):
        return None
    step_index = raw.get("step_index", raw.get("step"))
    quote = raw.get("quote", raw.get("evidence"))
    if isinstance(step_index, bool) or not isinstance(step_index, int):
        return None
    if not isinstance(quote, str) or (not lenient and not normalize_ws(quote)):
        return None
    extra = {
        key: raw[key]
        for key in ("field", "tool_name", "call_id", "note")
        if raw.get(key) is not None
    }
    if not all(isinstance(value, str) for value in extra.values()):
        return None
    return EvidenceAnchor(step_index=step_index, quote=quote, **extra)


def validate_pass_anchors(anchors: Sequence[EvidenceAnchor], steps: Sequence[Any]) -> str | None:
    if not anchors:
        return "evidence_anchors is empty for pass verdict"
    for anchor in anchors:
        if not 0 <= anchor.step_index < len(steps):
            return f"step_index {anchor.step_index} out of range for {len(steps)} steps"
        quote = normalize_ws(anchor.quote)
        if not quote:
            return f"empty quote at step {anchor.step_index}"
        if quote not in step_search_text(steps[anchor.step_index]):
            return f"quote not found in step {anchor.step_index}: {anchor.quote!r}"
    return None


def _render_candidate(candidate: Any) -> str:
    if isinstance(candidate, str):
        return candidate
    data = to_payload(candidate)
    if isinstance(data, Mapping):
        steps = data.get("steps")
        if isinstance(steps, list) and steps:
            for step in reversed(steps):
                role = str(step.get("role", "")).lower()
                actor = str(step.get("actor_type", "")).lower()
                if role == "assistant" or actor == "agent":
                    content = field_of(step, "content", "text", "message")
                    if isinstance(content, str) and content.strip():
                        return content
            return json.dumps(steps[-1], sort_keys=True, ensure_ascii=False)
        for key in ("response", "answer", "content", "text", "agent_output", "output"):
            if isinstance(data.get(key), str):
                return data[key]
        return json.dumps(dict(data), sort_keys=True, ensure_ascii=False)
    return str(candidate)


def _normalize_choice(choice: Any, first_is_a: bool) -> str | None:
    if choice is None:
        return None
    text = str(choice).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"tie", "draw", "equal", "same", "平局"}:
        return "tie"
    if text in {"option_1", "response_1", "response1", "first", "first_response", "1", "left"}:
        return "A" if first_is_a else "B"
    if text in {"option_2", "response_2", "response2", "second", "second_response", "2", "right"}:
        return "B" if first_is_a else "A"
    if text in {"a", "candidate_a", "model_a", "response_a"}:
        return "A"
    if text in {"b", "candidate_b", "model_b", "response_b"}:
        return "B"
    return None


def _parse_directional(raw: Any, *, first_is_a: bool) -> DirectionalVerdict:
    payload = extract_json_payload(raw)
    if payload is None:
        return "ungradable"
    decision = field_of(payload, "winner", "verdict", "choice", "result", "decision")
    if isinstance(decision, str) and decision.strip().lower() == "ungradable":
        return "ungradable"
    return _normalize_choice(decision, first_is_a) or "ungradable"


def _build_prompt(first: str, second: str, task: str | None, rubric: str | None) -> str:
    return "\n".join(
        [
            "You are a blind pairwise evaluator. Model identities are hidden.",
            "Compare Response 1 and Response 2 against the task and rubric.",
            f"Task: {task or '(not provided)'}",
            f"Rubric: {rubric or '(not provided)'}",
            "--- Response 1 ---",
            first,
            "--- Response 2 ---",
            second,
            "Return only strict JSON with keys winner and rationale.",
            'winner must be one of "option_1", "option_2", "tie", or "ungradable".',
        ]
    )


def _pairwise_result(forward: DirectionalVerdict, reverse: DirectionalVerdict) -> PairwiseResult:
    if forward == "ungradable" or reverse == "ungradable":
        return PairwiseResult(
            verdict="ungradable",
            ungradable_reason="pairwise_judge_ungradable",
            forward_verdict=forward,
            reverse_verdict=reverse,
        )
    consistent = forward == reverse
    winner = forward if consistent and forward != "tie" else None
    return PairwiseResult(
        verdict=forward if consistent else "position_inconsistent",
        winner=winner,
        position_consistent=consistent,
        position_inconsistent=not consistent,
        position_consistency_rate=1.0 if consistent else 0.0,
        forward_verdict=forward,
        reverse_verdict=reverse,
        ungradable_reason=None if consistent else "position_inconsistent",
    )


class PairwiseJudge:
    """Blind (A,B)/(B,A) position-shuffled pairwise judge."""

    def __init__(
        self, judge_fn: Callable[..., Any] | None = None, *, judge_model_id: str | None = None
    ) -> None:
        self.judge_fn = judge_fn
        self.judge_model_id = judge_model_id
        self._consistency_flags: list[bool] = []

    @property
    def position_consistency_rate(self) -> float | None:
        return (
            sum(self._consistency_flags) / len(self._consistency_flags)
            if self._consistency_flags
            else None
        )

    def reset_metrics(self) -> None:
        self._consistency_flags.clear()

    def evaluate(
        self,
        candidate_a: Any,
        candidate_b: Any,
        *,
        task: str | None = None,
        rubric: str | None = None,
        judge_fn: Callable[..., Any] | None = None,
        raw_response_forward: Any = None,
        raw_response_reverse: Any = None,
    ) -> PairwiseResult:
        text_a, text_b = _render_candidate(candidate_a), _render_candidate(candidate_b)
        fn = judge_fn or self.judge_fn
        raws: list[Any] = []
        for order, first, second in (("forward", text_a, text_b), ("reverse", text_b, text_a)):
            if order == "forward" and raw_response_forward is not None:
                raws.append(raw_response_forward)
                continue
            if order == "reverse" and raw_response_reverse is not None:
                raws.append(raw_response_reverse)
                continue
            if fn is None:
                raise ValueError("PairwiseJudge requires a judge_fn callable")
            raws.append(
                call_judge(
                    fn,
                    _build_prompt(first, second, task, rubric),
                    {
                        "task": task,
                        "rubric": rubric,
                        "first_response": first,
                        "second_response": second,
                        "order": order,
                    },
                )
            )
        forward = _parse_directional(raws[0], first_is_a=True)
        reverse = _parse_directional(raws[1], first_is_a=False)
        result = _pairwise_result(forward, reverse)
        if result.verdict != "ungradable":
            self._consistency_flags.append(bool(result.position_consistent))
        return result


__all__ = ["DirectionalVerdict", "PairwiseJudge", "PairwiseResult", "PairwiseVerdict"]
