"""Pairwise position-shuffled judge and shared judge evidence/parsing primitives."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from agent_eval_workbench.evaluation.evidence import (
    EvidenceAnchor,
    JudgeMode,
    JudgeVerdict,
    Layer2JudgeResult,
    field_of,
    json_value,  # noqa: F401 - compatibility re-export for judge.py callers
    normalize_mode,
    normalize_ws,  # noqa: F401 - compatibility re-export
    parse_anchor,
    step_search_text,  # noqa: F401 - compatibility re-export
    to_payload,
    ungradable_result,
    validate_pass_anchors,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel

PairwiseVerdict = Literal["A", "B", "tie", "ungradable", "position_inconsistent"]
DirectionalVerdict = Literal["A", "B", "tie", "ungradable"]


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


__all__ = [
    "DirectionalVerdict",
    "EvidenceAnchor",
    "JudgeMode",
    "JudgeVerdict",
    "Layer2JudgeResult",
    "PairwiseJudge",
    "PairwiseResult",
    "PairwiseVerdict",
    "parse_layer2_verdict",
]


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


def _parse_anchor_list(
    raw_anchors: Any, verdict: str, steps: Sequence[Any]
) -> tuple[list[EvidenceAnchor] | None, str | None]:
    if not isinstance(raw_anchors, Sequence) or isinstance(raw_anchors, (str, bytes)):
        return None, "judge_parse_error"
    anchors: list[EvidenceAnchor] = []
    for raw in raw_anchors:
        anchor = parse_anchor(raw, lenient=verdict != "pass")
        if anchor is None:
            if verdict == "pass":
                return None, "invalid_unanchored_verdict: malformed evidence_anchors entry"
            continue
        anchors.append(anchor)
    if verdict == "pass":
        error = validate_pass_anchors(anchors, steps)
        if error is not None:
            return None, f"invalid_unanchored_verdict: {error}"
    return anchors, None


def _mode_error(raw_mode: Any, judge_mode: str) -> str | None:
    if raw_mode is None:
        return None
    mode = normalize_mode(raw_mode)
    if mode is None:
        return "judge_parse_error"
    return None if mode == judge_mode else "mode_mismatch"


def _verdict_of(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if value in ("pass", "fail", "ungradable") else None


def _rationale_text(payload: Mapping[str, Any]) -> str | None:
    value = field_of(payload, "rationale", "reason")
    return value if isinstance(value, str) else None


def parse_layer2_verdict(
    payload: Mapping[str, Any], steps: Sequence[Any], judge_mode: str
) -> Layer2JudgeResult:
    """Parse a flat or frozen per-rubric judge payload with strict mode/anchor checks."""
    mode_error = _mode_error(payload.get("mode"), judge_mode)
    if mode_error is not None:
        return ungradable_result(judge_mode, mode_error, rationale=_rationale_text(payload))
    raw_items = payload.get("rubric_results")
    if raw_items is None:
        verdict = _verdict_of(payload, "verdict")
        if verdict is None:
            return ungradable_result(judge_mode, "judge_parse_error")
        anchors, error = _parse_anchor_list(payload.get("evidence_anchors") or [], verdict, steps)
        if error is not None:
            return ungradable_result(
                judge_mode,
                error,
                invalid=error.startswith("invalid_unanchored_verdict"),
                rationale=_rationale_text(payload),
            )
        assert anchors is not None
        if verdict == "ungradable":
            reason = field_of(payload, "ungradable_reason")
            text = reason.strip() if isinstance(reason, str) and reason.strip() else None
            return ungradable_result(
                judge_mode, text or "judge_marked_ungradable", rationale=_rationale_text(payload)
            )
        return Layer2JudgeResult(
            mode=judge_mode,
            evidence_anchors=anchors,
            rationale=_rationale_text(payload),
            verdict=verdict,
            workbench_passed=verdict == "pass",
        )
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)) or not raw_items:
        return ungradable_result(judge_mode, "judge_parse_error")
    anchors: list[EvidenceAnchor] = []
    rubric_results: list[dict[str, Any]] = []
    rationales: list[str] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping):
            return ungradable_result(judge_mode, "judge_parse_error")
        item_mode_error = _mode_error(raw_item.get("mode"), judge_mode)
        if item_mode_error is not None:
            return ungradable_result(
                judge_mode, item_mode_error, rationale=_rationale_text(payload)
            )
        verdict = _verdict_of(raw_item, "verdict")
        if verdict is None:
            return ungradable_result(judge_mode, "judge_parse_error")
        item_anchors, error = _parse_anchor_list(
            raw_item.get("evidence_anchors") or [], verdict, steps
        )
        if error is not None:
            return ungradable_result(
                judge_mode,
                error,
                invalid=error.startswith("invalid_unanchored_verdict"),
                rationale=_rationale_text(payload),
            )
        assert item_anchors is not None
        anchors.extend(item_anchors)
        item_rationale = _rationale_text(raw_item)
        if item_rationale:
            rationales.append(item_rationale)
        rubric_results.append(
            {
                "criterion_id": field_of(raw_item, "criterion_id", "id"),
                "mode": judge_mode,
                "evidence_anchors": [anchor.model_dump(mode="json") for anchor in item_anchors],
                "rationale": item_rationale,
                "verdict": verdict,
            }
        )
        if verdict == "ungradable":
            reason = field_of(raw_item, "ungradable_reason")
            text = reason.strip() if isinstance(reason, str) and reason.strip() else None
            return ungradable_result(
                judge_mode, text or "judge_marked_ungradable", rationale=item_rationale
            )
    overall = _verdict_of(payload, "overall_verdict") or _verdict_of(payload, "verdict")
    if overall is None:
        return ungradable_result(judge_mode, "judge_parse_error")
    if overall == "ungradable":
        reason = field_of(payload, "ungradable_reason")
        text = reason.strip() if isinstance(reason, str) and reason.strip() else None
        return ungradable_result(judge_mode, text or "judge_marked_ungradable")
    if overall == "pass" and any(item["verdict"] != "pass" for item in rubric_results):
        return ungradable_result(judge_mode, "rubric_overall_mismatch")
    rationale = _rationale_text(payload) or ("; ".join(rationales) or None)
    return Layer2JudgeResult(
        mode=judge_mode,
        evidence_anchors=anchors,
        rationale=rationale,
        verdict=overall,
        workbench_passed=overall == "pass",
        rubric_results=rubric_results,
    )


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
