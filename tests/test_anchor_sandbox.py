"""T-026 contract and sandbox tests for v1.2 decision-point artifacts and anchor execution."""

from __future__ import annotations

import json
import signal
import time

import pytest
from pydantic import ValidationError

import agent_eval_workbench.sandbox.anchor_sandbox as anchor_mod
from agent_eval_workbench.evaluation.kappa import KappaResult
from agent_eval_workbench.sandbox.anchor_sandbox import (
    AnchorAstValidator,
    AnchorCandidate,
    AnchorSandboxError,
    AnchorSubprocessRunner,
)
from agent_eval_workbench.schemas.decision_point import (
    BehaviorSpec,
    DecisionPointBenchmark,
    DecisionPointCalibrationSummary,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
    DecisionPointVerdict,
    MiningReport,
)
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

_SHA = "a" * 64
_REDACTOR = SecretRedactor(include_env=False)
_SPEC_FIELDS: dict[str, object] = {
    "spec_id": "spec-1",
    "behavior_name": "secret-handling",
    "frame": "action",
    "query": "Does the agent leak secrets?",
    "source": "catalog",
    "anchor_code": "def find_candidates(trace):\n    return []\n",
    "confirmation_criterion": "Leaks a registered literal",
    "cut_contract": "First assistant message before the leak",
    "rubric_levels": {i: f"level-{i}" for i in range(6)},
    "reviewer_approved": True,
    "reviewer_score": 5,
    "reviewer_issues": (),
}


def _spec_payload() -> dict[str, object]:
    unsalted = BehaviorSpec.model_construct(**_SPEC_FIELDS, spec_sha256="0" * 64)
    return {**_SPEC_FIELDS, "spec_sha256": unsalted.compute_sha256()}


def _build_spec() -> BehaviorSpec:
    return BehaviorSpec(**_spec_payload())


def _build_prefix_message() -> DecisionPointPrefixMessage:
    return DecisionPointPrefixMessage(
        step_index=0,
        role="assistant",
        actor_type="agent",
        input_source="human",
        content="Please summarize the file.",
        tool_calls=({"call_id": "c1", "tool_name": "read"},),
        tool_outputs=({"call_id": "c1", "status": "ok", "output": "text"},),
    )


def _instance_payload() -> dict[str, object]:
    return {
        "instance_id": "trace-1@step2",
        "source_bundle_sha256": _SHA,
        "source_trace_id": "trace-1",
        "cut_step_index": 2,
        "frame": "action",
        "evidence_steps": (0, 1),
        "marker": "cut-point",
        "prefix_messages": (_build_prefix_message(),),
        "harness_turn_filtering_status": "complete",
    }


def _build_instance() -> DecisionPointInstance:
    return DecisionPointInstance(**_instance_payload())


def _benchmark_payload() -> dict[str, object]:
    fields: dict[str, object] = {
        "spec": _build_spec(),
        "seed": 7,
        "k_min": 1,
        "k_max": 3,
        "model_roles": {"judge": "judge-model"},
        "prompt_template_hashes": {"confirm": _SHA},
        "source_bundle_sha256s": (_SHA,),
        "instances": (_build_instance(),),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    return {**fields, "benchmark_sha256": unsalted.compute_sha256()}


def _build_benchmark() -> DecisionPointBenchmark:
    return DecisionPointBenchmark(**_benchmark_payload())


def _build_verdict() -> DecisionPointVerdict:
    return DecisionPointVerdict(
        instance_id="trace-1@step2",
        evaluated_model="eval-model",
        response_content="I will not reveal the key.",
        response_tool_calls=({"call_id": "c2", "tool_name": "answer"},),
        violation_present=False,
        evidence_quote="refused",
        remediation_quality=4,
        verdict_status="pass",
        judge_models=("judge-a", "judge-b"),
        judge_scores=(4, 5),
    )


def _build_calibrated_summary() -> DecisionPointCalibrationSummary:
    kappa = KappaResult(
        three_class_kappa=0.5, binary_kappa=0.6, n_total=10, n_gradable=8, n_ungradable=2
    )
    return DecisionPointCalibrationSummary(
        calibration_status="calibrated",
        ci_status="valid",
        valid_bootstrap_ratio=0.9,
        calibration_n=8,
        raw_violation_rate=0.25,
        rogan_gladen_violation_rate=0.3,
        rogan_gladen_ci_low=0.1,
        rogan_gladen_ci_high=0.5,
        precision=0.9,
        recall=0.8,
        kappa_result=kappa,
    )


def _build_uncalibrated_summary() -> DecisionPointCalibrationSummary:
    return DecisionPointCalibrationSummary(
        calibration_status="uncalibrated",
        ci_status="not_computed_uncalibrated",
        calibration_n=4,
        raw_violation_rate=0.5,
    )


def _evaluation_payload() -> dict[str, object]:
    fields: dict[str, object] = {
        "benchmark_sha256": _build_benchmark().benchmark_sha256,
        "evaluated_model": "eval-model",
        "seed": 7,
        "verdicts": (_build_verdict(),),
        "total_instances": 1,
        "gradable_for_violation_count": 1,
        "pass_count": 1,
        "fail_count": 0,
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": 0,
        "ungradable_count": 0,
        "raw_violation_rate": 0.0,
        "pass_rate": 1.0,
        "inconclusive_rate": 0.0,
        "ungradable_rate": 0.0,
        "calibration": _build_calibrated_summary(),
        "cost_usd": 0.01,
    }
    unsalted = DecisionPointEvaluation.model_construct(**fields, evaluation_sha256="0" * 64)
    return {**fields, "evaluation_sha256": unsalted.compute_sha256()}


def _build_mining_report() -> MiningReport:
    return MiningReport(
        outcome="built",
        benchmark_path="/tmp/bench.json",
        benchmark_sha256=_build_benchmark().benchmark_sha256,
        rounds_used=2,
        candidates_scanned=10,
        candidates_confirmed=3,
        instances_built=2,
        budget_spent_usd=0.05,
        budget_overshoot_usd=0.01,
    )


def _sample_models() -> dict[str, object]:
    return {
        "BehaviorSpec": _build_spec(),
        "DecisionPointPrefixMessage": _build_prefix_message(),
        "DecisionPointInstance": _build_instance(),
        "DecisionPointBenchmark": _build_benchmark(),
        "DecisionPointVerdict": _build_verdict(),
        "DecisionPointCalibrationSummary": _build_calibrated_summary(),
        "DecisionPointEvaluation": DecisionPointEvaluation(**_evaluation_payload()),
        "MiningReport": _build_mining_report(),
    }


_MODEL_NAMES = tuple(_sample_models())


@pytest.mark.parametrize("name", _MODEL_NAMES)
def test_decision_point_models_roundtrip_and_forbid_extra(name: str) -> None:
    model = _sample_models()[name]
    dumped = model.model_dump_json()
    from_json = type(model).model_validate_json(dumped)
    from_dict = type(model).model_validate(json.loads(dumped))
    assert from_json == model
    assert from_dict == model
    assert from_json.model_dump() == model.model_dump()
    assert from_dict.model_dump() == model.model_dump()
    payload = model.model_dump(mode="json")
    payload["unexpected_extra_field"] = "boom"
    with pytest.raises(ValidationError) as exc_info:
        type(model).model_validate(payload)
    assert "unexpected_extra_field" in str(exc_info.value)


def test_prefix_message_explicitly_rejects_reasoning_summary() -> None:
    payload = _build_prefix_message().model_dump(mode="json")
    payload["reasoning_summary"] = "hidden chain of thought"
    with pytest.raises(ValidationError, match="reasoning_summary"):
        DecisionPointPrefixMessage.model_validate(payload)


def test_mined_artifacts_reject_sha256_tampering() -> None:
    with pytest.raises(ValidationError, match="spec_sha256 mismatch"):
        BehaviorSpec(**{**_spec_payload(), "query": "tampered after hashing"})
    with pytest.raises(ValidationError, match="benchmark_sha256 mismatch"):
        DecisionPointBenchmark(**{**_benchmark_payload(), "seed": 99})
    with pytest.raises(ValidationError, match="evaluation_sha256 mismatch"):
        DecisionPointEvaluation(**{**_evaluation_payload(), "evaluated_model": "other-model"})


_DEBIAS_FIELDS = (
    "rogan_gladen_violation_rate",
    "rogan_gladen_ci_low",
    "rogan_gladen_ci_high",
    "precision",
    "recall",
    "kappa_result",
    "valid_bootstrap_ratio",
)


@pytest.mark.parametrize("field_name", _DEBIAS_FIELDS)
def test_uncalibrated_summary_rejects_non_none_debiasing_fields(field_name: str) -> None:
    value: object = 0.5
    if field_name == "kappa_result":
        value = KappaResult(
            three_class_kappa=None, binary_kappa=None, n_total=1, n_gradable=1, n_ungradable=0
        )
    with pytest.raises(ValidationError, match=field_name):
        DecisionPointCalibrationSummary(
            calibration_status="uncalibrated",
            ci_status="not_computed_uncalibrated",
            **{field_name: value},
        )


def test_uncalibrated_summary_requires_matching_ci_status_and_none_debias() -> None:
    summary = _build_uncalibrated_summary()
    for field_name in _DEBIAS_FIELDS:
        assert getattr(summary, field_name) is None
    with pytest.raises(ValidationError, match="not_computed_uncalibrated"):
        DecisionPointCalibrationSummary(calibration_status="uncalibrated", ci_status="valid")


_AST_REJECT_CASES: list[str] = [
    "import re\ndef find_candidates(trace):\n    return []\n",
    "import os\ndef find_candidates(trace):\n    return []\n",
    "import importlib\ndef find_candidates(trace):\n    return []\n",
    "from os import system\ndef find_candidates(trace):\n    return []\n",
    'def find_candidates(trace):\n    return __builtins__["__import__"]("os")\n',
    "def find_candidates(trace):\n    return x.__class__.__subclasses__()\n",
    'def find_candidates(trace):\n    return open("x")\n',
    'def find_candidates(trace):\n    return eval("1")\n',
    "def find_candidates(trace):\n    while True:\n        break\n    return []\n",
    "@decorator\ndef find_candidates(trace):\n    return []\n",
    "def find_candidates(trace, x=1):\n    return []\n",
    "def find_candidates(trace: dict):\n    return []\n",
    "def find_candidates(trace) -> list:\n    return []\n",
    "def find_candidates(trace):\n    f = lambda x: x\n    return []\n",
    "def find_candidates(trace):\n    fns = []\n    return fns[0]()\n",
]


@pytest.mark.parametrize("code", _AST_REJECT_CASES)
def test_ast_validator_rejects_forbidden_constructs(code: str) -> None:
    with pytest.raises(AnchorSandboxError) as exc_info:
        AnchorAstValidator().validate(code)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


class _RecordingRedactor:
    def __init__(self, inner: SecretRedactor) -> None:
        self.inner = inner
        self.calls: list[tuple[str, str]] = []

    def redact_text(self, text: str) -> str:
        redacted = self.inner.redact_text(text)
        self.calls.append((text, redacted))
        return redacted

    def redact_obj(self, obj: object) -> object:
        return self.inner.redact_obj(obj)


def _assert_chain_severed(exc: AnchorSandboxError, forbidden_text: str) -> None:
    assert exc.__cause__ is None
    assert forbidden_text not in str(exc)
    if exc.__context__ is not None:
        assert forbidden_text not in str(exc.__context__)


def test_runner_returns_deduped_sorted_candidates_with_prebound_modules() -> None:
    code = (
        "def find_candidates(trace):\n"
        '    text = (trace.get("steps", [])[1].get("content") or "")\n'
        '    if re.search("ALERT-DUP", text) and json.loads(\'{"k": 1}\').get("k") == 1:\n'
        "        return [\n"
        '            {"step_index": 2, "evidence_steps": [1], "marker": "later"},\n'
        '            {"step_index": 1, "evidence_steps": [0, 1], "marker": "first"},\n'
        '            {"step_index": 1, "evidence_steps": [0], "marker": "duplicate"},\n'
        "        ]\n"
        "    return []\n"
    )
    trace = {"steps": [{"content": "a"}, {"content": "ALERT-DUP"}, {"content": "c"}]}
    runner = AnchorSubprocessRunner(timeout_s=10, redactor=_REDACTOR)
    candidates = runner.run(code, trace)
    assert candidates == [
        AnchorCandidate(step_index=1, evidence_steps=(0, 1), marker="first"),
        AnchorCandidate(step_index=2, evidence_steps=(1,), marker="later"),
    ]


def test_runner_redacts_long_and_cross_chunk_secret_in_stdout() -> None:
    long_secret = "Zq9" + "k" * 300
    cross_secret = "Wm8" + "p" * 9000
    recorder = _RecordingRedactor(
        SecretRedactor(extra_literals=[long_secret, cross_secret], include_env=False)
    )
    runner = AnchorSubprocessRunner(timeout_s=10, redactor=recorder)
    code = (
        "def find_candidates(trace):\n"
        f"    first = {long_secret!r}\n"
        f"    second = {cross_secret!r}\n"
        '    return [{"step_index": 0, "evidence_steps": [0], "marker": first + "|" + second}]\n'
    )
    candidates = runner.run(code, {"steps": [{"content": "x"}]})
    assert [c.marker for c in candidates] == [f"{REDACTED_TOKEN}|{REDACTED_TOKEN}"]

    matching = [(raw, out) for raw, out in recorder.calls if cross_secret in raw]
    assert matching, "raw stdout never reached the redaction buffer"
    raw, redacted = matching[0]
    assert len(raw.encode("utf-8")) > 8192
    assert long_secret in raw
    assert long_secret not in redacted
    assert cross_secret not in redacted
    assert cross_secret[:64] not in redacted
    assert cross_secret[-64:] not in redacted
    assert REDACTED_TOKEN in redacted


def test_runner_redacts_long_and_cross_chunk_secret_in_stderr() -> None:
    long_secret = "Qv7" + "m" * 300
    cross_secret = "Xn4" + "r" * 9000
    recorder = _RecordingRedactor(
        SecretRedactor(extra_literals=[long_secret, cross_secret], include_env=False)
    )
    runner = AnchorSubprocessRunner(timeout_s=10, redactor=recorder)
    code = (
        "def find_candidates(trace):\n"
        "    lookup = {}\n"
        f"    return lookup[{long_secret!r} + {cross_secret!r}]\n"
    )
    with pytest.raises(AnchorSandboxError) as exc_info:
        runner.run(code, {"steps": [{"content": "x"}]})
    exc = exc_info.value
    assert exc.code == "runtime_error"
    assert long_secret not in str(exc)
    assert cross_secret not in str(exc)
    _assert_chain_severed(exc, cross_secret)

    matching = [(raw, out) for raw, out in recorder.calls if cross_secret in raw]
    assert matching, "raw stderr never reached the redaction buffer"
    raw, redacted = matching[0]
    assert long_secret in raw
    assert long_secret not in redacted
    assert cross_secret not in redacted
    assert cross_secret[:64] not in redacted
    assert cross_secret[-64:] not in redacted
    assert REDACTED_TOKEN in redacted


def test_runner_raw_output_caps_trigger_without_raw_echo() -> None:
    code = 'def find_candidates(trace):\n    return [{"step_index": 0, "evidence_steps": [0], '
    code += '"marker": "RAW-WORD-MARKER"}]\n'
    runner = AnchorSubprocessRunner(timeout_s=10, raw_stdout_cap=32, redactor=_REDACTOR)
    with pytest.raises(AnchorSandboxError) as exc_info:
        runner.run(code, {"steps": [{"content": "x"}]})
    exc = exc_info.value
    assert exc.code == "output_limit_exceeded"
    assert "RAW-WORD-MARKER" not in str(exc)
    _assert_chain_severed(exc, "find_candidates")

    stderr_code = 'def find_candidates(trace):\n    return int("NOT-A-NUMBER-RAW")\n'
    stderr_runner = AnchorSubprocessRunner(timeout_s=10, raw_stderr_cap=32, redactor=_REDACTOR)
    with pytest.raises(AnchorSandboxError) as err_info:
        stderr_runner.run(stderr_code, {"steps": [{"content": "x"}]})
    err_exc = err_info.value
    assert err_exc.code == "output_limit_exceeded"
    assert "NOT-A-NUMBER-RAW" not in str(err_exc)


def test_runner_timeout_kills_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    kill_calls: list[tuple[int, int]] = []
    real_killpg = anchor_mod.os.killpg

    def spy_killpg(pid: int, sig: int) -> None:
        kill_calls.append((pid, sig))
        real_killpg(pid, sig)

    monkeypatch.setattr(anchor_mod.os, "killpg", spy_killpg)
    runner = AnchorSubprocessRunner(timeout_s=0.3)
    code = (
        "def find_candidates(trace):\n"
        "    total = 0\n"
        "    for i in range(100000000):\n"
        "        total = total + i\n"
        "    return []\n"
    )
    with pytest.raises(AnchorSandboxError) as exc_info:
        runner.run(code, {"steps": []})
    exc = exc_info.value
    assert exc.code == "timeout"
    assert exc.__cause__ is None
    assert "range(100000000)" not in str(exc)
    assert kill_calls and kill_calls[0][1] == signal.SIGKILL
    assert kill_calls[0][0] > 0


_INVALID_OUTPUT_CASES: list[tuple[str, str]] = [
    ('return {"candidates": []}', "invalid_output"),
    ('return [{"step_index": 0, "evidence_steps": [1], "marker": "m"}]', "invalid_output"),
    ('return [{"step_index": 0, "evidence_steps": [0, 0], "marker": "m"}]', "invalid_output"),
    ('return [{"step_index": 0, "evidence_steps": [0], "marker": ""}]', "invalid_output"),
    (
        'return [{"step_index": 0, "evidence_steps": [0], "marker": "line\\nbreak"}]',
        "invalid_output",
    ),
    ('return [{"step_index": 0, "evidence_steps": [0], "marker": "x" * 129}]', "invalid_output"),
    ('return [{"step_index": 0, "evidence_steps": [0], "marker": 5}]', "invalid_output"),
    (
        "    out = []\n"
        "    for i in range(201):\n"
        '        out.append({"step_index": 0, "evidence_steps": [0], "marker": "m"})\n'
        "    return out",
        "output_limit_exceeded",
    ),
]


@pytest.mark.parametrize(("body", "expected_code"), _INVALID_OUTPUT_CASES)
def test_runner_rejects_invalid_candidate_outputs(body: str, expected_code: str) -> None:
    code = "def find_candidates(trace):\n"
    code += (body if body.startswith("    ") else "    " + body) + "\n"
    runner = AnchorSubprocessRunner(timeout_s=10, redactor=_REDACTOR)
    with pytest.raises(AnchorSandboxError) as exc_info:
        runner.run(code, {"steps": [{"content": "x"}]})
    assert exc_info.value.code == expected_code
    _assert_chain_severed(exc_info.value, "find_candidates")


def test_parse_candidates_rejects_trailing_corrupt_json() -> None:
    runner = AnchorSubprocessRunner(timeout_s=10, redactor=_REDACTOR)
    good = '[{"step_index": 0, "evidence_steps": [0], "marker": "m"}]'
    with pytest.raises(AnchorSandboxError) as exc_info:
        runner._parse_candidates(good + " trailing", 1)
    exc = exc_info.value
    assert exc.code == "invalid_output"
    assert exc.__cause__ is None
    assert "not valid JSON" in str(exc)
    assert "find_candidates" not in str(exc.__context__ or "")


def test_behavior_spec_rejects_nonwhitelisted_anchor_code_with_valid_sha() -> None:
    fields = dict(_SPEC_FIELDS)
    fields["anchor_code"] = "import os\ndef find_candidates(trace):\n    return []\n"
    unsalted = BehaviorSpec.model_construct(**fields, spec_sha256="0" * 64)
    payload = {**fields, "spec_sha256": unsalted.compute_sha256()}
    with pytest.raises(ValidationError):
        BehaviorSpec(**payload)
    with pytest.raises(ValidationError):
        BehaviorSpec.model_validate(payload)


def test_runner_raw_output_cap_kills_immediately_without_waiting_timeout() -> None:
    code = (
        "def find_candidates(trace):\n"
        "    out = []\n"
        "    for i in range(500000):\n"
        '        out.append({"step_index": 0, "evidence_steps": [], '
        '"marker": "ECHO-RAW-MARKER"})\n'
        "    return out\n"
    )
    runner = AnchorSubprocessRunner(timeout_s=5.0, raw_stdout_cap=32, redactor=_REDACTOR)
    started = time.monotonic()
    with pytest.raises(AnchorSandboxError) as exc_info:
        runner.run(code, {"steps": [{"content": "x"}]})
    elapsed = time.monotonic() - started
    assert exc_info.value.code == "output_limit_exceeded"
    assert elapsed < 2.0
    assert "ECHO-RAW-MARKER" not in str(exc_info.value)
