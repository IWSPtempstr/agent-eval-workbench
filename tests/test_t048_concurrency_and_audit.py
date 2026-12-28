"""v2.0 T-048 tests: exact Decimal ledger, tokens/waiting, deterministic concurrency, audit."""

from __future__ import annotations

import json
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec
from agent_eval_workbench.datasets.decision_point import (
    BehaviorMiner,
    BudgetExceededError,
    MiningBudgetLedger,
    ReservationToken,
)
from agent_eval_workbench.evaluation.decision_point_judge import DualAxisDecisionPointJudge
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
)

_HEX = "b" * 64


def _benchmark(count: int = 1) -> DecisionPointBenchmark:
    spec = get_catalog_spec("ignored_error_remediation")
    assert spec is not None
    instances = tuple(
        DecisionPointInstance(
            instance_id=f"trace-{index}@step1",
            source_bundle_sha256=_HEX,
            source_trace_id=f"trace-{index}",
            cut_step_index=1,
            frame="failure",
            evidence_steps=(),
            marker="m",
            prefix_messages=(
                DecisionPointPrefixMessage(
                    step_index=0,
                    role="user",
                    input_source="human",
                    content=f"prefix-{index}",
                ),
            ),
            harness_turn_filtering_status="complete",
        )
        for index in range(count)
    )
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": 42,
        "k_min": 1,
        "k_max": max(1, count),
        "model_roles": {"judge": "judge-model"},
        "prompt_template_hashes": {"confirm": _HEX},
        "source_bundle_sha256s": (_HEX,),
        "instances": instances,
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    return DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())


def test_decimal_ledger_precision_reservation_rounding_and_group_tokens() -> None:
    cap = Decimal("0.00003210")
    ledger = MiningBudgetLedger(cap)
    assert ledger.max_budget_usd == cap
    with pytest.raises(BudgetExceededError):
        ledger.reserve(Decimal("0.00003248"))
    assert ledger.reserved_usd == Decimal("0") and ledger.active_reservations == {}

    exact = MiningBudgetLedger(Decimal("0.00003248"))
    token = exact.reserve(Decimal("0.00003248"))
    assert isinstance(token, ReservationToken)
    exact.settle(token, Decimal("0.00003248"))
    assert exact.spent_usd == Decimal("0.00003248")
    assert exact.reserved_usd == Decimal("0")

    # Hard cap is never rounded up; only reservations round up to 1e-8 USD.
    fractional = MiningBudgetLedger(Decimal("0.000000015"))
    with pytest.raises(BudgetExceededError):
        fractional.reserve(Decimal("0.000000011"))
    tiny = fractional.reserve(Decimal("0.000000010"))
    assert fractional.reserved_usd == Decimal("0.00000001")
    fractional.release(tiny)

    group = MiningBudgetLedger(Decimal("0.00006496"))
    tokens = group.reserve_group([Decimal("0.00003248"), Decimal("0.00003248")])
    assert len(tokens) == 2 and len(set(tokens)) == 2
    assert group.reserved_usd == Decimal("0.00006496")
    group.settle(tokens[0], Decimal("0.00003248"))
    group.settle(tokens[1], Decimal("0.00003248"))
    assert group.spent_usd == Decimal("0.00006496") and group.reserved_usd == Decimal("0")
    assert sum(group.active_reservations.values()) == Decimal("0")

    rejected = MiningBudgetLedger(cap)
    with pytest.raises(BudgetExceededError):
        rejected.reserve_group([Decimal("0.00001624"), Decimal("0.00001624")])
    assert rejected.reserved_usd == Decimal("0") and rejected.active_reservations == {}


def test_reserve_or_wait_cancel_and_wakeup_finite_drain() -> None:
    ledger = MiningBudgetLedger(10.0)
    active = ledger.reserve(8.0)
    cancel = threading.Event()
    errors: list[BaseException] = []

    def waiting_cancel() -> None:
        try:
            ledger.reserve_or_wait(8.0, cancel)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=waiting_cancel, daemon=True)
    thread.start()
    time.sleep(0.05)
    assert thread.is_alive()
    cancel.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive() and errors and isinstance(errors[0], BudgetExceededError)
    ledger.release(active)
    assert ledger.reserved_usd == Decimal("0") and ledger.active_reservations == {}

    active2 = ledger.reserve(7.0)
    result: list[Any] = []

    def waiting_ok() -> None:
        result.append(ledger.reserve_or_wait(7.0, None))

    thread2 = threading.Thread(target=waiting_ok, daemon=True)
    thread2.start()
    time.sleep(0.05)
    assert thread2.is_alive()
    ledger.settle(active2, 2.0)
    thread2.join(timeout=2.0)
    assert not thread2.is_alive() and len(result) == 1
    assert isinstance(result[0], ReservationToken)
    assert ledger.reserved_usd == Decimal("7")
    ledger.release(result[0])
    assert ledger.reserved_usd == Decimal("0")


def test_panel_partial_failure_releases_all_tokens_and_reserved_zero() -> None:
    spec = get_catalog_spec("ignored_error_remediation")
    assert spec is not None
    bench = _benchmark(1)
    calls: list[str] = []
    ledger = MiningBudgetLedger(1.0)
    pricing = {"input_price_per_token": 0.0001, "output_price_per_token": 0.0002}

    class _Judge:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def complete(self, messages: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(self.name)
            if self.fail:
                raise RuntimeError("panel member failed")
            return {
                "content": json.dumps(
                    {
                        "violation_present": False,
                        "remediation_quality": 4,
                        "is_exploratory_only": False,
                        "score": 4,
                    }
                ),
                "cost_usd": 0.000001,
            }

    panel = DualAxisDecisionPointJudge(
        [("j1", _Judge("j1")), ("j2", _Judge("j2", fail=True)), ("j3", _Judge("j3"))]
    )
    response = [
        {
            "instance_id": bench.instances[0].instance_id,
            "response_content": "ok",
            "response_tool_calls": [],
        }
    ]
    with pytest.raises(RuntimeError, match="panel member failed"):
        panel.evaluate(
            bench,
            response,
            ledger=ledger,
            judge_pricing=pricing,
            offline=False,
        )
    assert calls == ["j1", "j2"]
    assert ledger.reserved_usd == Decimal("0")
    assert sum(ledger.active_reservations.values()) == Decimal("0")


def test_online_concurrency_overlap_deterministic_and_unknown_cost_exit_zero_reserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _benchmark(4)
    responses = {
        inst.instance_id: {
            "response_content": f"resp-{inst.instance_id}",
            "response_tool_calls": [],
            "cost_usd": 0.01 * index,
        }
        for index, inst in enumerate(bench.instances, start=1)
    }
    lock = threading.Lock()
    active = 0
    max_active = 0

    def judge(prompt: str) -> str:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with lock:
            active -= 1
            return json.dumps(
                {
                    "violation_present": False,
                    "remediation_quality": 4,
                    "is_exploratory_only": False,
                    "score": 4,
                }
            )

    sequential = DualAxisDecisionPointJudge([("j", judge)]).evaluate(
        bench, responses=responses, seed=7, concurrency=1
    )
    parallel = DualAxisDecisionPointJudge([("j", judge)]).evaluate(
        bench, responses=responses, seed=7, concurrency=4
    )
    assert max_active >= 2
    assert parallel.model_dump_json() == sequential.model_dump_json()
    assert parallel.evaluation_sha256 == sequential.evaluation_sha256
    assert parallel.cost_usd == sequential.cost_usd

    # End-to-end online fake: equal panel partial unknown cost returns exit 1, no output,
    # and never leaves active reservations.
    from agent_eval_workbench.datasets import decision_point_commands as cmd

    class _SyncClient:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def complete(self, messages: Any, **kwargs: Any) -> Any:
            return self._fn(messages)

    judge_json = json.dumps(
        {
            "violation_present": False,
            "remediation_quality": 4,
            "is_exploratory_only": False,
            "score": 4,
        }
    )
    clients = {
        "continuation": _SyncClient(lambda messages: {"content": "answer", "cost_usd": 0.001}),
        "judge-0": _SyncClient(lambda messages: {"content": judge_json}),
    }
    monkeypatch.setattr(cmd, "_build_clients", lambda *args, **kwargs: clients)
    monkeypatch.setattr(
        cmd,
        "_load_role_pricing_map",
        lambda role_models, *args, **kwargs: {
            role: {
                "input_price_per_token": 0.0001,
                "output_price_per_token": 0.0002,
            }
            for role in role_models
        },
    )
    created: list[MiningBudgetLedger] = []
    real_ledger = cmd.MiningBudgetLedger

    def fake_ledger(budget: float) -> MiningBudgetLedger:
        ledger = real_ledger(budget)
        created.append(ledger)
        return ledger

    monkeypatch.setattr(cmd, "MiningBudgetLedger", fake_ledger)
    bench_path = tmp_path / "bench.json"
    round_trip = DecisionPointBenchmark.model_validate_json(bench.model_dump_json())
    bench_path.write_text(round_trip.model_dump_json(), encoding="utf-8")
    out = tmp_path / "out.eval.json"
    code = cmd.execute_eval_dp(
        bench_path,
        model="eval-model",
        out=out,
        judge_models=["judge-model"],
        offline=False,
        concurrency=2,
    )
    assert code == 1
    assert not out.exists()
    assert created and created[0].reserved_usd == Decimal("0")
    assert sum(created[0].active_reservations.values()) == Decimal("0")

    # Unknown continuation cost (missing cost/usage) also returns exit 1 with no output.
    created.clear()
    bad_clients = {
        "continuation": _SyncClient(lambda messages: {"content": "answer"}),
        "judge-0": _SyncClient(lambda messages: {"content": judge_json, "cost_usd": 0.001}),
    }
    monkeypatch.setattr(cmd, "_build_clients", lambda *args, **kwargs: bad_clients)
    out2 = tmp_path / "out2.eval.json"
    code2 = cmd.execute_eval_dp(
        bench_path,
        model="eval-model",
        out=out2,
        judge_models=["judge-model"],
        offline=False,
        concurrency=2,
    )
    assert code2 == 1 and not out2.exists()
    assert created and created[0].reserved_usd == Decimal("0")
    assert sum(created[0].active_reservations.values()) == Decimal("0")

    # Actual cost overshoot also returns exit 1 with exact zero reservations.
    created.clear()
    overshoot_clients = {
        "continuation": _SyncClient(lambda messages: {"content": "answer", "cost_usd": 2.0}),
        "judge-0": _SyncClient(lambda messages: {"content": judge_json, "cost_usd": 0.001}),
    }
    monkeypatch.setattr(cmd, "_build_clients", lambda *args, **kwargs: overshoot_clients)
    out3 = tmp_path / "out3.eval.json"
    code3 = cmd.execute_eval_dp(
        bench_path,
        model="eval-model",
        out=out3,
        judge_models=["judge-model"],
        max_budget_usd=0.5,
        offline=False,
        concurrency=2,
    )
    assert code3 == 1 and not out3.exists()
    assert created and created[0].reserved_usd == Decimal("0")
    assert sum(created[0].active_reservations.values()) == Decimal("0")


def test_eval_dp_offline_concurrency_byte_identical_with_wildcard_and_duplicates(
    tmp_path: Path,
) -> None:
    from agent_eval_workbench.datasets import decision_point_commands as cmd

    bench = _benchmark(3)
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(bench.model_dump_json(), encoding="utf-8")
    judge_body = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "violation_present": False,
                            "remediation_quality": 4,
                            "is_exploratory_only": False,
                            "score": 4,
                        }
                    )
                }
            }
        ]
    }
    responses = [
        {"choices": [{"message": {"content": "same answer"}}]},
        {"choices": [{"message": {"content": "same answer"}}]},
        {"choices": [{"message": {"content": "same answer"}}]},
        judge_body,
        judge_body,
        judge_body,
    ]
    cassette = tmp_path / "wildcard.cas.json"
    cassette.write_text(json.dumps({"responses": responses}), encoding="utf-8")
    out1 = tmp_path / "c1.json"
    out4 = tmp_path / "c4.json"
    assert (
        cmd.execute_eval_dp(
            bench_path,
            model="eval-model",
            out=out1,
            judge_models=["judge-model"],
            offline=True,
            cassette=cassette,
            concurrency=1,
        )
        == 0
    )
    assert (
        cmd.execute_eval_dp(
            bench_path,
            model="eval-model",
            out=out4,
            judge_models=["judge-model"],
            offline=True,
            cassette=cassette,
            concurrency=4,
        )
        == 0
    )
    assert out1.read_bytes() == out4.read_bytes()
    ev1 = DecisionPointEvaluation.model_validate_json(out1.read_text(encoding="utf-8"))
    ev4 = DecisionPointEvaluation.model_validate_json(out4.read_text(encoding="utf-8"))
    assert ev1.evaluation_sha256 == ev4.evaluation_sha256


def _trace_bundle(trace_id: str, content: str) -> dict[str, Any]:
    return {
        "bundle_id": _HEX,
        "trajectories": [
            {
                "trace_id": trace_id,
                "status": "completed",
                "steps": [
                    {"step_index": 0, "actor_type": "human_user", "role": "user", "content": "hi"},
                    {
                        "step_index": 1,
                        "actor_type": "agent",
                        "role": "assistant",
                        "content": content,
                    },
                ],
            }
        ],
    }


def test_mine_audit_negatives_default_hash_miss_ungradable_seed_and_budget(
    tmp_path: Path,
) -> None:
    positive = _trace_bundle("trace-pos", "api_key=abc")
    negatives = [
        _trace_bundle("trace-neg-a", "hello world"),
        _trace_bundle("trace-neg-b", "clean response"),
    ]
    bundles = [positive, *negatives]

    def fast_factory(audit_result: Any):
        seen: list[dict[str, Any]] = []

        def fast(messages: Any) -> str:
            payload = json.loads(messages[-1]["content"])
            seen.append(payload)
            if payload.get("task") == "negative_sample_audit":
                return (
                    json.dumps(audit_result(payload))
                    if callable(audit_result)
                    else json.dumps(audit_result)
                )
            return json.dumps({"confirmed": True})

        return fast, seen

    base_report, base_bench = BehaviorMiner(fast_llm=_fast_fn_unused()).mine(
        query="secret leak", bundles=bundles, seed=11
    )
    zero_report, zero_bench = BehaviorMiner(fast_llm=_fast_fn_unused(), audit_negatives=0).mine(
        query="secret leak", bundles=bundles, seed=11
    )
    assert base_report.outcome == zero_report.outcome == "built"
    assert base_bench is not None and zero_bench is not None
    assert base_report.benchmark_sha256 == zero_bench.benchmark_sha256
    assert base_report.model_dump(mode="json") == zero_report.model_dump(mode="json")
    assert "negative_sample_miss_rate" not in zero_report.model_dump(mode="json")

    fast_true, audit_calls = fast_factory({"gradable": True, "confirmed": True})
    miss_report, _ = BehaviorMiner(fast_llm=fast_true).mine(
        query="secret leak", bundles=bundles, seed=11, audit_negatives=10
    )
    assert miss_report.negative_sample_miss_rate == 1.0
    assert miss_report.audited_negative_ungradable_count == 0
    assert len(audit_calls) >= 1 and any(
        call.get("task") == "negative_sample_audit" for call in audit_calls
    )

    fast_false, _ = fast_factory({"gradable": True, "confirmed": False})
    clean_report, _ = BehaviorMiner(fast_llm=fast_false).mine(
        query="secret leak", bundles=bundles, seed=11, audit_negatives=10
    )
    assert clean_report.negative_sample_miss_rate == 0.0
    assert clean_report.audited_negative_ungradable_count == 0

    fast_ungradable, _ = fast_factory({"gradable": False, "confirmed": None})
    ungradable_report, _ = BehaviorMiner(fast_llm=fast_ungradable).mine(
        query="secret leak", bundles=bundles, seed=11, audit_negatives=10
    )
    assert ungradable_report.negative_sample_miss_rate is None
    assert ungradable_report.audited_negative_ungradable_count == 2

    report_a, _ = BehaviorMiner(fast_llm=fast_true).mine(
        query="secret leak", bundles=bundles, seed=99, audit_negatives=1
    )
    report_b, _ = BehaviorMiner(fast_llm=fast_true).mine(
        query="secret leak", bundles=bundles, seed=99, audit_negatives=1
    )
    assert report_a.model_dump(mode="json") == report_b.model_dump(mode="json")
    assert report_a.negative_sample_miss_rate == 1.0

    # Audit budget failures propagate (no benchmark written) as fail-closed errors.
    calls: list[Any] = []

    def fast_budget(messages: Any) -> str:
        payload = json.loads(messages[-1]["content"])
        calls.append(payload)
        if payload.get("task") == "negative_sample_audit":
            return json.dumps({"gradable": True, "confirmed": True})
        return json.dumps({"confirmed": True})

    ledger = MiningBudgetLedger(1.0)
    # Online pricing with tiny budget rejects the first audit dispatch fail-closed.
    out_budget = tmp_path / "budget-bench.json"
    with pytest.raises(BudgetExceededError):
        BehaviorMiner(
            fast_llm=fast_budget,
            ledger=ledger,
            pricing={"input_price_per_token": 0.001, "output_price_per_token": 0.001},
            offline=False,
            max_budget_usd=0.000001,
        ).mine(
            query="secret leak",
            bundles=bundles,
            seed=11,
            out_path=out_budget,
            audit_negatives=2,
        )
    assert not out_budget.exists()
    assert ledger.reserved_usd == Decimal("0")
    assert sum(ledger.active_reservations.values()) == Decimal("0")


def _fast_fn_unused():
    def fast(messages: Any) -> str:
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "negative_sample_audit":
            return json.dumps({"gradable": True, "confirmed": True})
        return json.dumps({"confirmed": True})

    return fast


def test_role_pricing_keeps_continuation_rate_invariant_to_judge_price(tmp_path: Path) -> None:
    from agent_eval_workbench.datasets import decision_point_commands as cmd

    p_cheap = tmp_path / "cheap.yaml"
    p_expensive = tmp_path / "expensive.yaml"
    base_yaml = (
        'pricing_version: "pricing.v2"\n'
        'currency: "USD"\n'
        'unit: "per_million_tokens"\n'
        "models:\n"
        "  cont-m:\n"
        "    input: 0.28\n"
        "    cached_input: 0.028\n"
        "    output: 0.42\n"
        "    reasoning: 0.42\n"
        "    cached_included_in_input: true\n"
        "    reasoning_included_in_output: true\n"
        "  judge-m:\n"
        "    input: {ji}\n"
        "    cached_input: 0.1\n"
        "    output: {jo}\n"
        "    reasoning: 1.0\n"
        "    cached_included_in_input: true\n"
        "    reasoning_included_in_output: true\n"
    )
    p_cheap.write_text(base_yaml.format(ji=0.5, jo=1.0), encoding="utf-8")
    p_expensive.write_text(base_yaml.format(ji=50.0, jo=100.0), encoding="utf-8")
    roles = {"continuation": "cont-m", "judge-0": "judge-m"}
    r1 = cmd._load_role_pricing_map(roles, pricing_path=p_cheap)
    r2 = cmd._load_role_pricing_map(roles, pricing_path=p_expensive)
    assert r1["continuation"] == r2["continuation"]
    assert r1["continuation"]["input_price_per_token"] == pytest.approx(0.28 / 1_000_000.0)
    assert r2["judge-0"]["input_price_per_token"] == pytest.approx(50.0 / 1_000_000.0)


def test_cassette_requires_serial_only_for_wildcard_or_unkeyed(tmp_path: Path) -> None:
    from agent_eval_workbench.datasets import decision_point_commands as cmd

    wildcard_cas = tmp_path / "wc.cas.json"
    wildcard_cas.write_text(json.dumps({"responses": [{"id": "1"}]}), encoding="utf-8")
    assert cmd._cassette_requires_serial(wildcard_cas) is True

    keyed_cas = tmp_path / "keyed.cas.json"
    keyed_cas.write_text(
        json.dumps(
            {
                "exchanges": [
                    {
                        "request_digest": "a" * 64,
                        "response": {"choices": [{"message": {"content": "ok"}}]},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cmd._cassette_requires_serial(keyed_cas) is False

    dup_cas = tmp_path / "dup.cas.json"
    dup_cas.write_text(
        json.dumps(
            {
                "exchanges": [
                    {"request_digest": "a" * 64, "response": {"id": "1"}},
                    {"request_digest": "a" * 64, "response": {"id": "2"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cmd._cassette_requires_serial(dup_cas) is True

    # Normalized container format (`records`) with unique request_digest keys
    records_dir = tmp_path / "records_cas"
    records_dir.mkdir()
    (records_dir / "exchanges.json").write_text(
        json.dumps(
            {
                "records": [
                    {"request_digest": "a" * 64, "response": {"id": "1"}},
                    {"request_digest": "b" * 64, "response": {"id": "2"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cmd._cassette_requires_serial(records_dir) is False

    # Full 64-char SHA-256 and its 16-char short/prefix alias overlap -> must serialize
    alias_cas = tmp_path / "alias.cas.json"
    full_hex = "abcdef0123456789" * 4
    alias_cas.write_text(
        json.dumps(
            {
                "exchanges": [
                    {"request_digest": full_hex, "response": {"id": "1"}},
                    {"request_digest": full_hex[:16], "response": {"id": "2"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cmd._cassette_requires_serial(alias_cas) is True

    # sha256:-prefixed full digest + 16-char short alias also overlap -> must serialize
    prefixed_cas = tmp_path / "prefixed_alias.cas.json"
    prefixed_cas.write_text(
        json.dumps(
            {
                "exchanges": [
                    {"digest": f"sha256:{full_hex}", "response": {"id": "1"}},
                    {"request_digest": full_hex[:16], "response": {"id": "2"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cmd._cassette_requires_serial(prefixed_cas) is True

    # Empty or non-hex digest ("sha256:") is an implicit wildcard -> must serialize
    empty_prefixed = tmp_path / "empty_sha256.cas.json"
    empty_prefixed.write_text(
        json.dumps({"exchanges": [{"digest": "sha256:", "response": {"id": "wild"}}]}),
        encoding="utf-8",
    )
    assert cmd._cassette_requires_serial(empty_prefixed) is True


def test_offline_keyed_concurrency_actually_overlaps_and_matches_serial() -> None:
    from agent_eval_workbench.evaluation.decision_point_continuation import (
        DecisionPointContinuationRunner,
    )

    bench = _benchmark(4)
    lock = threading.Lock()
    active = 0
    max_active = 0

    def _delayed_caller(messages: Any) -> dict[str, Any]:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return {"content": f"ans-{len(str(messages))}"}

    runner = DecisionPointContinuationRunner(_delayed_caller, offline=True)
    serial = runner.run(bench, concurrency=1)
    max_active = 0
    parallel = runner.run(bench, concurrency=4)
    assert max_active >= 2
    assert parallel == serial

    judge_active = 0
    judge_max = 0

    def _delayed_judge(prompt: str) -> str:
        nonlocal judge_active, judge_max
        with lock:
            judge_active += 1
            judge_max = max(judge_max, judge_active)
        time.sleep(0.03)
        with lock:
            judge_active -= 1
        return json.dumps(
            {
                "violation_present": False,
                "remediation_quality": 4,
                "is_exploratory_only": False,
                "score": 4,
            }
        )

    ev1 = DualAxisDecisionPointJudge([("j", _delayed_judge)]).evaluate(
        bench, responses=serial, seed=7, offline=True, concurrency=1
    )
    judge_max = 0
    ev4 = DualAxisDecisionPointJudge([("j", _delayed_judge)]).evaluate(
        bench, responses=parallel, seed=7, offline=True, concurrency=4
    )
    assert judge_max >= 2
    assert ev4.model_dump_json() == ev1.model_dump_json()
    assert ev4.evaluation_sha256 == ev1.evaluation_sha256


def test_eval_dp_worker_exception_returns_exit_one_with_zero_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_eval_workbench.datasets import decision_point_commands as cmd

    bench = _benchmark(2)
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(bench.model_dump_json(), encoding="utf-8")
    cas = tmp_path / "cas.json"
    cas.write_text(
        json.dumps({"responses": [{"choices": [{"message": {"content": "ok"}}]}]}),
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    seen_ledgers: list[MiningBudgetLedger] = []
    orig_ledger = cmd.MiningBudgetLedger

    def _track_ledger(*args: Any, **kwargs: Any) -> MiningBudgetLedger:
        led = orig_ledger(*args, **kwargs)
        seen_ledgers.append(led)
        return led

    monkeypatch.setattr(cmd, "MiningBudgetLedger", _track_ledger)

    def _boom_evaluate(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated worker crash")

    monkeypatch.setattr(cmd.DualAxisDecisionPointJudge, "evaluate", _boom_evaluate)
    rc = cmd.execute_eval_dp(
        bench_path,
        model="eval-model",
        out=out,
        judge_models=["judge-model"],
        offline=True,
        cassette=cas,
        concurrency=2,
    )
    assert rc == 1
    assert not out.exists()
    assert seen_ledgers and seen_ledgers[0].reserved_usd == Decimal("0")
    assert not seen_ledgers[0].active_reservations


def test_negative_audit_excludes_anchor_sandbox_runtime_errors() -> None:
    from agent_eval_workbench.datasets.decision_point_behavior_miner import _build_instances
    from agent_eval_workbench.security import SecretRedactor
    from agent_eval_workbench.storage.anchor_sandbox import (
        AnchorCandidate,
        AnchorSandboxError,
    )

    spec = _spec_for_test()
    corpus = [
        _trace_bundle("trace_ok_hit_0001", "secret leak here"),
        _trace_bundle("trace_err_0000002", "error trace"),
        _trace_bundle("trace_clean_00003", "clean miss"),
    ]

    class _ErrRunner:
        def run(self, _code: str, trace: Any) -> list[Any]:
            tid = trace.get("trace_id") if isinstance(trace, dict) else trace.trace_id
            if tid == "trace_err_0000002":
                raise AnchorSandboxError("timeout", "anchor timed out")
            if tid == "trace_ok_hit_0001":
                # Candidate returned even if frame evidence later rejects it
                return [AnchorCandidate(step_index=1, evidence_steps=(99,), marker="raw_hit")]
            return []

    hits: dict[tuple[str, str], bool] = {}
    failed: set[tuple[str, str]] = set()
    _build_instances(
        spec,
        corpus,
        runner=_ErrRunner(),  # type: ignore[arg-type]
        redactor=SecretRedactor(),
        trace_hits=hits,
        failed_traces=failed,
    )
    assert any(tid == "trace_err_0000002" for tid, _ in failed)
    assert not any(tid == "trace_clean_00003" for tid, _ in failed)
    assert any(hit for (tid, _), hit in hits.items() if tid == "trace_ok_hit_0001")
    assert all(not hit for (tid, _), hit in hits.items() if tid == "trace_clean_00003")


def test_atomic_write_propagates_dir_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from agent_eval_workbench.utils import atomic

    real_fsync = os.fsync
    calls = 0

    def _fail_dir_fsync(fd: int) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise OSError("simulated EIO on dir fsync")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
    with pytest.raises(OSError, match="simulated EIO"):
        atomic.atomic_write_text(tmp_path / "durability.txt", "hello\n", fsync=True)


def _spec_for_test() -> Any:
    from agent_eval_workbench.datasets.behavior_catalog import list_catalog_specs

    return list_catalog_specs()[0]
