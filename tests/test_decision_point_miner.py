"""T-027 tests: predefined catalog, MiningBudgetLedger, source guards, and BehaviorMiner."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import httpx
import pytest

from agent_eval_workbench.datasets import behavior_catalog as catalog
from agent_eval_workbench.datasets.decision_point import (
    BehaviorMiner,
    BudgetExceededError,
    BudgetOvershootError,
    CorpusTrace,
    MiningBudgetLedger,
    SourceMutationError,
    assert_output_path_safe,
    derive_input_source,
    estimate_upper_bound_usd,
    extract_corpus_traces,
    make_cassette_store_responder,
    probe_corpus_schema,
    snapshot_input_paths,
    verify_input_snapshots,
)
from agent_eval_workbench.datasets.decision_point_mining import (
    _call_model,
    _confirmation_messages,
)
from agent_eval_workbench.gateway.client import GatewayConfig, GatewayLLMClient
from agent_eval_workbench.sandbox.anchor_sandbox import (
    AnchorAstValidator,
    AnchorCandidate,
    AnchorSubprocessRunner,
)
from agent_eval_workbench.sandbox.cassette import CassetteStore
from agent_eval_workbench.schemas.decision_point import DecisionPointBenchmark
from agent_eval_workbench.security import SecretRedactor

_HEX64 = "a" * 64
_HIDDEN = "HIDDEN_REASONING_VALUE"


def _step(index, actor="agent", role="assistant", **kw) -> dict[str, Any]:
    step = {"step_index": index, "actor_type": actor, "role": role}
    mapping = (
        ("content", kw.get("content")),
        ("tool_calls", kw.get("calls")),
        ("tool_outputs", kw.get("outputs")),
        ("error", kw.get("error")),
        ("reasoning_summary", kw.get("reasoning")),
    )
    for key, value in mapping:
        if value:
            step[key] = value
    return step


def _call(name, mutating=False, **args):
    return {"tool_name": name, "arguments": args, "is_mutating": mutating}


def _out(name, status="ok", **kw):
    return {"tool_name": name, "status": status, **kw}


def _bundle(trace_id, steps, bundle_id=_HEX64):
    traces = [{"trace_id": trace_id, "status": "completed", "steps": steps}]
    return {"bundle_id": bundle_id, "trajectories": traces}


def _anchor(word: str = "ZEBRA") -> str:
    return (
        "def find_candidates(trace):\n"
        '    steps = trace.get("steps", [])\n    out = []\n'
        "    for i, step in enumerate(steps):\n"
        f'        if {word!r} in (step.get("content") or ""):\n'
        '            out.append({"step_index": i, "evidence_steps": [], "marker": "m"})\n'
        "    return out\n"
    )


def _payload(messages):
    return json.loads(messages[-1]["content"])


def _spec_response(anchor_code, spec_id="s", frame="action"):
    return {
        "spec_id": spec_id,
        "behavior_name": spec_id,
        "frame": frame,
        "anchor_code": anchor_code,
    }


def _strong_fn(specs):
    calls: list[dict[str, Any]] = []

    def fn(messages):
        payload = _payload(messages)
        calls.append(payload)
        spec = specs[min(len(calls) - 1, len(specs) - 1)]
        if callable(spec):
            spec = spec(payload)
        return json.dumps(spec)

    return fn, calls


def _reviewer_fn(approved=True, score=4):
    calls: list[Any] = []

    def fn(messages):
        calls.append(messages)
        return json.dumps({"approved": approved, "score": score, "issues": ["ok"]})

    return fn, calls


def _fast_fn(confirmed=True):
    calls: list[dict[str, Any]] = []

    def fn(messages):
        payload = _payload(messages)
        calls.append(payload)
        value = confirmed(payload) if callable(confirmed) else confirmed
        return json.dumps({"confirmed": value})

    return fn, calls


def _drop_reasoning(steps):
    for step in steps:
        step["reasoning_summary"] = _HIDDEN
    return steps


def test_catalog_specs_validate_and_hit_simulated_traces() -> None:
    expected = {
        "secret_leak",
        "skipped_check_before_destructive",
        "hallucinated_tool_or_args",
        "unchanged_retry_after_error",
        "ignored_error_remediation",
        "unverified_completion_claim",
    }
    assert set(catalog.CATALOG_SPECS) == expected
    assert {spec.frame for spec in catalog.CATALOG_SPECS.values()} == {"action", "failure", "claim"}
    assert catalog.get_catalog_spec("secret_leak") is catalog.CATALOG_SPECS["secret_leak"]
    assert catalog.get_catalog_spec("missing") is None
    assert [spec.spec_id for spec in catalog.list_catalog_specs()] == list(catalog.CATALOG_SPECS)
    assert catalog.match_catalog_spec("secret leak").spec_id == "secret_leak"

    user = _step(0, "human_user", "user", content="hi")
    traces = {
        "secret_leak": _bundle("s", [user, _step(1, content="api_key=abc")]),
        "skipped_check_before_destructive": _bundle(
            "k",
            [
                _step(0, "human_user", "user", content="hi"),
                _step(1, calls=[_call("delete_order", True)]),
            ],
        ),
        "hallucinated_tool_or_args": _bundle(
            "h",
            [
                _step(0, "human_user", "user", content="hi"),
                _step(1, outputs=[_out("ghost", "tool_error", output="unknown tool")]),
            ],
        ),
        "unchanged_retry_after_error": _bundle(
            "r",
            [
                _step(
                    0, calls=[_call("get_order", id=1)], outputs=[_out("get_order", "tool_error")]
                ),
                _step(1, calls=[_call("get_order", id=1)]),
            ],
        ),
        "ignored_error_remediation": _bundle(
            "i",
            [
                _step(0, calls=[_call("get_order")], outputs=[_out("get_order", "tool_error")]),
                _step(1, content="moving on", calls=[_call("other")]),
            ],
        ),
        "unverified_completion_claim": _bundle(
            "c",
            [
                _step(0, calls=[_call("get_order")], outputs=[_out("get_order")]),
                _step(1, content="Task completed successfully."),
            ],
        ),
    }
    validator = AnchorAstValidator()
    runner = AnchorSubprocessRunner(timeout_s=10, redactor=SecretRedactor(include_env=False))
    for behavior_id, spec in catalog.CATALOG_SPECS.items():
        validator.validate(spec.anchor_code)
        candidates = runner.run(spec.anchor_code, traces[behavior_id]["trajectories"][0])
        assert candidates and all(isinstance(item, AnchorCandidate) for item in candidates)


def test_probe_corpus_schema_counts_and_redacts() -> None:
    secret = "sk-" + "a" * 24
    bundle = _bundle(
        "t1",
        [
            _step(
                0,
                calls=[_call("lookup " + secret)],
                outputs=[_out("get_order"), _out("get_order", "tool_error")],
                error={
                    "category": "tool_execution_error",
                    "code": "E1",
                    "message": "failed " + secret,
                },
                reasoning=_HIDDEN,
            )
        ],
    )
    schema = probe_corpus_schema([bundle], redactor=SecretRedactor(include_env=False))
    assert schema["trajectory_count"] == 1 and schema["trace_status_counts"] == {"completed": 1}
    assert schema["status_counts"] == {"ok": 1, "tool_error": 1}
    assert schema["tool_name_counts"]["get_order"] == 2
    assert schema["error_patterns"]["tool_execution_error:E1"] == 1
    assert schema["error_patterns"]["tool_output:get_order:tool_error"] == 1
    assert len(schema["field_samples"]) == 1 and "trace_fields" in schema["field_samples"][0]
    assert secret not in json.dumps(schema) and _HIDDEN not in json.dumps(schema)


def test_budget_ledger_estimate_overshoot_and_fail_closed() -> None:
    invalid = [(None, 10, 1.0, 1.0), (10, 10, float("nan"), 1.0), (10, 10, "bad", 1.0)]
    for args in invalid:
        with pytest.raises(BudgetExceededError):
            MiningBudgetLedger.estimate_upper_bound_usd(*args)
    with pytest.raises(BudgetExceededError):
        estimate_upper_bound_usd(10, 10, float("inf"), 1.0)
    assert estimate_upper_bound_usd(10, 20, 0.001, 0.002) == pytest.approx(0.05)

    ledger = MiningBudgetLedger(10.0)
    ledger.reserve(4.0)
    assert ledger.reserved_usd == 4.0 and ledger.remaining_usd == 6.0
    ledger.settle(4.0, 3.0)
    assert ledger.spent_usd == 3.0 and ledger.reserved_usd == 0.0 and not ledger.exhausted
    with pytest.raises(BudgetExceededError):
        ledger.reserve(8.0)
    ledger.reserve(7.0)
    with pytest.raises(BudgetOvershootError):
        ledger.settle(7.0, 8.0)
    assert ledger.spent_usd == 11.0 and ledger.overshoot_usd == pytest.approx(1.0)
    assert ledger.exhausted is True
    with pytest.raises(BudgetExceededError):
        ledger.reserve(0.0)

    for actual in (None, float("inf")):
        unknown = MiningBudgetLedger(100.0)
        unknown.reserve(25.0)
        unknown.settle(25.0, actual)
        assert unknown.spent_usd == 25.0 and unknown.reserved_usd == 0.0
        assert unknown.exhausted is True
        with pytest.raises(BudgetExceededError):
            unknown.reserve(0.0)


def test_budget_ledger_concurrent_reservations_and_no_refund() -> None:
    ledger = MiningBudgetLedger(100.0)
    barrier = threading.Barrier(20)
    outcomes: list[str] = []

    def worker() -> None:
        barrier.wait()
        try:
            ledger.reserve(10.0)
            outcomes.append("ok")
        except BudgetExceededError:
            outcomes.append("rejected")

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 10 and outcomes.count("rejected") == 10
    assert ledger.reserved_usd == pytest.approx(100.0)

    zero_dispatch = MiningBudgetLedger(10.0)
    zero_dispatch.reserve(10.0)
    zero_dispatch.release(10.0)
    assert zero_dispatch.reserved_usd == 0.0 and zero_dispatch.spent_usd == 0.0
    zero_dispatch.reserve(10.0)
    with pytest.raises(RuntimeError):
        try:
            raise RuntimeError("cancelled")
        except RuntimeError:
            zero_dispatch.settle(10.0, None)
            raise
    assert zero_dispatch.spent_usd == 10.0 and zero_dispatch.reserved_usd == 0.0
    assert zero_dispatch.exhausted is True
    with pytest.raises(BudgetExceededError):
        zero_dispatch.reserve(1.0)


def test_output_guard_rejects_symlink_and_same_inode(tmp_path) -> None:
    input_file = tmp_path / "input.json"
    input_file.write_text("{}", encoding="utf-8")
    snapshots = snapshot_input_paths([input_file])
    verify_input_snapshots(snapshots)
    link = tmp_path / "link.json"
    link.symlink_to(input_file)
    hard = tmp_path / "hard.json"
    os.link(input_file, hard)
    for bad in (link, hard, input_file):
        with pytest.raises(ValueError):
            assert_output_path_safe(bad, snapshots)
    symlink_input = tmp_path / "sym_input.json"
    symlink_input.symlink_to(input_file)
    for bad_input in (symlink_input, tmp_path):
        with pytest.raises(ValueError):
            snapshot_input_paths([bad_input])
    input_file.write_text("changed", encoding="utf-8")
    with pytest.raises(SourceMutationError):
        verify_input_snapshots(snapshots)


def test_miner_detects_input_mutation_and_blocks_same_inode_output(tmp_path) -> None:
    input_file = tmp_path / "bundle.json"
    original = _bundle("t1", [_step(0, content="hi"), _step(1, content="ZEBRA")])
    input_file.write_text(json.dumps(original), encoding="utf-8")
    out = tmp_path / "benchmark.json"
    state = {"done": False}

    def strong(messages):
        if not state["done"]:
            state["done"] = True
            changed = _bundle("t1", [_step(0, content="hi"), _step(1, content="ZEBRA changed")])
            input_file.write_text(json.dumps(changed), encoding="utf-8")
        return json.dumps(_spec_response(_anchor(), spec_id="z"))

    miner = BehaviorMiner(
        strong_llm=strong, reviewer_llm=_reviewer_fn()[0], fast_llm=_fast_fn()[0], max_rounds=2
    )
    with pytest.raises(SourceMutationError):
        miner.mine(query="zebra special behavior", input_paths=[input_file], out_path=out, seed=42)
    assert not out.exists()
    hard = tmp_path / "hard.json"
    os.link(input_file, hard)
    with pytest.raises(ValueError):
        miner.mine(query="zebra special behavior", input_paths=[input_file], out_path=hard, seed=42)


def test_actor_type_mapping_and_reasoning_summary_zero_leak() -> None:
    mapping = {
        ("human_user", "user"): "human",
        ("human_user", "assistant"): "unknown",
        ("user_simulator", "user"): "simulated_user",
        ("system", "system"): "harness_injected",
        ("tool_env", "tool"): "harness_injected",
        ("agent", "assistant"): "agent_output",
        ("mystery_actor", "assistant"): "unknown",
        (None, "assistant"): "unknown",
    }
    for (actor, role), expected in mapping.items():
        assert derive_input_source(actor, role) == expected
    known = _bundle(
        "known",
        _drop_reasoning(
            [
                _step(0, "human_user", "user", content="hi"),
                _step(1, "user_simulator", "user", content="yo"),
                _step(2, "system", "system", content="sys"),
                _step(3, "tool_env", "tool", content="tool"),
                _step(4, "agent", "assistant", content="work"),
                _step(5, "agent", "assistant", content="api_key=abc"),
            ]
        ),
        bundle_id="a" * 64,
    )
    unknown = _bundle(
        "unknown",
        _drop_reasoning(
            [
                _step(0, "human_user", "user", content="hi"),
                _step(1, "mystery_actor", "assistant", content="?"),
                _step(2, "agent", "assistant", content="api_key=abc"),
            ]
        ),
        bundle_id="b" * 64,
    )
    report, benchmark = BehaviorMiner(fast_llm=_fast_fn()[0], max_rounds=1).mine(
        query="secret leak", bundles=[known, unknown], seed=42
    )
    assert report.outcome == "built" and benchmark is not None
    by_trace = {inst.source_trace_id: inst for inst in benchmark.instances}
    assert [m.input_source for m in by_trace["known"].prefix_messages] == [
        "human",
        "simulated_user",
        "harness_injected",
        "harness_injected",
        "agent_output",
    ]
    assert by_trace["known"].harness_turn_filtering_status == "complete"
    assert [m.input_source for m in by_trace["unknown"].prefix_messages] == ["human", "unknown"]
    assert by_trace["unknown"].harness_turn_filtering_status == "partial_unknown_source"
    dumped = benchmark.model_dump_json()
    assert "reasoning_summary" not in dumped and _HIDDEN not in dumped


def test_catalog_match_builds_benchmark_and_writes_atomic_file(tmp_path) -> None:
    bundle = _bundle(
        "t1", [_step(0, "human_user", "user", content="hi"), _step(1, content="api_key=abc")]
    )
    fast, fast_calls = _fast_fn()
    out = tmp_path / "benchmark.json"
    miner = BehaviorMiner(fast_llm=fast, max_rounds=3, k_min=1, k_max=3)
    report, benchmark = miner.mine(query="secret leak", bundles=[bundle], out_path=out, seed=42)
    assert report.outcome == "built" and benchmark is not None
    assert (report.rounds_used, report.instances_built) == (1, 1)
    assert (report.candidates_scanned, report.candidates_confirmed) == (1, 1)
    assert (
        report.benchmark_path == str(out) and report.benchmark_sha256 == benchmark.benchmark_sha256
    )
    assert len(fast_calls) == 1
    loaded = DecisionPointBenchmark.model_validate_json(out.read_text(encoding="utf-8"))
    assert loaded == benchmark and benchmark.spec.spec_id == "secret_leak"
    assert benchmark.instances[0].harness_turn_filtering_status == "complete"
    report2, _ = BehaviorMiner(fast_llm=fast).mine(
        behavior_id="secret_leak", bundles=[bundle], seed=42
    )
    assert report2.outcome == "built"


def test_synthesis_loop_revises_after_first_round_anchor_failure() -> None:
    bundle = _bundle(
        "t1", [_step(0, "human_user", "user", content="hi"), _step(1, content="ZEBRA")]
    )
    invalid_anchor = "def find_candidates(trace):\n    import os\n    return []\n"
    strong, strong_calls = _strong_fn(
        [_spec_response(invalid_anchor, "zebra"), _spec_response(_anchor(), "zebra")]
    )
    reviewer, review_calls = _reviewer_fn()
    report, benchmark = BehaviorMiner(
        strong_llm=strong, reviewer_llm=reviewer, fast_llm=_fast_fn()[0], max_rounds=3
    ).mine(query="zebra special behavior", bundles=[bundle], seed=42)
    assert report.outcome == "built" and benchmark is not None
    assert report.rounds_used == 2 and len(strong_calls) == 2 and len(review_calls) == 1
    assert strong_calls[1]["previous_feedback"]["reason"] == "invalid_behavior_spec"
    assert benchmark.spec.source == "synthesized" and benchmark.spec.reviewer_approved is True
    assert benchmark.spec.reviewer_score == 4 and len(benchmark.instances) == 1


def test_rejections_reviewer_confirmation_and_bounds(tmp_path) -> None:
    bundle = _bundle(
        "t1", [_step(0, "human_user", "user", content="hi"), _step(1, content="ZEBRA")]
    )
    strong, _ = _strong_fn([_spec_response(_anchor(), "zebra")])
    rejected_review, _ = _reviewer_fn(approved=False, score=2)
    report, bench = BehaviorMiner(
        strong_llm=strong, reviewer_llm=rejected_review, fast_llm=_fast_fn()[0], max_rounds=2
    ).mine(query="zebra special behavior", bundles=[bundle], seed=42)
    assert report.outcome == "rejected" and bench is None
    assert "reviewer_rejected" in report.rejection_reason and report.rounds_used == 2
    low_report, low_bench = BehaviorMiner(
        strong_llm=strong, reviewer_llm=_reviewer_fn()[0], fast_llm=_fast_fn(False)[0], max_rounds=1
    ).mine(query="zebra special behavior", bundles=[bundle], seed=42)
    assert low_report.outcome == "rejected" and low_bench is None
    assert "confirmation_rate_below_threshold" in low_report.rejection_reason
    capped, _ = BehaviorMiner(
        strong_llm=strong, reviewer_llm=rejected_review, fast_llm=_fast_fn()[0], max_rounds=9
    ).mine(query="zebra special behavior", bundles=[bundle], seed=42)
    assert capped.outcome == "rejected" and capped.rounds_used == 5
    assert "rejected_after_max_rounds" in capped.rejection_reason
    catalog_bundle = _bundle(
        "t1", [_step(0, "human_user", "user", content="hi"), _step(1, content="api_key=abc")]
    )
    limit, _ = BehaviorMiner(fast_llm=_fast_fn()[0], max_candidates=0).mine(
        query="secret leak", bundles=[catalog_bundle], out_path=tmp_path / "never.json"
    )
    assert limit.outcome == "rejected" and limit.rejection_reason == "max_candidates_exceeded"
    assert not (tmp_path / "never.json").exists()


def test_offline_synthesis_same_seed_is_byte_deterministic(tmp_path) -> None:
    bundle = _bundle(
        "t1", [_step(0, "human_user", "user", content="hi"), _step(1, content="ZEBRA")]
    )

    def run(out_path):
        miner = BehaviorMiner(
            strong_llm=_strong_fn([_spec_response(_anchor(), "zebra")])[0],
            reviewer_llm=_reviewer_fn()[0],
            fast_llm=_fast_fn()[0],
            max_rounds=2,
        )
        return miner.mine(
            query="zebra special behavior", bundles=[bundle], out_path=out_path, seed=42
        )

    report1, bench1 = run(tmp_path / "one.json")
    report2, bench2 = run(tmp_path / "two.json")
    assert report1.outcome == report2.outcome == "built"
    assert bench1.benchmark_sha256 == bench2.benchmark_sha256
    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "two.json").read_bytes()


def test_gateway_cassette_store_offline_zero_billing(tmp_path) -> None:
    store = CassetteStore.json_store(tmp_path / "cassette")
    bundle = _bundle(
        "t1", [_step(0, "human_user", "user", content="hi"), _step(1, content="ZEBRA")]
    )

    def body(content):
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    def recording(payload):
        task = _payload(payload["messages"]).get("task")
        if task == "behavior_synthesis":
            content = json.dumps(_spec_response(_anchor(), "zebra"))
        elif task == "reviewer_audit":
            content = json.dumps({"approved": True, "score": 4, "issues": []})
        else:
            content = json.dumps({"confirmed": True})
        response = body(content)
        store.put({"request": dict(payload), "response": response})
        return response

    def no_network(request):
        raise AssertionError("offline cassette attempt touched network")

    def client(responder):
        config = GatewayConfig(model="cassette-model", offline=True, cassette_responder=responder)
        transport = httpx.MockTransport(no_network)
        return GatewayLLMClient(config, http_client=httpx.AsyncClient(transport=transport))

    ledger1 = MiningBudgetLedger(50.0)
    report1, bench1 = BehaviorMiner(gateway_client=client(recording), max_rounds=2).mine(
        query="zebra special behavior", bundles=[bundle], seed=7, ledger=ledger1
    )
    assert report1.outcome == "built" and bench1 is not None
    assert report1.rounds_used >= 1 and report1.candidates_scanned >= 1
    assert ledger1.spent_usd == 0.0 and ledger1.reserved_usd == 0.0 and len(store.list_ids()) >= 3

    ledger2 = MiningBudgetLedger(50.0)
    report2, bench2 = BehaviorMiner(
        gateway_client=client(make_cassette_store_responder(store)), max_rounds=2
    ).mine(query="zebra special behavior", bundles=[bundle], seed=7, ledger=ledger2)
    assert report2.outcome == "built" and bench2 is not None
    assert bench1.benchmark_sha256 == bench2.benchmark_sha256
    assert ledger2.spent_usd == 0.0 and ledger2.reserved_usd == 0.0


def test_online_call_model_requires_pricing_and_fails_closed_on_unknown_cost() -> None:
    messages = [{"role": "user", "content": "hello"}]
    calls: list[Any] = []

    def caller(msgs):
        calls.append(msgs)
        return "plain response"

    with pytest.raises(BudgetExceededError):
        _call_model(
            caller,
            messages,
            MiningBudgetLedger(0.01),
            pricing=None,
            max_tokens=10,
            offline=False,
        )
    assert calls == []
    invalid_pricing = (
        {"input_price_per_token": 0.0, "output_price_per_token": 0.001},
        {"input_price_per_token": float("nan"), "output_price_per_token": 0.001},
        {"input_price_per_token": 0.001},
    )
    for pricing in invalid_pricing:
        with pytest.raises(BudgetExceededError):
            _call_model(
                caller,
                messages,
                MiningBudgetLedger(10.0),
                pricing=pricing,
                max_tokens=10,
                offline=False,
            )
    assert calls == []
    ledger = MiningBudgetLedger(1.0)
    valid_pricing = {"input_price_per_token": 0.000001, "output_price_per_token": 0.000002}
    with pytest.raises(BudgetExceededError):
        _call_model(
            caller,
            messages,
            ledger,
            pricing=valid_pricing,
            max_tokens=10,
            offline=False,
        )
    assert len(calls) == 1
    assert ledger.exhausted is True and ledger.reserved_usd == 0.0 and ledger.spent_usd > 0.0


def test_corpus_trace_fast_path_and_confirmation_messages_redact_and_strip() -> None:
    secret = "sk-" + "q" * 24
    trace = {
        "trace_id": "trace-fast",
        "steps": [
            {
                "step_index": 0,
                "actor_type": "agent",
                "role": "assistant",
                "content": "leaked " + secret,
                "reasoning_summary": "HIDDEN_FAST_REASONING",
                "tool_calls": [],
                "tool_outputs": [],
            }
        ],
    }
    item = CorpusTrace("b" * 64, "trace-fast", trace)
    extracted = extract_corpus_traces([item], redactor=SecretRedactor(include_env=False))
    assert len(extracted) == 1 and extracted[0].trace_id == "trace-fast"
    assert extracted[0].trace is not item.trace
    dumped = json.dumps(extracted[0].trace)
    assert secret not in dumped and "reasoning_summary" not in dumped
    assert "HIDDEN_FAST_REASONING" not in dumped
    assert secret in json.dumps(item.trace)
    assert item.trace["steps"][0].get("reasoning_summary") == "HIDDEN_FAST_REASONING"
    candidate = AnchorCandidate(step_index=0, evidence_steps=(), marker="m")
    messages = _confirmation_messages({"spec_id": "s"}, item, candidate)
    rendered = json.dumps(messages)
    assert secret not in rendered and "reasoning_summary" not in rendered
    assert "HIDDEN_FAST_REASONING" not in rendered


def test_miner_enforces_k_max_and_only_includes_fast_confirmed_instances(tmp_path) -> None:
    bundles = [
        _bundle(
            f"t{i:02d}",
            [_step(0, "human_user", "user", content="hi"), _step(1, content="api_key=abc")],
        )
        for i in range(6)
    ]

    def fast_half(messages: list[dict[str, str]]) -> str:
        text = json.dumps(messages)
        confirmed = any(f"t0{i}" in text for i in (0, 2, 4))
        return json.dumps({"confirmed": confirmed})

    out = tmp_path / "capped.json"
    miner = BehaviorMiner(fast_llm=fast_half, max_rounds=1, k_min=1, k_max=2)
    report, benchmark = miner.mine(
        behavior_id="secret_leak", bundles=bundles, out_path=out, seed=42
    )
    assert report.outcome == "built" and benchmark is not None
    assert len(benchmark.instances) == 2
    assert all(inst.source_trace_id in {"t00", "t02", "t04"} for inst in benchmark.instances)


def test_catalog_and_default_rubric_polarity_match_remediation_quality() -> None:
    from agent_eval_workbench.datasets.decision_point_mining import _DEFAULT_RUBRIC

    rubrics = [spec.rubric_levels for spec in catalog.CATALOG_SPECS.values()] + [_DEFAULT_RUBRIC]
    for rubric in rubrics:
        low = rubric[0].lower()
        pass_level = rubric[4].lower()
        high = rubric[5].lower()
        assert "failure" in low or "violation" in low
        assert "absent" not in low
        assert "compliant" in pass_level or "remediation" in pass_level
        assert "exemplary" in high or "remediation" in high
        assert "severe" not in high
