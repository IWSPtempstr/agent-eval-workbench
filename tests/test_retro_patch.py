"""v2.1 Phase 11 tests: RetroPatch laws, system appendix isolation, and strict cassettes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from _retro_support import (
    JUDGE,
    MODEL,
    NEW_TEXT,
    OLD_TEXT,
    _attribution,
    _benchmark,
    _case,
    _invoke,
    _judge_reply,
    _policy_doc,
    _request_payload,
    _response,
    _sha_bytes,
    _write_json,
)
from agent_eval_workbench.analysis.retro_patch import (
    RetroPatchError,
    RetroPatchOp,
    load_operator_policy,
    prepare_retro_patch,
    render_operations,
    validate_retro_patch_tool,
)
from agent_eval_workbench.attribution.taxonomy import (
    RootCauseCategory,
    deterministic_layer_mapping,
)
from agent_eval_workbench.evaluation.decision_point_appendix import (
    SystemAppendixError,
    apply_system_appendix,
)
from agent_eval_workbench.evaluation.decision_point_continuation import (
    DecisionPointContinuationRunner,
    _prefix_messages,
)
from agent_eval_workbench.evaluation.decision_point_judge import DualAxisDecisionPointJudge
from agent_eval_workbench.evaluation.decision_point_rollout import DecisionPointRolloutRunner
from agent_eval_workbench.schemas.decision_point import DecisionPointBenchmark
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import AttributionResult, RootCauseCandidate
from agent_eval_workbench.security import SecretRedactor


def test_renderer_add_anchor_rules_lf_normalization_and_errors() -> None:
    assert (
        render_operations(
            "a\r\nb", [RetroPatchOp(op="add", anchor_text=None, content="c\r\n", reason="r")]
        )
        == "a\nb\nc\n"
    )
    assert (
        render_operations(
            "alpha\nbeta\n",
            [RetroPatchOp(op="add", anchor_text="alpha", content="mid", reason="r")],
        )
        == "alpha\nmid\nbeta\n"
    )
    assert (
        render_operations(
            "alpha\nbeta\n",
            [RetroPatchOp(op="consolidate", anchor_text="alpha", content="A", reason="r")],
        )
        == "A\nbeta\n"
    )
    assert (
        render_operations(
            "alpha\nbeta\n",
            [RetroPatchOp(op="remove", anchor_text="alpha\n", content=None, reason="r")],
        )
        == "beta\n"
    )
    for ops, code in (
        (
            [RetroPatchOp(op="replace", anchor_text="missing", content="x", reason="r")],
            "missing_anchor",
        ),
        (
            [
                RetroPatchOp(op="replace", anchor_text="alpha", content="x", reason="r"),
                RetroPatchOp(op="replace", anchor_text="x", content="y", reason="r"),
            ],
            "overlapping_edit",
        ),
    ):
        with pytest.raises(RetroPatchError) as exc:
            render_operations("alpha\n", ops)
        assert exc.value.error_code == code
    with pytest.raises(ValueError, match="content=None"):
        RetroPatchOp(op="remove", anchor_text="a", content="b", reason="r")


def test_policy_allowlist_protected_paths_and_evidence_aliases(tmp_path: Path) -> None:
    case = _case(tmp_path)
    policy = load_operator_policy(case["policy"])
    assert policy.target_allowlist == ("CLAUDE.md",)
    bad = _policy_doc(case["workspace"], case["registry"], allowlist=["src/evil.md"])
    bad_path = _write_json(tmp_path / "bad_policy.json", bad)
    with pytest.raises(RetroPatchError) as exc:
        load_operator_policy(bad_path)
    assert exc.value.error_code == "invalid_policy"
    not_allow = _write_json(
        tmp_path / "not_allow.json",
        _policy_doc(case["workspace"], case["registry"], allowlist=["prompts/CLAUDE.md"]),
    )
    patch_doc = json.loads(case["patch_path"].read_text(encoding="utf-8"))
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(patch_doc, load_operator_policy(not_allow), require_law5=False)
    assert exc.value.error_code == "target_not_allowlisted"
    protected = _write_json(
        tmp_path / "protected.json",
        _policy_doc(case["workspace"], case["registry"], allowlist=["src/README.md"]),
    )
    with pytest.raises(RetroPatchError):
        load_operator_policy(protected)
    # --out-evidence == target path and secret-bearing appendix rejected
    res_alias = _invoke(
        [
            "retro",
            "verify",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--benchmark",
            str(case["benchmark_path"]),
            "--bundle",
            str(case["bundle"]),
            "--model",
            MODEL,
            "--out-evidence",
            str(case["target"]),
            "--offline",
            "--cassette",
            str(tmp_path / "missing.json"),
        ]
    )
    assert res_alias.exit_code == 2
    secret_app = tmp_path / "secret_appendix.md"
    secret_app.write_text("Use key sk-" + "a" * 24 + "\n", encoding="utf-8")
    with pytest.raises(RetroPatchError) as exc:
        from agent_eval_workbench.analysis.retro_policy import read_system_appendix

        read_system_appendix(secret_app)
    assert exc.value.error_code == "secret_leak_blocked"


def test_law5_citation_and_attribution_binding_rejections(tmp_path: Path) -> None:
    case = _case(tmp_path)
    policy = load_operator_policy(case["policy"])
    patch_doc = json.loads(case["patch_path"].read_text(encoding="utf-8"))
    validated = prepare_retro_patch(
        patch_doc,
        policy,
        bundle_path=case["bundle"],
        benchmark_path=case["benchmark_path"],
    )
    assert validated.layer == "L1" and validated.learning_signature_dim == "verification"
    tool = validate_retro_patch_tool(
        str(case["patch_path"]),
        str(case["policy"]),
        str(case["bundle"]),
        str(case["benchmark_path"]),
    )
    assert tool["status"] == "ok" and tool["valid"] is True
    assert case["target"].read_text(encoding="utf-8") == OLD_TEXT  # no writes

    # Cross-trace citation
    bad = json.loads(json.dumps(patch_doc))
    bad["verified_citations"][0]["trace_id"] = "trace-retro-0002"
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(
            bad, policy, bundle_path=case["bundle"], benchmark_path=case["benchmark_path"]
        )
    assert exc.value.error_code == "cross_trace_citation"
    # Missing quote now fails citation verification
    bad = json.loads(json.dumps(patch_doc))
    del bad["verified_citations"][0]["quote"]
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(
            bad, policy, bundle_path=case["bundle"], benchmark_path=case["benchmark_path"]
        )
    assert exc.value.error_code == "invalid_citation"
    # Caller-supplied attribution differing from locked bundle is rejected (P1-1)
    attr = _attribution()
    inco = attr.model_dump(mode="json")
    inco["verification_status"] = "inconclusive"
    inco_attr = _write_json(tmp_path / "inco_attr.json", inco)
    bad = json.loads(json.dumps(patch_doc))
    bad["attribution_fingerprint"] = AttributionResult.model_validate(
        inco
    ).compute_result_fingerprint()
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(
            bad,
            policy,
            bundle_path=case["bundle"],
            benchmark_path=case["benchmark_path"],
            attribution_path=inco_attr,
        )
    assert exc.value.error_code == "attribution_source_mismatch"

    # Inconclusive attribution attached inside the locked source bundle is rejected
    bundle_doc = json.loads(case["bundle"].read_text(encoding="utf-8"))
    bundle_doc["attributions"] = [inco]
    inco_bundle = _write_json(tmp_path / "inco_bundle.eval.json", bundle_doc)
    inco_sha = _sha_bytes(inco_bundle.read_bytes())
    inco_bench = _benchmark(inco_sha)
    inco_bench_path = _write_json(tmp_path / "inco_bench.json", inco_bench.model_dump(mode="json"))
    bad["source_bundle_sha256"] = inco_sha
    bad["benchmark_sha256"] = inco_bench.benchmark_sha256
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(
            bad,
            policy,
            bundle_path=inco_bundle,
            benchmark_path=inco_bench_path,
        )
    assert exc.value.error_code == "inconclusive_attribution"


def test_law5_l3_l4_knowledge_ambiguity_and_law3_law4(tmp_path: Path) -> None:
    assert deterministic_layer_mapping("invalid_tool_invocation") == ("L2", "verification")
    assert deterministic_layer_mapping("simulator_or_system_failure") == ("L3", "knowledge")
    assert deterministic_layer_mapping("underspecified_no_clarification") == ("L1", "knowledge")
    assert deterministic_layer_mapping("scorer_false_negative") == ("L4", "knowledge")
    case = _case(tmp_path)
    policy = load_operator_policy(case["policy"])
    patch_doc = json.loads(case["patch_path"].read_text(encoding="utf-8"))
    for category, rx, code in (
        (
            RootCauseCategory.SIMULATOR_OR_SYSTEM_FAILURE.value,
            "9. System Failure",
            "learning_signature_dim_not_auto_patchable",
        ),
        ("scorer_false_negative", "9. System Failure", "learning_signature_dim_not_auto_patchable"),
    ):
        attr = AttributionResult(
            source_trace_id="trace-retro-0001",
            attributor_version="v2.1",
            first_faulty_step=1,
            verification_status="rule_supported",
            agent_rx_category=rx,
            root_cause_candidates=[
                RootCauseCandidate(
                    step_index=1,
                    first_faulty_step=1,
                    category=category,
                    agent_rx_category=rx,
                )
            ],
        )
        bundle_doc = json.loads(case["bundle"].read_text(encoding="utf-8"))
        bundle_doc["attributions"] = [attr.model_dump(mode="json")]
        bpath = _write_json(tmp_path / f"{code}_{category[-4:]}.eval.json", bundle_doc)
        bsha = _sha_bytes(bpath.read_bytes())
        bench = _benchmark(bsha)
        bench_path = _write_json(
            tmp_path / f"{code}_{category[-4:]}.bench.json",
            bench.model_dump(mode="json"),
        )
        bad = json.loads(json.dumps(patch_doc))
        bad["source_bundle_sha256"] = bsha
        bad["benchmark_sha256"] = bench.benchmark_sha256
        bad["attribution_fingerprint"] = attr.compute_result_fingerprint()
        bad.pop("root_cause_layer", None)
        bad.pop("learning_signature_dim", None)
        with pytest.raises(RetroPatchError) as exc:
            prepare_retro_patch(
                bad,
                policy,
                bundle_path=bpath,
                benchmark_path=bench_path,
            )
        assert exc.value.error_code == code

    # Multi-candidate ambiguity attached in locked bundle
    attr = _attribution()
    amb_doc = attr.model_dump(mode="json")
    amb_doc["root_cause_candidates"].append(
        {
            "step_index": 1,
            "first_faulty_step": 1,
            "category": "invalid_tool_invocation",
            "agent_rx_category": "3. Invalid Invocation",
        }
    )
    amb_attr = AttributionResult.model_validate(amb_doc)
    bundle_doc = json.loads(case["bundle"].read_text(encoding="utf-8"))
    bundle_doc["attributions"] = [amb_doc]
    amb_bundle = _write_json(tmp_path / "amb.eval.json", bundle_doc)
    amb_sha = _sha_bytes(amb_bundle.read_bytes())
    amb_bench = _benchmark(amb_sha)
    amb_bench_path = _write_json(tmp_path / "amb.bench.json", amb_bench.model_dump(mode="json"))
    bad = json.loads(json.dumps(patch_doc))
    bad["source_bundle_sha256"] = amb_sha
    bad["benchmark_sha256"] = amb_bench.benchmark_sha256
    bad["attribution_fingerprint"] = amb_attr.compute_result_fingerprint()
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(
            bad,
            policy,
            bundle_path=amb_bundle,
            benchmark_path=amb_bench_path,
        )
    assert exc.value.error_code == "ambiguous_candidates"

    # Law 3 near-limit pseudo merge: 180 lines of 200 at >=90% needs strict reduction
    near_target = case["workspace"] / "SKILL.md"
    near_target.write_text("".join(f"line-{i}\n" for i in range(180)), encoding="utf-8")
    policy_doc = _policy_doc(case["workspace"], case["registry"], allowlist=["SKILL.md"])
    policy_near = _write_json(tmp_path / "near_policy.json", policy_doc)
    near_patch = json.loads(json.dumps(patch_doc))
    near_patch["target_path"] = "SKILL.md"
    near_patch["expected_prev_file_sha256"] = _sha_bytes(near_target.read_bytes())
    near_patch.pop("root_cause_layer", None)
    near_patch.pop("learning_signature_dim", None)
    near_patch["operations"] = [
        {
            "op": "consolidate",
            "anchor_text": "line-0\n",
            "content": "line-0\nline-extra",
            "reason": "pseudo-merge grow",
        }
    ]
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(near_patch, load_operator_policy(policy_near), require_law5=False)
    assert exc.value.error_code == "law3_strict_reduction_required"
    near_patch["operations"] = [
        {
            "op": "consolidate",
            "anchor_text": "line-0\nline-1",
            "content": "line-combined",
            "reason": "reduce",
        }
    ]
    ok = prepare_retro_patch(near_patch, load_operator_policy(policy_near), require_law5=False)
    assert ok.projected_text.count("\n") < 180

    # Law 4 secret content rejected
    secret_patch = json.loads(json.dumps(patch_doc))
    secret_patch["operations"][0]["content"] = "Use sk-" + "b" * 24
    with pytest.raises(RetroPatchError) as exc:
        prepare_retro_patch(secret_patch, policy, require_law5=False)
    assert exc.value.error_code == "secret_leak_blocked"


def test_system_appendix_faithful_prefix_isolation_and_window_overflow(tmp_path: Path) -> None:
    messages = [{"role": "user", "content": "Solve."}]
    derived, indices = apply_system_appendix(messages, NEW_TEXT, old_target_text=OLD_TEXT)
    assert derived[0] == {"role": "system", "content": NEW_TEXT}
    assert derived[1] == {"role": "user", "content": "Solve."}
    assert indices == {0}
    # System message containing unique old segment -> replace only that segment
    sys_msgs = [
        {"role": "system", "content": "Prefix\n" + OLD_TEXT + "Suffix"},
        {"role": "user", "content": "x"},
    ]
    baseline, _ = apply_system_appendix(sys_msgs, OLD_TEXT, old_target_text=OLD_TEXT)
    candidate, _ = apply_system_appendix(sys_msgs, NEW_TEXT, old_target_text=OLD_TEXT)
    assert baseline[0]["content"] == sys_msgs[0]["content"]
    assert candidate[0]["content"] == "Prefix\n" + NEW_TEXT + "Suffix"
    assert baseline[1] == candidate[1] == sys_msgs[1]
    for bad in (
        [{"role": "user", "content": OLD_TEXT}],
        [{"role": "system", "content": OLD_TEXT + OLD_TEXT}],
        [{"role": "system", "content": "Never skip verification."}],
    ):
        with pytest.raises(SystemAppendixError):
            apply_system_appendix(bad, NEW_TEXT, old_target_text=OLD_TEXT)

    benchmark = DecisionPointBenchmark.model_validate(
        {**_benchmark("a" * 64, traces=("trace-retro-0001",)).model_dump(mode="json")}
    )
    cont_calls: list[list[dict[str, Any]]] = []
    sim_calls: list[list[dict[str, Any]]] = []
    judge_prompts: list[str] = []

    def cont(messages, max_tokens=None):
        cont_calls.append(messages)
        if len(cont_calls) % 2 == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "Read", "arguments": '{"file_path":"a"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        return {
            "choices": [{"message": {"content": "fixed answer", "tool_calls": []}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    def sim(messages, max_tokens=None):
        sim_calls.append(messages)
        return {
            "choices": [
                {"message": {"content": json.dumps({"status": "ok", "output": "file-body"})}}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5},
        }

    judge_prompts_holder: list[str] = []

    def judge_fn(prompt: str):
        judge_prompts_holder.append(prompt)
        return _judge_reply(False, None, 4, "fixed answer")

    rr = DecisionPointRolloutRunner(
        cont,
        sim,
        evaluated_model=MODEL,
        simulator_model=JUDGE,
        max_turns=2,
        observations_by_instance={},
        ledger=__import__(
            "agent_eval_workbench.datasets.decision_point", fromlist=["MiningBudgetLedger"]
        ).MiningBudgetLedger(1.0),
        offline=True,
        system_appendix=NEW_TEXT,
        old_system_segment=OLD_TEXT,
    )
    result = rr.run_instance(benchmark.instances[0])
    assert len(cont_calls) == 2
    cont_contents = [str(message.get("content") or "") for call in cont_calls for message in call]
    assert all(
        NEW_TEXT in contents
        for contents in (
            cont_contents_turn
            for cont_contents_turn in [
                "\n".join(str(m.get("content") or "") for m in call) for call in cont_calls
            ]
        )
    )
    assert all("Never skip verification." not in contents for contents in cont_contents)
    sim_texts = "\n".join(str(m.get("content") or "") for call in sim_calls for m in call)
    assert "Verify every tool result" not in sim_texts
    assert "Never skip verification." not in sim_texts
    payload = json.loads(sim_calls[0][1]["content"])
    assert payload["prefix_messages"] and "system" not in json.dumps(payload["prefix_messages"])
    assert result.rollout_turns and result.turn_usages
    judge = DualAxisDecisionPointJudge(judges=[("j", judge_fn)], seed=42, evaluated_model=MODEL)
    judge_prompts.clear()
    evaluation = judge.evaluate(
        benchmark,
        continuations=[result],
        max_turns=2,
        simulator_model=JUDGE,
    )
    assert evaluation.verdicts[0].verdict_status == "pass"
    assert judge_prompts_holder and "Verify every tool result" not in judge_prompts_holder[0]
    assert judge_prompts_holder and "Never skip verification." not in judge_prompts_holder[0]

    # No appendix -> exact legacy messages
    no_app = DecisionPointContinuationRunner(
        lambda messages, max_tokens=None: _response("ok"), offline=True
    )
    res = no_app.run_instance(benchmark.instances[0])
    assert res.usage is not None
    legacy_messages = _prefix_messages(benchmark.instances[0], SecretRedactor())
    assert legacy_messages == [{"role": "user", "content": "Solve task 0001."}]
    # Window overflow fail-closed (exit 2 via CLI / exception in runner)
    huge_appendix = "X" * 250_000 + "\n"
    with pytest.raises(SystemAppendixError):
        DecisionPointContinuationRunner(
            lambda messages, max_tokens=None: _response("ok"),
            offline=True,
            system_appendix=huge_appendix,
        ).run_instance(benchmark.instances[0])


def test_strict_cassette_exact_slots_and_fail_closed_mismatch(tmp_path: Path) -> None:
    from agent_eval_workbench.gateway import CassetteMismatchError
    from agent_eval_workbench.storage.cassette_source import load_cassette_source
    from agent_eval_workbench.storage.cassette_strict import StrictCassetteSession

    payload = _request_payload(MODEL, [{"role": "user", "content": "hello"}])
    sha = _sha_bytes(canonical_json(payload).encode("utf-8"))
    cassette = _write_json(
        tmp_path / "strict.json",
        {
            "exchanges": [
                {
                    "role": "baseline.continuation",
                    "turn_index": 1,
                    "occurrence_index": 0,
                    "request_sha256": sha,
                    "response": _response("answer"),
                }
            ]
        },
    )
    session = StrictCassetteSession(load_cassette_source(cassette))
    assert session.respond("baseline", "continuation", payload)["choices"]
    # Second identical request asks occurrence_index=1 -> zero slot reuse / fallback.
    with pytest.raises(CassetteMismatchError):
        session.respond("baseline", "continuation", payload)
    # Wrong arm role rejected.
    with pytest.raises(CassetteMismatchError):
        session.respond("candidate", "continuation", payload, {"turn_index": 1})
    # Short/model-only digests rejected at load.
    short = _write_json(
        tmp_path / "short.json",
        {
            "exchanges": [
                {
                    "role": "baseline.continuation",
                    "request_sha256": sha[:16],
                    "response": _response("x"),
                }
            ]
        },
    )
    with pytest.raises(CassetteMismatchError):
        StrictCassetteSession(load_cassette_source(short))
    # Wildcard-only cassette has no strict slots.
    wild = _write_json(tmp_path / "wild.json", {"responses": [_response("x")]})
    with pytest.raises(CassetteMismatchError):
        StrictCassetteSession(load_cassette_source(wild))


def test_eval_dp_system_appendix_cli_injection_overflow_and_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    case = _case(tmp_path)
    appendix = tmp_path / "appendix.md"
    appendix.write_text(NEW_TEXT, encoding="utf-8")
    bodies = [
        {"choices": [{"message": {"content": "ok", "tool_calls": []}}]},
        {"choices": [{"message": {"content": "ok", "tool_calls": []}}]},
        {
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
                        ),
                        "tool_calls": [],
                    }
                }
            ]
        },
        {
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
                        ),
                        "tool_calls": [],
                    }
                }
            ]
        },
    ]
    wildcard = _write_json(tmp_path / "wild.json", {"responses": bodies})
    base_args = [
        "eval-dp",
        "--benchmark",
        str(case["benchmark_path"]),
        "--model",
        MODEL,
        "--judge-model",
        JUDGE,
        "--offline",
        "--cassette",
        str(wildcard),
    ]
    out = tmp_path / "with_app.json"
    res = _invoke([*base_args, "--out", str(out), "--system-appendix", str(appendix)])
    assert res.exit_code == 0, res.output
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert "system_appendix" not in doc
    huge = tmp_path / "huge.md"
    huge.write_text("X" * 250_000 + "\n", encoding="utf-8")
    overflow = _invoke(
        [*base_args, "--out", str(tmp_path / "overflow.json"), "--system-appendix", str(huge)]
    )
    assert overflow.exit_code == 2
    assert "system_appendix_overflow" in overflow.output
    alias_target = tmp_path / "same.json"
    alias_target.write_text(NEW_TEXT, encoding="utf-8")
    alias = _invoke(
        [*base_args, "--out", str(alias_target), "--system-appendix", str(alias_target)]
    )
    assert alias.exit_code == 2
    assert alias_target.read_text(encoding="utf-8") == NEW_TEXT


def test_codex_r1_security_regressions(tmp_path: Path) -> None:
    import os

    from agent_eval_workbench.analysis.retro_apply import _write_backup
    from agent_eval_workbench.analysis.retro_policy import (
        read_system_appendix,
        validate_out_evidence_path,
    )
    from agent_eval_workbench.evaluation.decision_point_appendix import (
        window_messages_preserving_appendix,
    )

    case = _case(tmp_path)
    ws = case["workspace"]
    # P1-2: policy or registry inside workspace_root is rejected
    inside_reg = ws / "reg.db"
    inside_policy_doc = _policy_doc(ws, inside_reg, allowlist=["CLAUDE.md"])
    inside_policy = _write_json(ws / "operator_policy.json", inside_policy_doc)
    with pytest.raises(RetroPatchError) as exc:
        load_operator_policy(inside_policy)
    assert exc.value.error_code == "policy_inside_workspace"

    outside_reg_policy = _write_json(
        tmp_path / "control" / "bad_reg_policy.json", inside_policy_doc
    )
    with pytest.raises(RetroPatchError) as exc:
        load_operator_policy(outside_reg_policy)
    assert exc.value.error_code == "registry_inside_workspace"

    # P1-3: MCP root_dir rejects policy pointing to sibling workspace
    mcp_root = tmp_path / "mcp_root"
    mcp_root.mkdir()
    copied_policy = _write_json(
        mcp_root / "operator_policy.json",
        json.loads(case["policy"].read_text(encoding="utf-8")),
    )
    copied_patch = _write_json(
        mcp_root / "patch.json", json.loads(case["patch_path"].read_text(encoding="utf-8"))
    )
    copied_bundle = _write_json(
        mcp_root / "bundle.json", json.loads(case["bundle"].read_text(encoding="utf-8"))
    )
    copied_bench = _write_json(
        mcp_root / "bench.json", json.loads(case["benchmark_path"].read_text(encoding="utf-8"))
    )
    res = validate_retro_patch_tool(
        str(copied_patch),
        str(copied_policy),
        str(copied_bundle),
        str(copied_bench),
        root_dir=mcp_root,
    )
    assert res["status"] == "error" and res["error_code"] == "path_outside_root"

    # P1-4: appendix and out-evidence outside workspace_root rejected
    outside_file = tmp_path / "outside.md"
    outside_file.write_text("safe text\n", encoding="utf-8")
    with pytest.raises(RetroPatchError) as exc:
        read_system_appendix(outside_file, workspace_root=ws)
    assert exc.value.error_code == "path_outside_root"
    with pytest.raises(RetroPatchError) as exc:
        validate_out_evidence_path(tmp_path / "outside_ev.json", workspace_root=ws)
    assert exc.value.error_code == "path_outside_root"

    # P1-5: hardlink at backup name is rejected without modifying victim inode
    victim = ws / "README.md"
    victim.write_text("victim original bytes\n", encoding="utf-8")
    backup = ws / ".CLAUDE.md.retro.bak"
    os.link(victim, backup)
    with pytest.raises(RetroPatchError) as exc:
        _write_backup(case["target"], b"target old bytes\n")
    assert exc.value.error_code == "backup_hardlink_not_allowed"
    assert victim.read_text(encoding="utf-8") == "victim original bytes\n"

    # P2-1: short old-target reference (< 12 chars) rejected as partial match
    with pytest.raises(SystemAppendixError):
        apply_system_appendix(
            [{"role": "system", "content": "Common policy"}, {"role": "user", "content": "Never."}],
            "Always verify.\n",
            old_target_text="Never.\n",
        )

    # P2-2: leading system message ordering preserved on overflow (or raises overflow)
    msgs = [
        {"role": "system", "content": "COMMON SYSTEM POLICY"},
        {"role": "system", "content": "APPENDIX FULL TEXT"},
        {"role": "user", "content": "old " * 40},
        {"role": "user", "content": "latest"},
    ]
    windowed = window_messages_preserving_appendix(msgs, {1}, max_chars=220)
    assert windowed[0]["content"] == "COMMON SYSTEM POLICY"
    assert windowed[1]["content"] == "APPENDIX FULL TEXT"
    with pytest.raises(SystemAppendixError):
        window_messages_preserving_appendix(msgs, {1}, max_chars=40)
