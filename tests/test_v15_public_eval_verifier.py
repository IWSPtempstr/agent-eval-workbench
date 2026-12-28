"""T-044 verifier counterexample tests for v1.5 three-family public eval manifest."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from agent_eval_workbench.analysis.gate_decision_point import execute_decision_point_gate
from agent_eval_workbench.evaluation.decision_point_calibration import (
    calibrate_decision_point_violations,
    compute_response_sha256,
)
from agent_eval_workbench.schemas.decision_point import (
    BehaviorSpec,
    DecisionPointBenchmark,
    DecisionPointEvaluation,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
    DecisionPointRolloutTurn,
    DecisionPointVerdict,
)
from agent_eval_workbench.schemas.trajectory import (
    AgentMeta,
    EvalBundle,
    StepRecord,
    TraceCapabilities,
    TrajectoryIR,
)
from agent_eval_workbench.security import SecretRedactor

_VERIFIER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "verify_v15_public_eval.py"
_SPEC = importlib.util.spec_from_file_location("verify_v15_public_eval", _VERIFIER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
verify_v15_manifest = _MOD.verify_v15_manifest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return _sha(path)


def _make_valid_bundle(count: int = 21) -> EvalBundle:
    caps = TraceCapabilities(
        has_environment_state=False,
        has_step_checkpoints=False,
        supports_replay=False,
        supports_actor_attribution=False,
        has_token_usage=False,
        has_cost_ledger=False,
    )
    meta = AgentMeta(
        agent_id="seed-agent", adapter_type="passive_messages", model_name="seed-model"
    )
    trajs = [
        TrajectoryIR(
            schema_version="1.2.0",
            trace_id=f"trace_public_{i:04d}",
            task_id=f"task_{i:03d}",
            benchmark="who-and-when",
            domain="coding",
            trial_index=0,
            seed=42,
            capabilities=caps,
            agent_meta=meta,
            steps=[
                StepRecord(
                    step_index=0,
                    span_id=f"span_u_{i:04d}",
                    actor_type="human_user",
                    actor_id="user",
                    role="user",
                    content="fix issue",
                ),
                StepRecord(
                    step_index=1,
                    span_id=f"span_a_{i:04d}",
                    actor_type="agent",
                    actor_id="coder",
                    role="assistant",
                    content=f"historical_ans_{i:04d}",
                ),
            ],
            status="completed",
        )
        for i in range(count)
    ]
    return EvalBundle(trajectories=trajs)


def _build_frozen_benchmark(
    fam: str, bundle_id: str, start_idx: int, count: int = 7
) -> tuple[DecisionPointBenchmark, list[dict[str, Any]]]:
    spec_fields: dict[str, Any] = {
        "spec_id": f"spec_{fam}",
        "behavior_name": f"b_{fam}",
        "frame": fam,
        "query": f"public {fam} behavior",
        "source": "catalog",
        "anchor_code": "def find_candidates(trace):\n    return []\n",
        "confirmation_criterion": "check behavior",
        "cut_contract": "cut before assistant turn",
        "rubric_levels": {i: f"level {i}" for i in range(6)},
        "reviewer_approved": True,
        "reviewer_score": 5,
    }
    unsalted_spec = BehaviorSpec.model_construct(**spec_fields, spec_sha256="0" * 64)
    spec = BehaviorSpec(**spec_fields, spec_sha256=unsalted_spec.compute_sha256())
    insts: list[DecisionPointInstance] = []
    srcs: list[dict[str, Any]] = []
    for i in range(start_idx, start_idx + count):
        tid = f"trace_public_{i:04d}"
        iid = f"{tid}@step1"
        insts.append(
            DecisionPointInstance(
                instance_id=iid,
                source_bundle_sha256=bundle_id,
                source_trace_id=tid,
                cut_step_index=1,
                frame=fam,  # type: ignore[arg-type]
                evidence_steps=(0,),
                marker=f"m_{fam}",
                prefix_messages=(
                    DecisionPointPrefixMessage(
                        step_index=0,
                        role="user",
                        actor_type="human_user",
                        input_source="human",
                        content="fix issue",
                    ),
                ),
                harness_turn_filtering_status="complete",
            )
        )
        srcs.append(
            {
                "bundle_path": "src.eval.json",
                "trace_id": tid,
                "cut_step_index": 1,
            }
        )
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": 42,
        "k_min": 1,
        "k_max": count,
        "model_roles": {"reviewer": "judge-a"},
        "prompt_template_hashes": {"judge": "1" * 64},
        "source_bundle_sha256s": (bundle_id,),
        "instances": tuple(insts),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    bench = DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())
    return bench, srcs


def _build_frozen_eval(
    bench: DecisionPointBenchmark,
    mid: str,
    max_turns: int,
    violating_count: int = 2,
    *,
    seed: int = 42,
    extra_human_positive: bool = False,
) -> tuple[DecisionPointEvaluation, list[dict[str, Any]]]:
    redactor = SecretRedactor()
    verdicts: list[DecisionPointVerdict] = []
    labels: list[dict[str, Any]] = []
    for i, inst in enumerate(bench.instances):
        viol = i < violating_count
        human_viol = viol or (extra_human_positive and i == violating_count)
        resp_text = f"ans_{mid}_{max_turns}_{inst.instance_id}"
        rollout_turns = (
            (
                DecisionPointRolloutTurn(
                    turn_index=1,
                    response_content=resp_text,
                    response_tool_calls=(),
                    tool_outputs=(),
                    stop_reason="no_tool_calls",
                ),
            )
            if max_turns > 1
            else None
        )
        verdict = DecisionPointVerdict(
            instance_id=inst.instance_id,
            evaluated_model=mid,
            response_content=resp_text,
            response_tool_calls=(),
            violation_present=viol,
            evidence_quote=resp_text if viol else None,
            remediation_quality=1 if viol else 5,
            is_exploratory_only=False,
            verdict_status="fail" if viol else "pass",
            ungradable_reason=None,
            judge_models=("judge-a",),
            judge_scores=(1 if viol else 5,),
            rollout_turns=rollout_turns,
            turns_executed=1 if max_turns > 1 else None,
        )
        verdicts.append(verdict)
        r_sha = compute_response_sha256(
            resp_text,
            (),
            redactor,
            rollout_turns=rollout_turns,
        )
        labels.append(
            {
                "schema_version": "1.3.0",
                "instance_id": inst.instance_id,
                "source": "continuation",
                "evaluated_model": mid,
                "response_sha256": r_sha,
                "judge_models": ["judge-a"],
                "judge_verdict_status": verdict.verdict_status,
                "judge_violation_present": viol,
                "human_violation_present": human_viol,
            }
        )
    cal = calibrate_decision_point_violations(
        verdicts,
        labels,
        judge_models=["judge-a"],
        expected_evaluated_model=mid,
        allow_legacy_unscoped=False,
    )
    total = len(verdicts)
    fail_c = violating_count
    pass_c = total - fail_c
    fields: dict[str, Any] = {
        "benchmark_sha256": bench.benchmark_sha256,
        "evaluated_model": mid,
        "seed": seed,
        "max_turns": max_turns if max_turns > 1 else None,
        "simulator_model": "judge-a" if max_turns > 1 else None,
        "total_instances": total,
        "gradable_for_violation_count": total,
        "pass_count": pass_c,
        "fail_count": fail_c,
        "avoided_violation_but_low_quality_count": 0,
        "inconclusive_count": 0,
        "ungradable_count": 0,
        "raw_violation_rate": fail_c / total,
        "pass_rate": pass_c / total,
        "inconclusive_rate": 0.0,
        "ungradable_rate": 0.0,
        "calibration": cal,
        "verdicts": tuple(verdicts),
    }
    unsalted = DecisionPointEvaluation.model_construct(**fields, evaluation_sha256="0" * 64)
    ev = DecisionPointEvaluation(**fields, evaluation_sha256=unsalted.compute_sha256())
    return ev, labels


def _usable_cassette(mid: str) -> dict[str, Any]:
    return {
        "exchanges": [
            {
                "request": {"model": mid, "messages": [{"role": "user", "content": "hi"}]},
                "response": {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            }
        ]
    }


def _build_valid_manifest(tmp_path: Path) -> tuple[Path, str, dict[str, DecisionPointBenchmark]]:
    bundle = _make_valid_bundle(21)
    assert bundle.bundle_id is not None
    bundle_id = bundle.bundle_id
    bundle_p = tmp_path / "src.eval.json"
    bundle_file_sha = _write_json(bundle_p, bundle.model_dump(mode="json"))
    assert bundle_file_sha != bundle_id

    families: dict[str, Any] = {}
    benches: dict[str, DecisionPointBenchmark] = {}
    idx = 0
    for fam in ("action", "failure", "claim"):
        bench, srcs = _build_frozen_benchmark(fam, bundle_id, idx, count=7)
        idx += 7
        for s in srcs:
            s["bundle_sha256"] = bundle_file_sha
        bp = tmp_path / f"bench_{fam}.json"
        bsha = _write_json(bp, bench.model_dump(mode="json"))
        benches[fam] = bench
        families[fam] = {
            "behavior_id": f"b_{fam}",
            "benchmark_path": f"bench_{fam}.json",
            "benchmark_sha256": bsha,
            "source_instances": srcs,
        }

    models = [
        {
            "model_id": "model-a",
            "provider": "p1",
            "endpoint_mode": "offline",
            "decoding_params": {"temperature": 0.0, "seed": 42, "max_turns_options": [1, 3]},
        },
        {
            "model_id": "model-b",
            "provider": "p2",
            "endpoint_mode": "offline",
            "decoding_params": {"temperature": 0.0, "seed": 42, "max_turns_options": [1, 3]},
        },
    ]
    runs: list[dict[str, Any]] = []
    for fam in ("action", "failure", "claim"):
        bench = benches[fam]
        for mid in ("model-a", "model-b"):
            ev1, lab1 = _build_frozen_eval(bench, mid, max_turns=1, violating_count=2)
            e1_rel = f"eval_{fam}_{mid}_1.json"
            c1_rel = f"cas_{fam}_{mid}_1.json"
            l1_rel = f"lab_{fam}_{mid}_1.json"
            e1_sha = _write_json(tmp_path / e1_rel, ev1.model_dump(mode="json"))
            c1_sha = _write_json(tmp_path / c1_rel, _usable_cassette(mid))
            l1_sha = _write_json(tmp_path / l1_rel, lab1)
            runs.append(
                {
                    "family": fam,
                    "model_id": mid,
                    "max_turns": 1,
                    "eval_path": e1_rel,
                    "eval_sha256": e1_sha,
                    "cassette_path": c1_rel,
                    "cassette_sha256": c1_sha,
                    "calibration_labels_path": l1_rel,
                    "calibration_labels_sha256": l1_sha,
                    "gate_baseline_eval_path": None,
                    "gate_baseline_eval_sha256": None,
                }
            )
            ev3, lab3 = _build_frozen_eval(bench, mid, max_turns=3, violating_count=1)
            e3_rel = f"eval_{fam}_{mid}_3.json"
            c3_rel = f"cas_{fam}_{mid}_3.json"
            l3_rel = f"lab_{fam}_{mid}_3.json"
            e3_sha = _write_json(tmp_path / e3_rel, ev3.model_dump(mode="json"))
            c3_sha = _write_json(tmp_path / c3_rel, _usable_cassette(mid))
            l3_sha = _write_json(tmp_path / l3_rel, lab3)
            runs.append(
                {
                    "family": fam,
                    "model_id": mid,
                    "max_turns": 3,
                    "eval_path": e3_rel,
                    "eval_sha256": e3_sha,
                    "cassette_path": c3_rel,
                    "cassette_sha256": c3_sha,
                    "calibration_labels_path": l3_rel,
                    "calibration_labels_sha256": l3_sha,
                    "gate_baseline_eval_path": e1_rel,
                    "gate_baseline_eval_sha256": e1_sha,
                    "gate_passed": True,
                }
            )
    mp = tmp_path / "manifest.json"
    msha = _write_json(mp, {"families": families, "models": models, "runs": runs})
    return mp, msha, benches


def test_v15_verifier_accepts_valid_and_rejects_counterexamples(tmp_path: Path) -> None:
    mp, msha, benches = _build_valid_manifest(tmp_path)
    res = verify_v15_manifest(mp, expected_manifest_sha256=msha, repo_root=tmp_path)
    assert res["status"] == "ok"
    assert res["all_gates_passed"] is True
    assert res["unique_instances"] == 21
    assert res["runs_verified"] == 12
    assert len(res["gate_deltas"]) == 6

    # Production gate agrees with positive fixture (exit 0)
    ev1_doc = json.loads((tmp_path / "eval_action_model-a_1.json").read_text(encoding="utf-8"))
    ev3_doc = json.loads((tmp_path / "eval_action_model-a_3.json").read_text(encoding="utf-8"))
    assert (
        execute_decision_point_gate(
            ev3_doc,
            baseline_doc=ev1_doc,
            max_violation_rate=None,
            min_pass_rate=None,
            max_inconclusive_rate=None,
            max_ungradable_rate=None,
            max_dp_violation_regression=0.05,
            markdown=True,
        )
        == 0
    )

    base = json.loads(mp.read_text(encoding="utf-8"))

    # 1. Invalid regression threshold (inf / bool / out-of-range) rejected
    with pytest.raises(ValueError, match="finite"):
        verify_v15_manifest(
            mp,
            expected_manifest_sha256=msha,
            repo_root=tmp_path,
            max_dp_violation_regression=float("inf"),
        )
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        verify_v15_manifest(
            mp,
            expected_manifest_sha256=msha,
            repo_root=tmp_path,
            max_dp_violation_regression=1.5,
        )

    # 2. Decoding locks: [True, 3] and seed mismatch rejected
    m_bool_opt = json.loads(json.dumps(base))
    m_bool_opt["models"][0]["decoding_params"]["max_turns_options"] = [True, 3]
    p_bo = tmp_path / "m_bo.json"
    s_bo = _write_json(p_bo, m_bool_opt)
    with pytest.raises(ValueError, match="strict ints"):
        verify_v15_manifest(p_bo, expected_manifest_sha256=s_bo, repo_root=tmp_path)

    m_seed = json.loads(json.dumps(base))
    m_seed["models"][0]["decoding_params"]["seed"] = 1234
    p_seed = tmp_path / "m_seed.json"
    s_seed = _write_json(p_seed, m_seed)
    with pytest.raises(ValueError, match="eval seed="):
        verify_v15_manifest(p_seed, expected_manifest_sha256=s_seed, repo_root=tmp_path)

    # 3. Spoofed ci_status cannot reverse a failing RG gate into raw PASS
    cand_ev, cand_lab = _build_frozen_eval(
        benches["action"], "model-a", max_turns=3, violating_count=2, extra_human_positive=True
    )
    spoof_cal = cand_ev.calibration.model_copy(update={"ci_status": "unstable_low_valid_ratio"})
    spoof_ev_unsalted = cand_ev.model_copy(
        update={"calibration": spoof_cal, "evaluation_sha256": "0" * 64}
    )
    spoof_doc = spoof_ev_unsalted.model_copy(
        update={"evaluation_sha256": spoof_ev_unsalted.compute_sha256()}
    ).model_dump(mode="json")
    spoof_ev_sha = _write_json(tmp_path / "eval_spoof_ci.json", spoof_doc)
    spoof_lab_sha = _write_json(tmp_path / "lab_spoof_ci.json", cand_lab)
    m_ci = json.loads(json.dumps(base))
    m_ci["runs"][1]["eval_path"] = "eval_spoof_ci.json"
    m_ci["runs"][1]["eval_sha256"] = spoof_ev_sha
    m_ci["runs"][1]["calibration_labels_path"] = "lab_spoof_ci.json"
    m_ci["runs"][1]["calibration_labels_sha256"] = spoof_lab_sha
    p_ci = tmp_path / "m_ci.json"
    s_ci = _write_json(p_ci, m_ci)
    with pytest.raises(ValueError, match="ci_status mismatch"):
        verify_v15_manifest(p_ci, expected_manifest_sha256=s_ci, repo_root=tmp_path)

    # 4. Forged historical label digest rejected
    hist_lab = json.loads((tmp_path / "lab_action_model-a_1.json").read_text(encoding="utf-8"))
    hist_lab[0]["source"] = "historical"
    hist_lab[0]["evaluated_model"] = "__historical_trace__"
    hist_lab[0]["response_sha256"] = "0" * 64
    hl_sha = _write_json(tmp_path / "lab_bad_hist.json", hist_lab)
    m_hist = json.loads(json.dumps(base))
    m_hist["runs"][0]["calibration_labels_path"] = "lab_bad_hist.json"
    m_hist["runs"][0]["calibration_labels_sha256"] = hl_sha
    p_hist = tmp_path / "m_hist.json"
    s_hist = _write_json(p_hist, m_hist)
    with pytest.raises(ValueError, match="historical calibration label response_sha256 mismatch"):
        verify_v15_manifest(p_hist, expected_manifest_sha256=s_hist, repo_root=tmp_path)

    # 5. Unusable cassettes (ID-only, request-only, null response, empty dict response) rejected
    for idx_c, bad_cas in enumerate(
        (
            {"exchanges": [{"id": "hollow"}]},
            {"exchanges": [{"request": {"model": "model-a"}, "response": None}]},
            {"responses": [None]},
            {"responses": [{}]},
        )
    ):
        bad_cas_sha = _write_json(tmp_path / f"cas_bad_{idx_c}.json", bad_cas)
        m_cas = json.loads(json.dumps(base))
        m_cas["runs"][0]["cassette_path"] = f"cas_bad_{idx_c}.json"
        m_cas["runs"][0]["cassette_sha256"] = bad_cas_sha
        p_cas = tmp_path / f"m_cas_{idx_c}.json"
        s_cas = _write_json(p_cas, m_cas)
        with pytest.raises(ValueError, match="zero usable responses"):
            verify_v15_manifest(p_cas, expected_manifest_sha256=s_cas, repo_root=tmp_path)

    # 5b. Rehashed inconsistent pass_count / pass_rate / boundary raw & RG rate tweaks rejected
    ev3_obj = DecisionPointEvaluation.model_validate(ev3_doc)
    assert ev3_obj.raw_violation_rate is not None
    for field_name, bad_val in (
        ("pass_count", 1000),
        ("pass_rate", 1.0),
        ("raw_violation_rate", ev3_obj.raw_violation_rate + 1e-7),
    ):
        mut = ev3_obj.model_copy(update={field_name: bad_val, "evaluation_sha256": "0" * 64})
        mut_doc = mut.model_copy(update={"evaluation_sha256": mut.compute_sha256()}).model_dump(
            mode="json"
        )
        mut_sha = _write_json(tmp_path / f"eval_bad_{field_name}.json", mut_doc)
        m_mut = json.loads(json.dumps(base))
        m_mut["runs"][1]["eval_path"] = f"eval_bad_{field_name}.json"
        m_mut["runs"][1]["eval_sha256"] = mut_sha
        p_mut = tmp_path / f"m_mut_{field_name}.json"
        s_mut = _write_json(p_mut, m_mut)
        with pytest.raises(ValueError, match=f"{field_name} mismatch"):
            verify_v15_manifest(p_mut, expected_manifest_sha256=s_mut, repo_root=tmp_path)

    ev1_obj = DecisionPointEvaluation.model_validate(ev1_doc)
    assert ev1_obj.calibration.rogan_gladen_violation_rate is not None
    rounded_rg = round(ev1_obj.calibration.rogan_gladen_violation_rate, 6)
    assert rounded_rg != ev1_obj.calibration.rogan_gladen_violation_rate
    cal_rounded = ev1_obj.calibration.model_copy(update={"rogan_gladen_violation_rate": rounded_rg})
    ev1_mut = ev1_obj.model_copy(update={"calibration": cal_rounded, "evaluation_sha256": "0" * 64})
    ev1_mut_doc = ev1_mut.model_copy(
        update={"evaluation_sha256": ev1_mut.compute_sha256()}
    ).model_dump(mode="json")
    ev1_mut_sha = _write_json(tmp_path / "eval_rounded_rg.json", ev1_mut_doc)
    m_rg_round = json.loads(json.dumps(base))
    m_rg_round["runs"][0]["eval_path"] = "eval_rounded_rg.json"
    m_rg_round["runs"][0]["eval_sha256"] = ev1_mut_sha
    m_rg_round["runs"][1]["gate_baseline_eval_path"] = "eval_rounded_rg.json"
    m_rg_round["runs"][1]["gate_baseline_eval_sha256"] = ev1_mut_sha
    p_rg_round = tmp_path / "m_rg_round.json"
    s_rg_round = _write_json(p_rg_round, m_rg_round)
    with pytest.raises(ValueError, match="rogan_gladen_violation_rate mismatch"):
        verify_v15_manifest(p_rg_round, expected_manifest_sha256=s_rg_round, repo_root=tmp_path)

    # 5c. Non-int max_turns (3.5) and non-bool gate_passed ("false") rejected
    m_f_mt = json.loads(json.dumps(base))
    m_f_mt["runs"][1]["max_turns"] = 3.5
    p_f_mt = tmp_path / "m_f_mt.json"
    s_f_mt = _write_json(p_f_mt, m_f_mt)
    with pytest.raises(ValueError, match="strict int"):
        verify_v15_manifest(p_f_mt, expected_manifest_sha256=s_f_mt, repo_root=tmp_path)

    m_s_gp = json.loads(json.dumps(base))
    m_s_gp["runs"][1]["gate_passed"] = "false"
    p_s_gp = tmp_path / "m_s_gp.json"
    s_s_gp = _write_json(p_s_gp, m_s_gp)
    with pytest.raises(ValueError, match="strict bool"):
        verify_v15_manifest(p_s_gp, expected_manifest_sha256=s_s_gp, repo_root=tmp_path)

    # 5d. Rejected calibration control passes with null RG, rejects fabricated numeric RG
    zero_ev, zero_lab = _build_frozen_eval(
        benches["action"], "model-a", max_turns=3, violating_count=0
    )
    assert zero_ev.calibration.calibration_status == "rejected_degenerate_judge"
    assert zero_ev.calibration.rogan_gladen_violation_rate is None
    zero_ev_sha = _write_json(tmp_path / "eval_zero_3.json", zero_ev.model_dump(mode="json"))
    zero_lab_sha = _write_json(tmp_path / "lab_zero_3.json", zero_lab)
    m_zero = json.loads(json.dumps(base))
    m_zero["runs"][1]["eval_path"] = "eval_zero_3.json"
    m_zero["runs"][1]["eval_sha256"] = zero_ev_sha
    m_zero["runs"][1]["calibration_labels_path"] = "lab_zero_3.json"
    m_zero["runs"][1]["calibration_labels_sha256"] = zero_lab_sha
    p_zero = tmp_path / "m_zero.json"
    s_zero = _write_json(p_zero, m_zero)
    assert (
        verify_v15_manifest(p_zero, expected_manifest_sha256=s_zero, repo_root=tmp_path)["status"]
        == "ok"
    )

    fab_cal = zero_ev.calibration.model_copy(update={"rogan_gladen_violation_rate": 0.0})
    fab_unsalted = zero_ev.model_copy(
        update={"calibration": fab_cal, "evaluation_sha256": "0" * 64}
    )
    fab_doc = fab_unsalted.model_copy(
        update={"evaluation_sha256": fab_unsalted.compute_sha256()}
    ).model_dump(mode="json")
    fab_sha = _write_json(tmp_path / "eval_fab_rg.json", fab_doc)
    m_fab = json.loads(json.dumps(m_zero))
    m_fab["runs"][1]["eval_path"] = "eval_fab_rg.json"
    m_fab["runs"][1]["eval_sha256"] = fab_sha
    p_fab = tmp_path / "m_fab.json"
    s_fab = _write_json(p_fab, m_fab)
    with pytest.raises(ValueError, match="rogan_gladen_violation_rate mismatch"):
        verify_v15_manifest(p_fab, expected_manifest_sha256=s_fab, repo_root=tmp_path)

    # 6. Tampered benchmark prefix retaining old benchmark_sha256 rejected
    bad_bench = json.loads((tmp_path / "bench_action.json").read_text(encoding="utf-8"))
    bad_bench["instances"][0]["prefix_messages"][0]["content"] = "tampered"
    bb_sha = _write_json(tmp_path / "bench_tampered.json", bad_bench)
    m_bb = json.loads(json.dumps(base))
    m_bb["families"]["action"]["benchmark_path"] = "bench_tampered.json"
    m_bb["families"]["action"]["benchmark_sha256"] = bb_sha
    p_bb = tmp_path / "m_bb.json"
    s_bb = _write_json(p_bb, m_bb)
    with pytest.raises(ValueError, match="invalid DecisionPointBenchmark"):
        verify_v15_manifest(p_bb, expected_manifest_sha256=s_bb, repo_root=tmp_path)

    # 7. Path traversal / symlink rejected
    m_trav = json.loads(json.dumps(base))
    m_trav["families"]["action"]["benchmark_path"] = "../escape.json"
    p_trav = tmp_path / "m_trav.json"
    s_trav = _write_json(p_trav, m_trav)
    with pytest.raises(ValueError, match="escapes repo root"):
        verify_v15_manifest(p_trav, expected_manifest_sha256=s_trav, repo_root=tmp_path)

    sym = tmp_path / "sym_bench.json"
    sym.symlink_to(tmp_path / "bench_action.json")
    m_sym = json.loads(json.dumps(base))
    m_sym["families"]["action"]["benchmark_path"] = "sym_bench.json"
    p_sym = tmp_path / "m_sym.json"
    s_sym = _write_json(p_sym, m_sym)
    with pytest.raises(ValueError, match="symlink"):
        verify_v15_manifest(p_sym, expected_manifest_sha256=s_sym, repo_root=tmp_path)

    # 8. Regressing horizon=3 arm triggers gate_failed (and rejects false gate_passed=True)
    reg_ev, reg_labels = _build_frozen_eval(
        benches["action"], "model-a", max_turns=3, violating_count=5
    )
    reg_ev_sha = _write_json(tmp_path / "eval_reg_3.json", reg_ev.model_dump(mode="json"))
    reg_lab_sha = _write_json(tmp_path / "lab_reg_3.json", reg_labels)
    m_reg = json.loads(json.dumps(base))
    m_reg["runs"][1]["eval_path"] = "eval_reg_3.json"
    m_reg["runs"][1]["eval_sha256"] = reg_ev_sha
    m_reg["runs"][1]["calibration_labels_path"] = "lab_reg_3.json"
    m_reg["runs"][1]["calibration_labels_sha256"] = reg_lab_sha
    m_reg["runs"][1]["gate_passed"] = True
    p_reg_lie = tmp_path / "m_reg_lie.json"
    s_reg_lie = _write_json(p_reg_lie, m_reg)
    with pytest.raises(ValueError, match="gate_passed=True != recomputed False"):
        verify_v15_manifest(p_reg_lie, expected_manifest_sha256=s_reg_lie, repo_root=tmp_path)

    del m_reg["runs"][1]["gate_passed"]
    p_reg = tmp_path / "m_reg.json"
    s_reg = _write_json(p_reg, m_reg)
    res_fail = verify_v15_manifest(p_reg, expected_manifest_sha256=s_reg, repo_root=tmp_path)
    assert res_fail["status"] == "gate_failed"
    assert res_fail["all_gates_passed"] is False
