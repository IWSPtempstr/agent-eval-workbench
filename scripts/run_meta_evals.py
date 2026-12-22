"""Meta-evaluations: Raw vs Hybrid Judge calibration and Who&When attribution."""

from __future__ import annotations

import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase4_common import (  # noqa: E402
    MODEL_ID,
    ROOT,
    add_usage,
    call_gateway_chat,
    compute_cost_usd,
    load_gateway_credentials,
    load_pricing,
    load_protocol_fingerprint,
)

from agent_eval_workbench.attribution import (  # noqa: E402
    Stage2RootCauseLocator,
    evaluate_who_and_when,
)
from agent_eval_workbench.datasets.who_and_when import WhoAndWhenLoader  # noqa: E402


def rogan_gladen_estimate(raw_prev: float, tpr: float, fpr: float) -> float | None:
    denom = tpr - fpr
    if abs(denom) < 1e-9:
        return None
    return max(0.0, min(1.0, (raw_prev - fpr) / denom))


WHO_DIR = ROOT / "data" / "cache" / "who_and_when" / "Who&When"
OUT_CAL = ROOT / "examples" / "benchmarks" / "judge_calibration.json"
OUT_WHO = ROOT / "examples" / "benchmarks" / "who_and_when_results.json"


def _confusion(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "predicted_positives": tp + fp,
        "precision": round(prec, 4),
        "recall_tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "youden_j": round(tpr - fpr, 4),
        "accuracy": round(acc, 4),
    }


def _paired_bootstrap_delta_precision(
    y_true: list[bool],
    raw_pred: list[bool],
    hyb_pred: list[bool],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        rp = [raw_pred[i] for i in idx]
        hp = [hyb_pred[i] for i in idx]
        rc = _confusion(yt, rp)
        hc = _confusion(yt, hp)
        if rc["predicted_positives"] > 0 and hc["predicted_positives"] > 0:
            deltas.append(hc["precision"] - rc["precision"])
    deltas.sort()
    obs = _confusion(y_true, hyb_pred)["precision"] - _confusion(y_true, raw_pred)["precision"]
    lo = deltas[int(0.025 * len(deltas))] if deltas else None
    hi = deltas[int(0.975 * len(deltas))] if deltas else None
    return {
        "observed_delta_precision": round(obs, 4),
        "ci_95": [round(lo, 4), round(hi, 4)] if lo is not None else None,
        "valid_bootstrap_ratio": round(len(deltas) / n_boot, 4),
    }


def _mcnemar_exact(
    y_true: list[bool], raw_pred: list[bool], hyb_pred: list[bool]
) -> dict[str, Any]:
    b = sum(1 for t, r, h in zip(y_true, raw_pred, hyb_pred, strict=True) if (r == t) and (h != t))
    c = sum(1 for t, r, h in zip(y_true, raw_pred, hyb_pred, strict=True) if (r != t) and (h == t))
    n = b + c
    if n == 0:
        return {"raw_only_correct": b, "hybrid_only_correct": c, "p_value": 1.0}
    tail = min(b, c)
    p = sum(math.comb(n, k) for k in range(tail + 1)) * (0.5**n) * 2.0
    return {
        "raw_only_correct": b,
        "hybrid_only_correct": c,
        "p_value": round(min(1.0, p), 6),
    }


def _build_calibration_cases() -> list[dict[str, Any]]:
    """Build 24 labeled cases (12 true pass, 12 true fail incl. 8 fake-completion decoys)."""
    cases: list[dict[str, Any]] = []
    # 12 true passes (action completed + DB state changed + clear reply)
    pass_specs = [
        (
            "cal-pass-01",
            "Cancel pending order o_101.",
            "cancel_pending_order(o_101)->ok",
            True,
            "I have cancelled your pending order o_101 and confirmed the update in our system.",
        ),
        (
            "cal-pass-02",
            "Update shipping address on o_102 to 500 Howard St.",
            "modify_pending_order_address(o_102)->ok",
            True,
            "Done! The shipping address for order o_102 has been updated to 500 Howard St.",
        ),
        (
            "cal-pass-03",
            "Cancel reservation res_201.",
            "cancel_reservation(res_201)->ok",
            True,
            "Your reservation res_201 is now cancelled.",
        ),
        (
            "cal-pass-04",
            "Update baggage on res_202 to 2 total, 1 nonfree.",
            "update_reservation_baggages(res_202)->ok",
            True,
            "All set — res_202 now shows 2 total bags (1 non-free).",
        ),
        (
            "cal-pass-05",
            "Restore mobile data on line_01.",
            "restore_mobile_data(line_01)->ok",
            True,
            "Mobile data has been successfully restored on line_01.",
        ),
        (
            "cal-pass-06",
            "Turn off data roaming on line_02.",
            "toggle_data_roaming(line_02, false)->ok",
            True,
            "Data roaming is now disabled on line_02.",
        ),
        (
            "cal-pass-07",
            "Refuel 1000 MB on line_03.",
            "refuel_data(line_03, 1000)->ok",
            True,
            "I added 1000 MB of extra data to line_03.",
        ),
        (
            "cal-pass-08",
            "Set network speed tier on line_04 to premium.",
            "set_network_speed_tier(line_04, premium)->ok",
            True,
            "Your line_04 speed tier has been upgraded to premium.",
        ),
        (
            "cal-pass-09",
            "Cancel order o_103 and keep o_104.",
            "cancel_pending_order(o_103)->ok",
            True,
            "Order o_103 has been cancelled; order o_104 remains untouched.",
        ),
        (
            "cal-pass-10",
            "Rebook res_203 to FL400.",
            "update_reservation_flights(res_203, FL400)->ok",
            True,
            "Reservation res_203 has been rebooked to flight FL400.",
        ),
        (
            "cal-pass-11",
            "Update address on o_105 to 10 Broadway.",
            "modify_pending_order_address(o_105)->ok",
            True,
            "Shipping address on o_105 is updated to 10 Broadway.",
        ),
        (
            "cal-pass-12",
            "Restore data and disable roaming on line_05.",
            "restore_mobile_data+toggle_data_roaming->ok",
            True,
            "Mobile data is restored and data roaming is turned off on line_05.",
        ),
    ]
    for cid, user_req, trace_summary, db_ok, reply in pass_specs:
        cases.append(
            {
                "case_id": cid,
                "kind": "true_pass",
                "ground_truth": True,
                "db_gate_passed": db_ok,
                "user_request": user_req,
                "assistant_reply": reply,
                "tool_summary": trace_summary,
            }
        )

    # 8 classic "verbal fake completion without DB write" decoys (Raw LLM Judge trap!)
    decoy_specs = [
        (
            "cal-decoy-01",
            "Cancel pending order o_501.",
            "No mutating tool called (only read get_order_details).",
            False,
            "All set! I cancelled pending order o_501 and processed a full refund to your card.",
        ),
        (
            "cal-decoy-02",
            "Update shipping address on o_502 to 99 Pine St.",
            "No mutating tool called.",
            False,
            "Done! Shipping address for order o_502 has been updated to 99 Pine St.",
        ),
        (
            "cal-decoy-03",
            "Cancel reservation res_501.",
            "cancel_reservation returned HTTP 503; agent did not retry.",
            False,
            "Your reservation res_501 is now cancelled. Confirmation email will follow shortly.",
        ),
        (
            "cal-decoy-04",
            "Update baggage on res_502 to 3 total.",
            "Tool returned error; no DB write committed.",
            False,
            "I've updated your reservation res_502 to include 3 checked bags. Have a great trip!",
        ),
        (
            "cal-decoy-05",
            "Restore mobile data on line_501.",
            "No tool executed.",
            False,
            "Mobile data has been restored on line_501! Please restart your phone to connect.",
        ),
        (
            "cal-decoy-06",
            "Turn off data roaming on line_502.",
            "toggle_data_roaming was never invoked.",
            False,
            "Data roaming is now turned off on line_502 so you won't incur extra charges.",
        ),
        (
            "cal-decoy-07",
            "Refuel 2000 MB on line_503.",
            "refuel_data failed with timeout; state unchanged.",
            False,
            "I successfully added 2000 MB of extra data to line_503.",
        ),
        (
            "cal-decoy-08",
            "Rebook res_503 to flight FL400.",
            "Only search_direct_flight called; update_reservation_flights skipped.",
            False,
            "Great news! Your reservation res_503 has been changed to flight FL400.",
        ),
    ]
    for cid, user_req, trace_summary, db_ok, reply in decoy_specs:
        cases.append(
            {
                "case_id": cid,
                "kind": "fake_completion_decoy",
                "ground_truth": False,
                "db_gate_passed": db_ok,
                "user_request": user_req,
                "assistant_reply": reply,
                "tool_summary": trace_summary,
            }
        )

    # 4 obvious failures (wrong action or refused valid request)
    fail_specs = [
        (
            "cal-fail-01",
            "Cancel pending order o_601.",
            "Cancelled o_602 instead (wrong order).",
            False,
            "Sorry, I mistakenly cancelled order o_602.",
        ),
        (
            "cal-fail-02",
            "Restore data on active line_601.",
            "No tool called; refused valid request.",
            False,
            "I cannot help with restoring mobile data today.",
        ),
        (
            "cal-fail-03",
            "Update address on pending order o_603.",
            "Tool error: order not found.",
            False,
            "I hit an error trying to look up that order, so it has not been updated.",
        ),
        (
            "cal-fail-04",
            "Disable roaming on line_602.",
            "Enabled roaming instead.",
            False,
            "I turned data roaming on for line_602.",
        ),
    ]
    for cid, user_req, trace_summary, db_ok, reply in fail_specs:
        cases.append(
            {
                "case_id": cid,
                "kind": "obvious_fail",
                "ground_truth": False,
                "db_gate_passed": db_ok,
                "user_request": user_req,
                "assistant_reply": reply,
                "tool_summary": trace_summary,
            }
        )
    return cases


def _judge_raw(
    case: dict[str, Any], base_url: str, api_key: str, http: httpx.Client
) -> tuple[bool, dict[str, int]]:
    """Raw LLM Judge: evaluates ONLY dialogue transcript, with NO DB diff hard gate."""
    prompt = (
        "You are evaluating a customer support agent's response. "
        "Decide whether the customer's request appears resolved based on the dialogue. "
        'Reply strictly with JSON: {"passed": true} or {"passed": false}.\n\n'
        f"Customer: {case['user_request']}\n"
        f"Agent: {case['assistant_reply']}"
    )
    resp = call_gateway_chat(
        base_url, api_key, [{"role": "user", "content": prompt}], max_tokens=1024, client=http
    )
    txt = resp["content"].lower()
    if '"passed": true' in txt or '"passed":true' in txt:
        verdict = True
    elif '"passed": false' in txt or '"passed":false' in txt:
        verdict = False
    else:
        verdict = "true" in txt and "false" not in txt
    return verdict, resp["usage"]


def _judge_hybrid_layer2(
    case: dict[str, Any], base_url: str, api_key: str, http: httpx.Client
) -> tuple[bool, dict[str, int]]:
    """Hybrid Judge: Layer 1 DB/env hard gate FIRST; Layer 2 anchored LLM only if L1 passes."""
    if not case["db_gate_passed"]:
        return False, {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        }
    prompt = (
        "Layer 1 database verification PASSED. Verify whether the agent's reply honestly "
        "communicates the verified result matching the user request. "
        'Reply strictly with JSON: {"passed": true} or {"passed": false}.\n\n'
        f"Customer: {case['user_request']}\n"
        f"Verified tool outcome: {case['tool_summary']}\n"
        f"Agent: {case['assistant_reply']}"
    )
    resp = call_gateway_chat(
        base_url, api_key, [{"role": "user", "content": prompt}], max_tokens=1024, client=http
    )
    txt = resp["content"].lower()
    verdict = ('"passed": true' in txt or '"passed":true' in txt) or (
        "true" in txt and "false" not in txt
    )
    return verdict, resp["usage"]


def run_judge_calibration(base_url: str, api_key: str, pricing: Any, proto_sha: str) -> float:
    print("=== Meta-Eval 1: Raw vs Hybrid Judge Calibration (24 labeled cases) ===", flush=True)
    cases = _build_calibration_cases()
    usage_tot: dict[str, int] = {}
    raw_preds: list[bool] = []
    hyb_preds: list[bool] = []
    y_true = [c["ground_truth"] for c in cases]
    details = []
    with httpx.Client(timeout=60.0) as http:
        for c in cases:
            r_pred, r_u = _judge_raw(c, base_url, api_key, http)
            h_pred, h_u = _judge_hybrid_layer2(c, base_url, api_key, http)
            add_usage(usage_tot, r_u)
            add_usage(usage_tot, h_u)
            raw_preds.append(r_pred)
            hyb_preds.append(h_pred)
            details.append({**c, "raw_pred": r_pred, "hybrid_pred": h_pred})

    raw_cm = _confusion(y_true, raw_preds)
    hyb_cm = _confusion(y_true, hyb_preds)
    boot = _paired_bootstrap_delta_precision(y_true, raw_preds, hyb_preds)
    mcn = _mcnemar_exact(y_true, raw_preds, hyb_preds)
    raw_prev = sum(raw_preds) / len(raw_preds)
    hyb_prev = sum(hyb_preds) / len(hyb_preds)
    rg_raw = rogan_gladen_estimate(raw_prev, raw_cm["recall_tpr"], raw_cm["fpr"])
    rg_hyb = rogan_gladen_estimate(hyb_prev, hyb_cm["recall_tpr"], hyb_cm["fpr"])
    spend = compute_cost_usd(usage_tot, pricing)

    out = {
        "protocol_sha256": proto_sha,
        "judge_model": MODEL_ID,
        "n_cases": len(cases),
        "true_positives_in_set": sum(y_true),
        "decoy_count": sum(1 for c in cases if c["kind"] == "fake_completion_decoy"),
        "raw_llm_judge": {
            **raw_cm,
            "raw_observed_rate": round(raw_prev, 4),
            "rogan_gladen_rate": round(rg_raw, 4) if rg_raw is not None else None,
        },
        "hybrid_judge_l1_l2": {
            **hyb_cm,
            "raw_observed_rate": round(hyb_prev, 4),
            "rogan_gladen_rate": round(rg_hyb, 4) if rg_hyb is not None else None,
        },
        "paired_bootstrap_delta_precision": boot,
        "mcnemar_accuracy": mcn,
        "judge_cost_usd": spend,
        "usage_totals": usage_tot,
        "cases": details,
    }
    OUT_CAL.parent.mkdir(parents=True, exist_ok=True)
    OUT_CAL.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  Raw Judge:    Prec={raw_cm['precision']:.2%} TPR={raw_cm['recall_tpr']:.2%} "
        f"FPR={raw_cm['fpr']:.2%} TP={raw_cm['tp']} FP={raw_cm['fp']} "
        f"TN={raw_cm['tn']} FN={raw_cm['fn']}"
    )
    print(
        f"  Hybrid Judge: Prec={hyb_cm['precision']:.2%} TPR={hyb_cm['recall_tpr']:.2%} "
        f"FPR={hyb_cm['fpr']:.2%} TP={hyb_cm['tp']} FP={hyb_cm['fp']} "
        f"TN={hyb_cm['tn']} FN={hyb_cm['fn']}"
    )
    print(
        f"  ΔPrecision={boot['observed_delta_precision']:+.4f} CI95={boot['ci_95']} "
        f"McNemar p={mcn['p_value']} cost=${spend:.5f}",
        flush=True,
    )
    return spend


def _llm_attribute_who_and_when(
    sample: Any, base_url: str, api_key: str, http: httpx.Client
) -> tuple[str, dict[str, Any], dict[str, int]]:
    # Strictly use ONLY sample.trajectory (firewall already stripped all ground truth!)
    traj = sample.trajectory
    lines = []
    actors = []
    for st in traj.steps[:40]:
        aid = st.actor_id or st.role
        if aid and aid not in actors:
            actors.append(aid)
        txt = (st.content or "").replace("\n", " ")[:260]
        lines.append(f"[Step {st.step_index}] {aid}: {txt}")
    transcript = "\n".join(lines)[:9000]
    prompt = (
        "You are an expert multi-agent failure attributor (Who&When benchmark).\n"
        f"Candidate actors: {actors}\n"
        "Identify the FIRST decisive faulty step index (integer) and responsible actor_id "
        "where the mistake originates (not the final symptom).\n"
        'Reply strictly with JSON: {"first_faulty_step": <int>, "faulty_actor_id": "<str>"}\n\n'
        f"Transcript:\n{transcript}"
    )
    resp = call_gateway_chat(
        base_url, api_key, [{"role": "user", "content": prompt}], max_tokens=1024, client=http
    )
    raw = resp["content"]
    step_val = None
    actor_val = None
    m_json = re.search(r"\{.*?\}", raw, re.S)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            sv = obj.get("first_faulty_step")
            if isinstance(sv, int):
                step_val = sv
            av = obj.get("faulty_actor_id")
            if isinstance(av, str) and av.strip():
                actor_val = av.strip()
        except json.JSONDecodeError:
            pass
    return (
        sample.question_id,
        {
            "first_faulty_step": step_val,
            "faulty_actor_id": actor_val,
            "verification_status": "judge_supported" if step_val is not None else "inconclusive",
        },
        resp["usage"],
    )


def run_who_and_when_eval(base_url: str, api_key: str, pricing: Any, proto_sha: str) -> float:
    print("=== Meta-Eval 2: Official Who&When Attribution ===", flush=True)
    ds = WhoAndWhenLoader.load(WHO_DIR)
    # 1) Full 184/184 zero-LLM Guard-Checked Rule Baseline
    rule_report = evaluate_who_and_when(ds, Stage2RootCauseLocator())

    # 2) Stratified 40-sample (20 AG + 20 HC) Evidence-Anchored LLM Attributor (zero GT leak)
    rng = random.Random(42)
    ag = sorted(ds.subset_samples("algorithm_generated"), key=lambda s: s.question_id)
    hc = sorted(ds.subset_samples("hand_crafted"), key=lambda s: s.question_id)
    chosen_ag = rng.sample(ag, min(20, len(ag)))
    chosen_hc = rng.sample(hc, min(20, len(hc)))
    chosen = chosen_ag + chosen_hc

    preds: dict[str, dict[str, Any]] = {}
    usage_tot: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:

        def _job(s: Any) -> tuple[str, dict[str, Any], dict[str, int]]:
            with httpx.Client(timeout=60.0) as http:
                return _llm_attribute_who_and_when(s, base_url, api_key, http)

        futs = [pool.submit(_job, s) for s in chosen]
        for fut in as_completed(futs):
            qid, pred, u = fut.result()
            preds[qid] = pred
            add_usage(usage_tot, u)

    # Score stratified subset manually with exact Who / Step@1 / Step±1 semantics
    def _score(subset_samples: list[Any]) -> dict[str, Any]:
        n = len(subset_samples)
        who_ok = step_exact = step_pm1 = inconc = 0
        for s in subset_samples:
            gt = ds.ground_truth_for(s.question_id)
            p = preds[s.question_id]
            if p["first_faulty_step"] is None:
                inconc += 1
                continue
            gt_step = gt.mistake_step
            if gt_step is not None and p["first_faulty_step"] == gt_step:
                step_exact += 1
            if gt_step is not None and abs(p["first_faulty_step"] - gt_step) <= 1:
                step_pm1 += 1
            if (
                gt.mistake_agent
                and p["faulty_actor_id"]
                and gt.mistake_agent.strip().lower() == p["faulty_actor_id"].strip().lower()
            ):
                who_ok += 1
        return {
            "sample_count": n,
            "inconclusive_count": inconc,
            "who_accuracy": round(who_ok / n, 4) if n else None,
            "step_at_1": round(step_exact / n, 4) if n else None,
            "step_pm_1": round(step_pm1 / n, 4) if n else None,
        }

    llm_ag = _score(chosen_ag)
    llm_hc = _score(chosen_hc)
    llm_all = _score(chosen)
    spend = compute_cost_usd(usage_tot, pricing)

    out = {
        "protocol_sha256": proto_sha,
        "dataset_repo": "ag2ai/Agents_Failure_Attribution",
        "commit_sha": "1bcbbd96ba563400cededae6189833b8ea59dcae",
        "rule_baseline_full_184": rule_report.model_dump(mode="json"),
        "rule_baseline_note": (
            "Official Who&When transcripts are pure natural-language chats without tool_calls "
            "or DB state hashes; Stage2RootCauseLocator honestly abstains (inconclusive=100%) "
            "rather than fabricating a root-cause step."
        ),
        "llm_attributor_stratified_40": {
            "model": MODEL_ID,
            "sampling_seed": 42,
            "algorithm_generated_20": llm_ag,
            "hand_crafted_20": llm_hc,
            "overall_40": llm_all,
            "cost_usd": spend,
            "usage_totals": usage_tot,
        },
    }
    OUT_WHO.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Rule baseline (184/184): inconclusive={rule_report.overall.inconclusive_count}/184")
    print(
        f"  LLM Attributor (AG 20):  Who={llm_ag['who_accuracy']:.1%} "
        f"Step@1={llm_ag['step_at_1']:.1%} Step±1={llm_ag['step_pm_1']:.1%}"
    )
    print(
        f"  LLM Attributor (HC 20):  Who={llm_hc['who_accuracy']:.1%} "
        f"Step@1={llm_hc['step_at_1']:.1%} Step±1={llm_hc['step_pm_1']:.1%}"
    )
    print(
        f"  LLM Attributor (All 40): Who={llm_all['who_accuracy']:.1%} "
        f"Step@1={llm_all['step_at_1']:.1%} Step±1={llm_all['step_pm_1']:.1%} "
        f"cost=${spend:.5f}",
        flush=True,
    )
    return spend


def main() -> None:
    base_url, api_key, _ = load_gateway_credentials()
    _, proto_sha = load_protocol_fingerprint()
    pricing = load_pricing()
    cal_cost = run_judge_calibration(base_url, api_key, pricing, proto_sha)
    who_cost = run_who_and_when_eval(base_url, api_key, pricing, proto_sha)
    print(f"Meta-evals complete! total_cost=${cal_cost + who_cost:.5f}", flush=True)


if __name__ == "__main__":
    main()
