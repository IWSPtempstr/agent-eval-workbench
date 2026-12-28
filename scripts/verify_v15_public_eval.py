#!/usr/bin/env python3
"""Independent verifier for v1.5 three-family public benchmark & 12-run eval matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli_cassette import CassetteSource, load_cassette_source
from agent_eval_workbench.evaluation.decision_point_calibration import (
    calibrate_decision_point_violations,
    compute_response_sha256,
    redact_response_projection,
)
from agent_eval_workbench.evaluation.decision_point_rollout import (
    extract_historical_rollout_turns,
)
from agent_eval_workbench.gateway.client import (
    _materialize_cassette_response,
    _response_has_output,
)
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointCalibrationSummary,
    DecisionPointEvaluation,
)
from agent_eval_workbench.schemas.trajectory import EvalBundle, TrajectoryIR
from agent_eval_workbench.security import SecretRedactor

_REQUIRED_FAMILIES = ("action", "failure", "claim")
_REQUIRED_HORIZONS = (1, 3)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_hex64(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise SystemExit(f"missing or symlink expected sha256 file: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise SystemExit(f"invalid 64-char lowercase hex SHA-256 in {path}")
    return text


def _validate_regression_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"max_dp_violation_regression must be a finite rate, got {value!r}")
    rate = float(value)
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"max_dp_violation_regression must be in [0.0, 1.0], got {rate}")
    return rate


def _safe_resolve_under_root(root: Path, rel_path: str, label: str) -> Path:
    """Resolve a relative manifest path strictly inside root, rejecting escapes & symlinks."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError(f"invalid {label} path: {rel_path!r}")
    candidate = Path(rel_path)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise ValueError(f"{label} path escapes repo root: {rel_path!r}")
    cur = root
    for part in candidate.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"{label} path traverses symlink: {rel_path!r}")
    resolved_root = root.resolve()
    resolved = cur.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{label} resolved path escapes repo root: {rel_path!r}") from exc
    return resolved


def _verify_file_hash(root: Path, rel_path: str, expected_sha: str, label: str) -> Path:
    p = _safe_resolve_under_root(root, rel_path, label)
    if not p.is_file():
        raise ValueError(f"missing {label}: {rel_path}")
    actual = _sha256_file(p)
    if actual != expected_sha:
        raise ValueError(
            f"{label} sha256 mismatch for {rel_path}: expected {expected_sha}, got {actual}"
        )
    return p


def _extract_label_entries(doc: Any, label: str) -> list[Mapping[str, Any]]:
    raw = doc.get("records") if isinstance(doc, Mapping) else doc
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a JSON list or object with 'records' list")
    entries: list[Mapping[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} contains non-object entry")
        entries.append(item)
    return entries


def _verify_decoding_params(decoding: Any, model_id: str) -> int:
    if not isinstance(decoding, Mapping):
        raise ValueError(f"model {model_id!r} decoding_params must be a JSON object")
    temp = decoding.get("temperature")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp):
        raise ValueError(f"model {model_id!r} decoding_params requires finite numeric temperature")
    seed = decoding.get("seed")
    if type(seed) is not int:
        raise ValueError(f"model {model_id!r} decoding_params requires strict integer seed")
    opts = decoding.get("max_turns_options")
    if not isinstance(opts, list) or not all(type(x) is int for x in opts) or opts != [1, 3]:
        raise ValueError(
            f"model {model_id!r} decoding_params.max_turns_options must equal [1, 3] (strict ints)"
        )
    return seed


def _expected_historical_response_sha256(
    traj: TrajectoryIR, cut_step_index: int, horizon: int, redactor: SecretRedactor
) -> str:
    """Match production `cli_label_dp.py` historical projection for horizon 1 vs >1."""
    if horizon > 1:
        r_turns = extract_historical_rollout_turns(traj, cut_step_index, horizon, redactor)
        if not r_turns:
            raise ValueError(
                f"historical trace {traj.trace_id!r}@{cut_step_index} produced empty rollout"
            )
        final_t = r_turns[-1]
        content, calls = redact_response_projection(
            final_t.response_content, final_t.response_tool_calls, redactor
        )
        r_turns_dicts = tuple(t.model_dump(mode="json") for t in r_turns)
        return compute_response_sha256(content, calls, redactor, rollout_turns=r_turns_dicts)
    step = traj.steps[cut_step_index]
    raw_calls = [tc.model_dump(mode="json") for tc in step.tool_calls]
    content, calls = redact_response_projection(step.content, raw_calls, redactor)
    return compute_response_sha256(content, calls, redactor)


def _verify_eval_derived_counts(ev: DecisionPointEvaluation, arm: Any) -> float | None:
    """Reconcile all derived counts and rates on DecisionPointEvaluation against ev.verdicts."""
    verdicts = ev.verdicts
    total = len(verdicts)
    gradable = sum(v.violation_present is not None for v in verdicts)
    pass_c = sum(v.verdict_status == "pass" for v in verdicts)
    fail_c = sum(v.verdict_status == "fail" for v in verdicts)
    avoided_low = sum(
        v.verdict_status == "fail"
        and v.violation_present is False
        and v.remediation_quality is not None
        and 0 <= v.remediation_quality <= 3
        for v in verdicts
    )
    inconc_c = sum(v.verdict_status == "inconclusive_single_turn" for v in verdicts)
    ungrad_c = sum(v.verdict_status == "ungradable" for v in verdicts)
    for name, actual, expected in (
        ("total_instances", ev.total_instances, total),
        ("gradable_for_violation_count", ev.gradable_for_violation_count, gradable),
        ("pass_count", ev.pass_count, pass_c),
        ("fail_count", ev.fail_count, fail_c),
        (
            "avoided_violation_but_low_quality_count",
            ev.avoided_violation_but_low_quality_count,
            avoided_low,
        ),
        ("inconclusive_count", ev.inconclusive_count, inconc_c),
        ("ungradable_count", ev.ungradable_count, ungrad_c),
    ):
        if actual != expected:
            raise ValueError(f"run {arm} {name} mismatch: reported={actual}, recomputed={expected}")
    viol_true = sum(v.violation_present is True for v in verdicts)
    pf_total = pass_c + fail_c
    expected_raw = viol_true / gradable if gradable else None
    expected_pass = pass_c / pf_total if pf_total else None
    expected_inconc = inconc_c / total if total else None
    expected_ungrad = ungrad_c / total if total else None
    for name, actual_r, expected_r in (
        ("raw_violation_rate", ev.raw_violation_rate, expected_raw),
        ("pass_rate", ev.pass_rate, expected_pass),
        ("inconclusive_rate", ev.inconclusive_rate, expected_inconc),
        ("ungradable_rate", ev.ungradable_rate, expected_ungrad),
    ):
        if expected_r is None:
            if actual_r is not None:
                raise ValueError(f"run {arm} {name} should be null when denominator=0")
        elif actual_r != expected_r:
            raise ValueError(
                f"run {arm} {name} mismatch: reported={actual_r!r}, recomputed={expected_r!r}"
            )
    return expected_raw


def _cassette_has_usable_response(cas_source: CassetteSource) -> bool:
    candidates: list[Any] = [ex.get("response") for ex in cas_source.exchanges]
    candidates.extend(cas_source.wildcard_responses)
    for item in candidates:
        if not isinstance(item, Mapping) or not item:
            continue
        resp = _materialize_cassette_response(item)
        if resp is not None and _response_has_output(resp):
            return True
    return False


def _verify_run_calibration(
    ev: DecisionPointEvaluation,
    family_bench_ids: set[str],
    anchored_sources: Mapping[str, tuple[TrajectoryIR, int]],
    lab_doc: Any,
    horizon: int,
    arm: Any,
) -> DecisionPointCalibrationSummary:
    """Verify label provenance (continuation & historical) and exact production calibration."""
    label_entries = _extract_label_entries(lab_doc, f"{arm} calibration_labels")
    redactor = SecretRedactor()
    verdicts_by_id = {v.instance_id: v for v in ev.verdicts}
    seen_quads: set[tuple[str, str, str, str]] = set()
    for rec in label_entries:
        iid = str(rec.get("instance_id") or "")
        if iid not in family_bench_ids:
            raise ValueError(
                f"run {arm} calibration label instance_id={iid!r} not in family benchmark"
            )
        source = str(rec.get("source") or "continuation")
        rec_model = str(rec.get("evaluated_model") or "")
        rec_sha = str(rec.get("response_sha256") or "")
        if not rec_model or not rec_sha:
            raise ValueError(
                f"run {arm} calibration label for {iid!r} missing evaluated_model/response_sha256"
            )
        quad = (iid, source, rec_model, rec_sha)
        if quad in seen_quads:
            raise ValueError(f"run {arm} duplicate calibration label 4-tuple: {quad}")
        seen_quads.add(quad)
        if source == "historical":
            if rec_model != "__historical_trace__":
                raise ValueError(
                    f"run {arm} historical label evaluated_model={rec_model!r} "
                    "!= '__historical_trace__'"
                )
            traj, cut = anchored_sources[iid]
            expected_hist_sha = _expected_historical_response_sha256(traj, cut, horizon, redactor)
            if rec_sha != expected_hist_sha:
                raise ValueError(
                    f"run {arm} historical calibration label response_sha256 mismatch for {iid!r}"
                )
        elif source == "continuation":
            if rec_model != ev.evaluated_model:
                raise ValueError(
                    f"run {arm} continuation calibration label model {rec_model!r} != "
                    f"{ev.evaluated_model!r}"
                )
            verdict = verdicts_by_id[iid]
            expected_resp_sha = compute_response_sha256(
                verdict.response_content,
                verdict.response_tool_calls,
                redactor,
                rollout_turns=verdict.rollout_turns,
            )
            if rec_sha != expected_resp_sha:
                raise ValueError(
                    f"run {arm} calibration label response_sha256 mismatch for {iid!r}"
                )
        else:
            raise ValueError(f"run {arm} invalid calibration label source {source!r}")

    judge_models = list(ev.verdicts[0].judge_models) if ev.verdicts else None
    recomputed = calibrate_decision_point_violations(
        ev.verdicts,
        lab_doc,
        judge_models=judge_models,
        allow_judge_mismatch=False,
        expected_evaluated_model=ev.evaluated_model,
        allow_legacy_unscoped=False,
    )
    cal = ev.calibration
    for fname in (
        "calibration_status",
        "ci_status",
        "rejection_reason",
        "calibration_n",
        "excluded_inconclusive_count",
        "excluded_ungradable_count",
        "raw_violation_rate",
        "rogan_gladen_violation_rate",
        "rogan_gladen_ci_low",
        "rogan_gladen_ci_high",
        "precision",
        "recall",
        "valid_bootstrap_ratio",
        "kappa_result",
    ):
        reported_v = getattr(cal, fname)
        recomputed_v = getattr(recomputed, fname)
        if reported_v != recomputed_v:
            raise ValueError(
                f"run {arm} {fname} mismatch: reported={reported_v!r}, recomputed={recomputed_v!r}"
            )
    return recomputed


def verify_v15_manifest(
    manifest_path: Path,
    *,
    expected_manifest_sha256: str,
    repo_root: Path | None = None,
    max_dp_violation_regression: float = 0.05,
) -> dict[str, Any]:
    """Validate v1.5 3-family public manifest, frozen schemas, RG math, and gate decisions."""
    threshold = _validate_regression_threshold(max_dp_violation_regression)
    root = (repo_root or manifest_path.resolve().parents[2]).resolve()
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"manifest must be a regular non-symlink file: {manifest_path}")
    actual_manifest_sha = _sha256_file(manifest_path)
    if actual_manifest_sha != expected_manifest_sha256:
        raise ValueError(
            f"manifest sha256 mismatch: expected {expected_manifest_sha256}, "
            f"got {actual_manifest_sha}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a JSON object")

    # 1. Families (action / failure / claim) with 20..30 unique content-verified instances
    families = manifest.get("families")
    if not isinstance(families, Mapping):
        raise ValueError("manifest missing families mapping")
    for fam in _REQUIRED_FAMILIES:
        if fam not in families:
            raise ValueError(f"missing required behavior family: {fam}")

    unique_instances: set[tuple[str, str, int]] = set()
    family_bench_ids: dict[str, set[str]] = {}
    family_bench_sha: dict[str, str] = {}
    family_anchored_sources: dict[str, dict[str, tuple[TrajectoryIR, int]]] = {}
    bundle_cache: dict[str, tuple[str, dict[str, TrajectoryIR]]] = {}

    for fam in _REQUIRED_FAMILIES:
        fobj = families[fam]
        if not isinstance(fobj, Mapping):
            raise ValueError(f"family {fam} must be a JSON object")
        behavior_id = str(fobj.get("behavior_id") or "").strip()
        if not behavior_id:
            raise ValueError(f"family {fam} must declare non-empty behavior_id")
        b_path = _verify_file_hash(
            root, str(fobj["benchmark_path"]), str(fobj["benchmark_sha256"]), f"{fam} benchmark"
        )
        b_doc = json.loads(b_path.read_text(encoding="utf-8"))
        try:
            bench = DecisionPointBenchmark.model_validate(b_doc)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid DecisionPointBenchmark for {fam}: {exc}") from exc
        if bench.spec.frame != fam:
            raise ValueError(f"family {fam} benchmark spec.frame={bench.spec.frame!r} != {fam!r}")
        if bench.spec.behavior_name != behavior_id:
            raise ValueError(
                f"family {fam} benchmark behavior_name={bench.spec.behavior_name!r} "
                f"!= {behavior_id!r}"
            )
        if not bench.instances:
            raise ValueError(f"family {fam} benchmark must contain non-empty instances list")
        inst_by_key: dict[tuple[str, str, int], str] = {}
        inst_ids: set[str] = set()
        for bi in bench.instances:
            inst_ids.add(bi.instance_id)
            s_key = (bi.source_bundle_sha256, bi.source_trace_id, bi.cut_step_index)
            if s_key in inst_by_key:
                raise ValueError(f"family {fam} benchmark contains duplicate source key {s_key}")
            inst_by_key[s_key] = bi.instance_id
        family_bench_ids[fam] = inst_ids
        family_bench_sha[fam] = bench.benchmark_sha256

        src_insts = fobj.get("source_instances") or []
        if not isinstance(src_insts, list) or not src_insts:
            raise ValueError(f"family {fam} missing source_instances")
        family_source_keys: set[tuple[str, str, int]] = set()
        anchored_map: dict[str, tuple[TrajectoryIR, int]] = {}
        for si in src_insts:
            if not isinstance(si, Mapping):
                raise ValueError(f"family {fam} source_instance must be an object")
            b_rel = str(si["bundle_path"])
            b_file_sha = str(si["bundle_sha256"])
            bp = _verify_file_hash(root, b_rel, b_file_sha, f"{fam} source bundle")
            if b_file_sha not in bundle_cache:
                b_json = json.loads(bp.read_text(encoding="utf-8"))
                if not isinstance(b_json, Mapping) or not b_json.get("bundle_id"):
                    raise ValueError(f"{fam} source bundle {b_rel} missing explicit bundle_id")
                try:
                    bundle = EvalBundle.model_validate(b_json)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"invalid EvalBundle {b_rel}: {exc}") from exc
                assert bundle.bundle_id is not None
                tmap = {t.trace_id: t for t in bundle.trajectories}
                bundle_cache[b_file_sha] = (bundle.bundle_id, tmap)
            bundle_id, tmap = bundle_cache[b_file_sha]
            tid = str(si["trace_id"])
            cut = int(si["cut_step_index"])
            traj = tmap.get(tid)
            if traj is None:
                raise ValueError(f"{fam} source trace_id {tid!r} not found in bundle {b_rel}")
            if not (1 <= cut < len(traj.steps)) or traj.steps[cut].step_index != cut:
                raise ValueError(
                    f"{fam} source trace {tid!r} cut_step_index={cut} invalid for {b_rel}"
                )
            bench_key = (bundle_id, tid, cut)
            if bench_key in family_source_keys:
                raise ValueError(f"family {fam} duplicate source_instance {bench_key}")
            family_source_keys.add(bench_key)
            if bench_key not in inst_by_key:
                raise ValueError(f"{fam} benchmark missing instance matching source {bench_key}")
            if bench_key in unique_instances:
                raise ValueError(f"duplicate source instance across families: {bench_key}")
            unique_instances.add(bench_key)
            anchored_map[inst_by_key[bench_key]] = (traj, cut)

        if set(inst_by_key) != family_source_keys:
            extra = sorted(set(inst_by_key) - family_source_keys)
            raise ValueError(
                f"family {fam} benchmark contains unanchored instances not in source_instances: "
                f"{extra}"
            )
        family_anchored_sources[fam] = anchored_map

    if not (20 <= len(unique_instances) <= 30):
        raise ValueError(
            "expected 20..30 unique public instances across 3 families, "
            f"got {len(unique_instances)}"
        )

    # 2. Exactly 2 distinct models with locked provider, endpoint_mode, and decoding_params
    models = manifest.get("models")
    if not isinstance(models, list) or len(models) != 2:
        raise ValueError("manifest must declare exactly 2 distinct model entries")
    model_ids: list[str] = []
    model_seeds: dict[str, int] = {}
    for m in models:
        if not isinstance(m, Mapping):
            raise ValueError("model entry must be a JSON object")
        mid = str(m.get("model_id") or "").strip()
        provider = str(m.get("provider") or "").strip()
        endpoint_mode = str(m.get("endpoint_mode") or "").strip()
        if not mid or not provider or not endpoint_mode:
            raise ValueError("model entry requires non-empty model_id, provider, and endpoint_mode")
        model_seeds[mid] = _verify_decoding_params(m.get("decoding_params"), mid)
        model_ids.append(mid)
    if len(set(model_ids)) != 2:
        raise ValueError("manifest model_ids must be distinct")

    # 3. Exact 12-run matrix (3 families x 2 models x 2 horizons)
    runs = manifest.get("runs")
    if not isinstance(runs, list):
        raise ValueError("manifest missing runs list")
    by_arm: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for run in runs:
        if not isinstance(run, Mapping):
            raise ValueError("run entry must be a JSON object")
        fam = str(run["family"])
        mid = str(run["model_id"])
        raw_mt = run.get("max_turns")
        if type(raw_mt) is not int:
            raise ValueError(f"run max_turns must be a strict int, got {raw_mt!r}")
        mt = raw_mt
        if fam not in _REQUIRED_FAMILIES or mid not in model_ids or mt not in _REQUIRED_HORIZONS:
            raise ValueError(f"unexpected run arm: {(fam, mid, mt)}")
        arm = (fam, mid, mt)
        if arm in by_arm:
            raise ValueError(f"duplicate run arm: {arm}")
        by_arm[arm] = run

    expected_arms = {
        (f, m, h) for f in _REQUIRED_FAMILIES for m in model_ids for h in _REQUIRED_HORIZONS
    }
    missing = expected_arms - set(by_arm)
    if missing:
        raise ValueError(f"missing required run arms: {sorted(missing)}")

    # 4. Validate frozen DecisionPointEvaluation, usable cassette, and recomputed calibration
    recomputed_cal_by_arm: dict[tuple[str, str, int], DecisionPointCalibrationSummary] = {}
    recomputed_raw_by_arm: dict[tuple[str, str, int], float | None] = {}
    for arm, run in sorted(by_arm.items()):
        fam, mid, mt = arm
        ev_p = _verify_file_hash(
            root, str(run["eval_path"]), str(run["eval_sha256"]), f"{arm} eval"
        )
        cas_p = _verify_file_hash(
            root, str(run["cassette_path"]), str(run["cassette_sha256"]), f"{arm} cassette"
        )
        lab_p = _verify_file_hash(
            root,
            str(run["calibration_labels_path"]),
            str(run["calibration_labels_sha256"]),
            f"{arm} calibration_labels",
        )
        ev_doc = json.loads(ev_p.read_text(encoding="utf-8"))
        try:
            ev = DecisionPointEvaluation.model_validate(ev_doc)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"run {arm} invalid DecisionPointEvaluation: {exc}") from exc
        if ev.evaluated_model != mid:
            raise ValueError(f"run {arm} evaluated_model={ev.evaluated_model!r} != {mid!r}")
        if ev.seed != model_seeds[mid]:
            raise ValueError(
                f"run {arm} eval seed={ev.seed} != manifest decoding_params.seed={model_seeds[mid]}"
            )
        actual_mt = int(ev.max_turns or 1)
        if actual_mt != mt:
            raise ValueError(f"run {arm} eval max_turns={actual_mt} != {mt}")
        if ev.benchmark_sha256 != family_bench_sha[fam]:
            raise ValueError(f"run {arm} benchmark_sha256 mismatch with family {fam}")

        v_ids = [v.instance_id for v in ev.verdicts]
        if len(v_ids) != len(set(v_ids)) or set(v_ids) != family_bench_ids[fam]:
            raise ValueError(f"run {arm} verdicts instance_ids do not match family {fam} benchmark")
        if any(v.evaluated_model != mid for v in ev.verdicts):
            raise ValueError(f"run {arm} verdict evaluated_model mismatch with {mid!r}")

        recomputed_raw_by_arm[arm] = _verify_eval_derived_counts(ev, arm)

        try:
            cas_source = load_cassette_source(cas_p)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"run {arm} invalid cassette {run['cassette_path']}: {exc}") from exc
        if not _cassette_has_usable_response(cas_source):
            raise ValueError(
                f"run {arm} cassette contains zero usable responses under gateway rules"
            )

        lab_doc = json.loads(lab_p.read_text(encoding="utf-8"))
        recomputed_cal_by_arm[arm] = _verify_run_calibration(
            ev, family_bench_ids[fam], family_anchored_sources[fam], lab_doc, mt, arm
        )

    # 5. Paired gate baseline checks & independent gate evaluation using RECOMPUTED calibration
    gate_deltas: list[dict[str, Any]] = []
    for arm, run in sorted(by_arm.items()):
        fam, mid, mt = arm
        if mt == 1:
            if run.get("gate_baseline_eval_path") is not None:
                raise ValueError(f"baseline arm {arm} must have gate_baseline_eval_path=null")
            if run.get("gate_baseline_eval_sha256") is not None:
                raise ValueError(f"baseline arm {arm} must have gate_baseline_eval_sha256=null")
        else:
            ref_arm = (fam, mid, 1)
            ref = by_arm[ref_arm]
            bp = run.get("gate_baseline_eval_path")
            bsha = run.get("gate_baseline_eval_sha256")
            if not bp or not bsha:
                raise ValueError(f"run {arm} must declare paired gate_baseline_eval_path/sha256")
            if str(bp) != str(ref["eval_path"]) or str(bsha) != str(ref["eval_sha256"]):
                raise ValueError(f"run {arm} gate_baseline does not match horizon=1 arm {ref_arm}")
            _verify_file_hash(root, str(bp), str(bsha), f"{arm} gate_baseline")
            cand_cal = recomputed_cal_by_arm[arm]
            base_cal = recomputed_cal_by_arm[ref_arm]
            use_rg = (
                cand_cal.calibration_status == "calibrated"
                and cand_cal.ci_status == "valid"
                and base_cal.calibration_status == "calibrated"
                and base_cal.ci_status == "valid"
            )
            source = "calibrated_rogan_gladen" if use_rg else "raw_violation_rate"
            c_rate = cand_cal.rogan_gladen_violation_rate if use_rg else recomputed_raw_by_arm[arm]
            b_rate = (
                base_cal.rogan_gladen_violation_rate if use_rg else recomputed_raw_by_arm[ref_arm]
            )
            delta = (
                float(c_rate) - float(b_rate)
                if isinstance(c_rate, (int, float)) and isinstance(b_rate, (int, float))
                else None
            )
            gate_passed = delta is not None and delta <= threshold
            if "gate_passed" in run:
                declared = run["gate_passed"]
                if type(declared) is not bool:
                    raise ValueError(
                        f"run {arm} gate_passed must be a strict bool, got {declared!r}"
                    )
                if declared != gate_passed:
                    raise ValueError(
                        f"run {arm} gate_passed={declared!r} != recomputed {gate_passed!r}"
                    )
            gate_deltas.append(
                {
                    "family": fam,
                    "model_id": mid,
                    "metric_source": source,
                    "delta_violation_rate": round(delta, 6) if delta is not None else None,
                    "threshold": threshold,
                    "gate_passed": gate_passed,
                }
            )

    all_gates_passed = all(g["gate_passed"] for g in gate_deltas)
    return {
        "status": "ok" if all_gates_passed else "gate_failed",
        "unique_instances": len(unique_instances),
        "families": list(_REQUIRED_FAMILIES),
        "models": model_ids,
        "runs_verified": len(by_arm),
        "all_gates_passed": all_gates_passed,
        "gate_deltas": gate_deltas,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify v1.5 three-family public eval manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256-file", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--max-dp-violation-regression", type=float, default=0.05)
    args = parser.parse_args(argv)
    expected_sha = _read_hex64(args.expected_manifest_sha256_file)
    try:
        result = verify_v15_manifest(
            args.manifest,
            expected_manifest_sha256=expected_sha,
            repo_root=args.repo_root,
            max_dp_violation_regression=args.max_dp_violation_regression,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
