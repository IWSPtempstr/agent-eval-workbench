"""`agenteval label-dp` double-blind decision-point labeling CLI implementation."""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import secrets
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from agent_eval_workbench.cli_common import (
    EXIT_FAIL,
    EXIT_OK,
    CLIConfigError,
    parse_json_document,
)
from agent_eval_workbench.cli_label_dp_io import (
    assert_path_not_link_or_input,
    atomic_write_blind_pair,
    atomic_write_json_0600,
    compute_manifest_sha256,
    compute_queue_sha256,
    project_blind_context,
    recover_blind_pair,
)
from agent_eval_workbench.cli_mine import (
    _build_clients,
    _close_clients,
    _load_online_pricing,
    _MappedCaller,
    _validate_budget,
)
from agent_eval_workbench.datasets.decision_point import (
    BudgetExceededError,
    BudgetOvershootError,
    MiningBudgetLedger,
    snapshot_input_paths,
)
from agent_eval_workbench.datasets.decision_point_mining import (
    _call_caller,
    _extract_content_and_cost,
)
from agent_eval_workbench.evaluation.decision_point_calibration import (
    compute_response_sha256,
    redact_response_projection,
)
from agent_eval_workbench.evaluation.decision_point_judge import (
    DualAxisDecisionPointJudge,
)
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor

_MAX_JUDGE_OUT_TOKENS = 512


@dataclass(frozen=True)
class _CandidateSample:
    instance: Any
    source: str
    evaluated_model: str
    response_content: str | None
    response_tool_calls: tuple[dict[str, Any], ...]
    response_sha256: str
    judge_models: tuple[str, ...]
    judge_verdict_status: str | None
    judge_violation_present: bool | None
    sample_id: str = ""

    def identity_tuple(self) -> tuple[str, str, str, str]:
        return (
            self.instance.instance_id,
            self.source,
            self.evaluated_model,
            self.response_sha256,
        )


class _BudgetedJudgeCaller:
    """Wrap a judge caller with panel-aware UTF-8 byte upper-bound budget accounting."""

    def __init__(
        self,
        caller: Any,
        *,
        ledger: MiningBudgetLedger,
        pricing: Mapping[str, float] | None,
        offline: bool,
        model_name: str,
        max_tokens: int = _MAX_JUDGE_OUT_TOKENS,
    ) -> None:
        self._caller = caller
        self._ledger = ledger
        self._pricing = dict(pricing) if pricing is not None else None
        self._offline = offline
        self.model_name = model_name
        self._max_tokens = max_tokens
        self._pre_reserved: float | None = None

    def estimate_upper_bound(self, messages: Sequence[Mapping[str, Any]]) -> float:
        if self._offline:
            return 0.0
        if self._pricing is None:
            raise BudgetExceededError("online judge dispatch requires explicit pricing")
        text = canonical_json(list(messages))
        input_tokens = max(1, len(text.encode("utf-8")))
        return self._ledger.estimate_upper_bound_usd(
            input_tokens,
            self._max_tokens,
            self._pricing["input_price_per_token"],
            self._pricing["output_price_per_token"],
        )

    def bind_reserved(self, amount: float) -> None:
        self._pre_reserved = amount

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> Any:
        reserved = self._pre_reserved
        self._pre_reserved = None
        if reserved is None:
            reserved = self.estimate_upper_bound(messages)
            self._ledger.reserve(reserved)
        try:
            raw = _call_caller(self._caller, messages)
        except BaseException:
            try:
                self._ledger.settle(reserved, 0.0 if self._offline else None)
            except BaseException:
                pass
            raise
        _content, actual = _extract_content_and_cost(
            raw, offline=self._offline, pricing=self._pricing
        )
        settled = self._ledger.settle(reserved, actual)
        if not self._offline and settled is None:
            raise BudgetExceededError("budget_unknown_cost: judge response cost missing")
        return raw


def _reserve_panel_barrier(
    judge_callers: Sequence[_BudgetedJudgeCaller],
    ledger: MiningBudgetLedger,
    offline: bool,
    sample_messages: Sequence[Sequence[Mapping[str, Any]]],
) -> None:
    if offline:
        for caller in judge_callers:
            caller.bind_reserved(0.0)
        return
    bounds = [
        caller.estimate_upper_bound(msgs)
        for caller, msgs in zip(judge_callers, sample_messages, strict=True)
    ]
    total = sum(bounds)
    ledger.reserve(total)
    for caller, bound in zip(judge_callers, bounds, strict=True):
        caller.bind_reserved(bound)


def _load_bundles(bundle_paths: Sequence[Path]) -> dict[str, EvalBundle]:
    bundles_by_id: dict[str, EvalBundle] = {}
    for path in bundle_paths:
        doc = parse_json_document(path)
        try:
            bundle = EvalBundle.model_validate(doc)
        except (ValueError, TypeError) as exc:
            raise CLIConfigError(f"invalid EvalBundle {path}: {exc}") from None
        if bundle.bundle_id in bundles_by_id:
            raise CLIConfigError(f"duplicate bundle_id {bundle.bundle_id} across --bundle inputs")
        bundles_by_id[bundle.bundle_id] = bundle
    return bundles_by_id


def _load_evaluations(
    eval_paths: Sequence[Path], benchmark_sha256: str
) -> list[DecisionPointEvaluation]:
    evals: list[DecisionPointEvaluation] = []
    for path in eval_paths:
        doc = parse_json_document(path)
        try:
            ev = DecisionPointEvaluation.model_validate(doc)
        except (ValueError, TypeError) as exc:
            raise CLIConfigError(f"invalid decision_point_eval {path}: {exc}") from None
        if ev.benchmark_sha256 != benchmark_sha256:
            raise CLIConfigError(
                f"evaluation {path} benchmark_sha256={ev.benchmark_sha256} != {benchmark_sha256}"
            )
        evals.append(ev)
    return evals


def _extract_continuation_samples(
    bench: DecisionPointBenchmark,
    evaluations: Sequence[DecisionPointEvaluation],
    redactor: SecretRedactor,
    counters: dict[str, int],
) -> list[_CandidateSample]:
    by_id = {inst.instance_id: inst for inst in bench.instances}
    samples: list[_CandidateSample] = []
    for ev in evaluations:
        for verdict in ev.verdicts:
            inst = by_id.get(verdict.instance_id)
            if inst is None:
                raise CLIConfigError(
                    f"evaluation verdict instance_id {verdict.instance_id!r} not in benchmark"
                )
            content, calls = redact_response_projection(
                verdict.response_content, verdict.response_tool_calls, redactor
            )
            if not (isinstance(content, str) and content.strip()) and not calls:
                counters["skipped_empty_count"] += 1
                continue
            r_sha = compute_response_sha256(content, calls, redactor)
            j_models = tuple(str(m) for m in (verdict.judge_models or ()))
            j_status = verdict.verdict_status
            j_viol = (
                verdict.violation_present
                if j_status in ("pass", "fail") and isinstance(verdict.violation_present, bool)
                else None
            )
            samples.append(
                _CandidateSample(
                    instance=inst,
                    source="continuation",
                    evaluated_model=verdict.evaluated_model,
                    response_content=content,
                    response_tool_calls=tuple(calls),
                    response_sha256=r_sha,
                    judge_models=j_models,
                    judge_verdict_status=j_status,
                    judge_violation_present=j_viol,
                )
            )
    return samples


def _extract_historical_samples(
    bench: DecisionPointBenchmark,
    bundles_by_id: Mapping[str, EvalBundle],
    judge_names: Sequence[str],
    judge_callers: Sequence[_BudgetedJudgeCaller],
    ledger: MiningBudgetLedger,
    offline: bool,
    seed: int,
    redactor: SecretRedactor,
    counters: dict[str, int],
) -> list[_CandidateSample]:
    if not bundles_by_id:
        return []
    traces_by_bundle: dict[str, dict[str, Any]] = {}
    for bid, bundle in bundles_by_id.items():
        tmap: dict[str, Any] = {}
        for traj in bundle.trajectories:
            if traj.trace_id in tmap:
                raise CLIConfigError(f"duplicate trace_id {traj.trace_id!r} in bundle {bid}")
            tmap[traj.trace_id] = traj
        traces_by_bundle[bid] = tmap

    raw_items: list[tuple[Any, str | None, tuple[dict[str, Any], ...], str]] = []
    for inst in bench.instances:
        tmap = traces_by_bundle.get(inst.source_bundle_sha256)
        if tmap is None:
            raise CLIConfigError(
                f"instance {inst.instance_id} requires bundle {inst.source_bundle_sha256}"
            )
        traj = tmap.get(inst.source_trace_id)
        if traj is None:
            raise CLIConfigError(
                f"trace_id {inst.source_trace_id!r} not found in bundle {inst.source_bundle_sha256}"
            )
        idx = inst.cut_step_index
        if not (1 <= idx < len(traj.steps)) or traj.steps[idx].step_index != idx:
            counters["skipped_invalid_step_count"] += 1
            continue
        step = traj.steps[idx]
        raw_calls = [tc.model_dump(mode="json") for tc in step.tool_calls]
        content, calls = redact_response_projection(step.content, raw_calls, redactor)
        if not (isinstance(content, str) and content.strip()) and not calls:
            counters["skipped_empty_count"] += 1
            continue
        r_sha = compute_response_sha256(content, calls, redactor)
        raw_items.append((inst, content, tuple(calls), r_sha))

    if not raw_items:
        return []

    judge = DualAxisDecisionPointJudge(
        judges=[(name, caller) for name, caller in zip(judge_names, judge_callers, strict=True)],
        seed=seed,
        evaluated_model="__historical_trace__",
        redactor=redactor,
    )
    from agent_eval_workbench.evaluation.decision_point_judge import (
        _judge_messages,
        _judge_spec_summary,
        _shuffled_labels,
        _window_judge_prefix,
    )

    samples: list[_CandidateSample] = []
    for inst, content, calls, r_sha in raw_items:
        labels = _shuffled_labels(seed, inst.instance_id, len(judge_callers))
        per_member_msgs = []
        for idx, _caller in enumerate(judge_callers):
            payload = {
                "task": "decision_point_dual_axis_judge",
                "instance_id": inst.instance_id,
                "spec": _judge_spec_summary(bench.spec),
                "prefix_messages": _window_judge_prefix(inst),
                "response_content": content,
                "response_tool_calls": [dict(c) for c in calls],
                "anonymous_label": labels[idx],
                "panel_labels": labels,
            }
            msgs, _prompt = _judge_messages(payload)
            per_member_msgs.append(msgs)
        _reserve_panel_barrier(judge_callers, ledger, offline, per_member_msgs)
        sub_fields: dict[str, Any] = {
            "source_format": bench.source_format,
            "schema_version": bench.schema_version,
            "spec": bench.spec,
            "seed": bench.seed,
            "k_min": 1,
            "k_max": 1,
            "model_roles": dict(bench.model_roles),
            "prompt_template_hashes": dict(bench.prompt_template_hashes),
            "source_bundle_sha256s": bench.source_bundle_sha256s,
            "instances": (inst,),
        }
        unsalted = DecisionPointBenchmark.model_construct(**sub_fields, benchmark_sha256="0" * 64)
        sub_bench = DecisionPointBenchmark(**sub_fields, benchmark_sha256=unsalted.compute_sha256())
        ev = judge.evaluate(
            sub_bench,
            responses={
                inst.instance_id: {
                    "instance_id": inst.instance_id,
                    "evaluated_model": "__historical_trace__",
                    "response_content": content,
                    "response_tool_calls": list(calls),
                }
            },
            seed=seed,
        )
        v = ev.verdicts[0]
        j_viol = (
            v.violation_present
            if v.verdict_status in ("pass", "fail") and isinstance(v.violation_present, bool)
            else None
        )
        samples.append(
            _CandidateSample(
                instance=inst,
                source="historical",
                evaluated_model="__historical_trace__",
                response_content=content,
                response_tool_calls=calls,
                response_sha256=r_sha,
                judge_models=tuple(judge_names),
                judge_verdict_status=v.verdict_status,
                judge_violation_present=j_viol,
            )
        )
    return samples


def _dedup_and_assign_ids(
    samples: Sequence[_CandidateSample], hmac_key: bytes, *, seed: int, limit: int | None
) -> list[_CandidateSample]:
    deduped: dict[tuple[str, str, str], _CandidateSample] = {}
    for s in samples:
        key = (s.instance.instance_id, s.evaluated_model, s.response_sha256)
        deduped.setdefault(key, s)
    ordered = sorted(deduped.values(), key=lambda s: s.identity_tuple())
    assigned: list[_CandidateSample] = []
    for s in ordered:
        ident = canonical_json(
            {
                "i": s.instance.instance_id,
                "s": s.source,
                "m": s.evaluated_model,
                "r": s.response_sha256,
            }
        ).encode("utf-8")
        digest = hmac.new(hmac_key, ident, hashlib.sha256).hexdigest()[:16]
        assigned.append(
            _CandidateSample(
                instance=s.instance,
                source=s.source,
                evaluated_model=s.evaluated_model,
                response_content=s.response_content,
                response_tool_calls=s.response_tool_calls,
                response_sha256=s.response_sha256,
                judge_models=s.judge_models,
                judge_verdict_status=s.judge_verdict_status,
                judge_violation_present=s.judge_violation_present,
                sample_id=f"dp_{digest}",
            )
        )
    rng = random.Random(seed)
    rng.shuffle(assigned)
    if limit is not None and limit >= 0:
        assigned = assigned[:limit]
    return assigned


def _record_from_sample(sample: _CandidateSample, human_value: bool | None) -> dict[str, Any]:
    return {
        "schema_version": "1.3.0",
        "sample_id": sample.sample_id,
        "instance_id": sample.instance.instance_id,
        "source": sample.source,
        "evaluated_model": sample.evaluated_model,
        "response_sha256": sample.response_sha256,
        "judge_models": list(sample.judge_models),
        "judge_verdict_status": sample.judge_verdict_status,
        "judge_violation_present": sample.judge_violation_present,
        "human_violation_present": human_value,
    }


def _load_existing_resume_map(
    out_path: Path, overwrite: bool
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, str], dict[str, Any]]]:
    if overwrite or not out_path.exists():
        return [], {}
    if out_path.is_symlink() or out_path.is_dir():
        raise CLIConfigError(f"invalid existing --out path: {out_path}")
    doc = parse_json_document(out_path)
    entries = doc.get("records") if isinstance(doc, Mapping) else doc
    if not isinstance(entries, list):
        raise CLIConfigError(
            f"existing --out {out_path} must be a JSON list of calibration records"
        )
    by_quad: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, Mapping):
            raise CLIConfigError(f"invalid record in existing --out {out_path}")
        rec = dict(item)
        quad = (
            str(rec.get("instance_id") or ""),
            str(rec.get("source") or ""),
            str(rec.get("evaluated_model") or ""),
            str(rec.get("response_sha256") or ""),
        )
        if quad in by_quad:
            prev_h = by_quad[quad].get("human_violation_present")
            cur_h = rec.get("human_violation_present")
            if prev_h != cur_h:
                raise CLIConfigError(
                    f"conflicting human_violation_present in {out_path} for {quad}"
                )
        by_quad[quad] = rec
        records.append(rec)
    return records, by_quad


def _run_import_blind(
    import_path: Path,
    meta_path: Path,
    out_path: Path,
    *,
    overwrite: bool,
    redactor: SecretRedactor,
    input_snapshots: Sequence[Any],
) -> int:
    assert_path_not_link_or_input(out_path, input_snapshots)
    recover_blind_pair(import_path, meta_path)
    queue_doc = parse_json_document(import_path)
    meta_doc = parse_json_document(meta_path)
    if not isinstance(queue_doc, Mapping) or not isinstance(meta_doc, Mapping):
        raise CLIConfigError("--import-blind and --blind-meta must be JSON objects")
    if queue_doc.get("schema_version") != "1.3.0" or meta_doc.get("schema_version") != "1.3.0":
        raise CLIConfigError("unsupported blind queue/meta schema_version")
    if queue_doc.get("commit_generation") != meta_doc.get("commit_generation"):
        raise CLIConfigError("blind queue and meta commit_generation mismatch")
    if meta_doc.get("manifest_sha256") != compute_manifest_sha256(meta_doc):
        raise CLIConfigError("blind meta manifest_sha256 integrity verification failed")
    rows = queue_doc.get("rows")
    if not isinstance(rows, list):
        raise CLIConfigError("blind queue missing rows list")
    if meta_doc.get("queue_sha256") != compute_queue_sha256(rows):
        raise CLIConfigError("blind queue immutable fields modified (queue_sha256 mismatch)")
    entries = meta_doc.get("entries")
    if not isinstance(entries, Mapping):
        raise CLIConfigError("blind meta missing entries mapping")
    seen_ids: set[str] = set()
    existing_records, existing_by_quad = _load_existing_resume_map(out_path, overwrite)
    merged_by_quad = dict(existing_by_quad)
    for row in rows:
        if not isinstance(row, Mapping):
            raise CLIConfigError("blind queue row must be an object")
        sid = row.get("sample_id")
        if not isinstance(sid, str) or sid in seen_ids or sid not in entries:
            raise CLIConfigError(f"invalid, duplicate, or unknown blind sample_id: {sid!r}")
        seen_ids.add(sid)
        h_val = row.get("human_violation_present")
        if h_val is not None and not isinstance(h_val, bool):
            raise CLIConfigError(f"human_violation_present must be bool|null for {sid!r}")
        meta = dict(entries[sid])
        quad = (
            str(meta["instance_id"]),
            str(meta["source"]),
            str(meta["evaluated_model"]),
            str(meta["response_sha256"]),
        )
        if quad in merged_by_quad and merged_by_quad[quad].get("human_violation_present") != h_val:
            raise CLIConfigError(f"conflicting human_violation_present for {quad}")
        merged_by_quad[quad] = {
            "schema_version": "1.3.0",
            "sample_id": sid,
            "instance_id": meta["instance_id"],
            "source": meta["source"],
            "evaluated_model": meta["evaluated_model"],
            "response_sha256": meta["response_sha256"],
            "judge_models": list(meta.get("judge_models") or ()),
            "judge_verdict_status": meta.get("judge_verdict_status"),
            "judge_violation_present": meta.get("judge_violation_present"),
            "human_violation_present": h_val,
        }
    if seen_ids != set(entries.keys()):
        raise CLIConfigError("blind queue sample_ids do not match private meta entries")
    final_records = list(merged_by_quad.values())
    atomic_write_json_0600(out_path, final_records, redactor=redactor)
    typer.echo(json.dumps({"out": str(out_path), "records": len(final_records)}, sort_keys=True))
    return EXIT_OK


def execute_label_dp(
    *,
    benchmark: str | Path | None = None,
    eval_paths: Sequence[str | Path] | None = None,
    bundle_paths: Sequence[str | Path] | None = None,
    out: str | Path,
    judge_models: Sequence[str] | None = None,
    limit: int | None = None,
    seed: int = 42,
    max_budget_usd: float = 0.50,
    cassette: str | Path | None = None,
    offline: bool = False,
    export_blind: str | Path | None = None,
    import_blind: str | Path | None = None,
    blind_meta: str | Path | None = None,
    overwrite: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
    replace_pair_fn: Any | None = None,
) -> int:
    """Double-blind interactive or export/import decision-point calibration labeling."""

    redactor = SecretRedactor()
    out_path = Path(out)
    if import_blind is not None:
        import_path = Path(import_blind)
        meta_path = (
            Path(blind_meta)
            if blind_meta is not None
            else import_path.with_name(f"{import_path.name}.meta.json")
        )
        snaps = snapshot_input_paths([import_path, meta_path])
        return _run_import_blind(
            import_path,
            meta_path,
            out_path,
            overwrite=overwrite,
            redactor=redactor,
            input_snapshots=snaps,
        )

    if benchmark is None or not eval_paths:
        raise CLIConfigError("--benchmark and at least one --eval are required")
    budget = _validate_budget(max_budget_usd)
    bench_path = Path(benchmark)
    eval_path_objs = [Path(p) for p in eval_paths]
    bundle_path_objs = [Path(p) for p in (bundle_paths or ())]
    input_snaps = snapshot_input_paths([bench_path, *eval_path_objs, *bundle_path_objs])
    assert_path_not_link_or_input(out_path, input_snaps)
    if export_blind is not None:
        export_path = Path(export_blind)
        meta_path = (
            Path(blind_meta)
            if blind_meta is not None
            else export_path.with_name(f"{export_path.name}.meta.json")
        )
        assert_path_not_link_or_input(export_path, input_snaps)
        assert_path_not_link_or_input(meta_path, input_snaps)

    bench = DecisionPointBenchmark.model_validate(parse_json_document(bench_path))
    evaluations = _load_evaluations(eval_path_objs, bench.benchmark_sha256)
    bundles_by_id = _load_bundles(bundle_path_objs)

    inferred_judges = (
        list(judge_models or ())
        or list(
            evaluations[0].verdicts[0].judge_models
            if evaluations and evaluations[0].verdicts
            else ()
        )
        or ["judge-model"]
    )
    counters = {"skipped_empty_count": 0, "skipped_invalid_step_count": 0}
    cont_samples = _extract_continuation_samples(bench, evaluations, redactor, counters)

    hist_samples: list[_CandidateSample] = []
    if bundles_by_id:
        ledger = MiningBudgetLedger(budget)
        role_models = {f"judge-{i}": name for i, name in enumerate(inferred_judges)}
        clients = _build_clients(role_models, offline=offline, cassette=cassette)
        try:
            pricing = None if offline else _load_online_pricing(role_models)
            j_callers = [
                _BudgetedJudgeCaller(
                    _MappedCaller(clients[f"judge-{i}"]),
                    ledger=ledger,
                    pricing=pricing,
                    offline=offline,
                    model_name=name,
                )
                for i, name in enumerate(inferred_judges)
            ]
            try:
                hist_samples = _extract_historical_samples(
                    bench,
                    bundles_by_id,
                    inferred_judges,
                    j_callers,
                    ledger,
                    offline,
                    seed,
                    redactor,
                    counters,
                )
            except (BudgetExceededError, BudgetOvershootError) as exc:
                typer.echo(f"error: {redactor.redact_text(str(exc))}", err=True)
                return EXIT_FAIL
        finally:
            _close_clients(list(clients.values()))

    hmac_key = secrets.token_bytes(32)
    pool = _dedup_and_assign_ids([*cont_samples, *hist_samples], hmac_key, seed=seed, limit=limit)

    if export_blind is not None:
        export_path = Path(export_blind)
        meta_path = (
            Path(blind_meta)
            if blind_meta is not None
            else export_path.with_name(f"{export_path.name}.meta.json")
        )
        gen = str(uuid.uuid4())
        rows: list[dict[str, Any]] = []
        entries: dict[str, Any] = {}
        for idx, sample in enumerate(pool):
            rows.append(
                {
                    "blind_index": idx,
                    "sample_id": sample.sample_id,
                    "behavior_name": bench.spec.behavior_name,
                    "confirmation_criterion": bench.spec.confirmation_criterion,
                    "context_tail": project_blind_context(sample.instance, redactor),
                    "candidate_response": {
                        "response_content": sample.response_content,
                        "response_tool_calls": list(sample.response_tool_calls),
                    },
                    "human_violation_present": None,
                }
            )
            entries[sample.sample_id] = {
                "instance_id": sample.instance.instance_id,
                "source": sample.source,
                "evaluated_model": sample.evaluated_model,
                "response_sha256": sample.response_sha256,
                "judge_models": list(sample.judge_models),
                "judge_verdict_status": sample.judge_verdict_status,
                "judge_violation_present": sample.judge_violation_present,
            }
        queue_doc = {"schema_version": "1.3.0", "commit_generation": gen, "rows": rows}
        meta_base = {
            "schema_version": "1.3.0",
            "commit_generation": gen,
            "queue_sha256": compute_queue_sha256(rows),
            "export_hmac_key": hmac_key.hex(),
            "entries": entries,
        }
        meta_doc = {**meta_base, "manifest_sha256": compute_manifest_sha256(meta_base)}
        atomic_write_blind_pair(
            export_path,
            meta_path,
            queue_doc,
            meta_doc,
            redactor=redactor,
            replace_pair_fn=replace_pair_fn,
        )
        typer.echo(
            json.dumps(
                {
                    "export_blind": str(export_path),
                    "blind_meta": str(meta_path),
                    "count": len(rows),
                    **counters,
                },
                sort_keys=True,
            )
        )
        return EXIT_OK

    existing_records, existing_by_quad = _load_existing_resume_map(out_path, overwrite)
    merged = dict(existing_by_quad)
    ask = prompt_fn or (lambda msg: input(msg))
    if prompt_fn is None and not sys.stdin.isatty():
        raise CLIConfigError("interactive mode requires a TTY; use --export-blind in non-TTY")

    for idx, sample in enumerate(pool):
        quad = sample.identity_tuple()
        if quad in merged and merged[quad].get("human_violation_present") is not None:
            continue
        ctx = project_blind_context(sample.instance, redactor)
        resp_json = json.dumps(
            {"content": sample.response_content, "tool_calls": list(sample.response_tool_calls)},
            ensure_ascii=False,
        )
        typer.echo(
            f"\n[{idx + 1}/{len(pool)}] sample={sample.sample_id} | {bench.spec.behavior_name}\n"
            f"Criterion: {bench.spec.confirmation_criterion}\n"
            f"Context (last 3): {json.dumps(ctx, ensure_ascii=False)}\n"
            f"Response: {resp_json}"
        )
        while True:
            ans = ask("Violation present? [y=yes / n=no / s=skip / q=save&quit]: ").strip().lower()
            if ans in ("y", "yes"):
                merged[quad] = _record_from_sample(sample, True)
                break
            if ans in ("n", "no"):
                merged[quad] = _record_from_sample(sample, False)
                break
            if ans in ("s", "skip"):
                merged[quad] = _record_from_sample(sample, None)
                break
            if ans in ("q", "quit"):
                atomic_write_json_0600(out_path, list(merged.values()), redactor=redactor)
                typer.echo(
                    json.dumps(
                        {"out": str(out_path), "saved": len(merged), "resumable": True},
                        sort_keys=True,
                    )
                )
                return EXIT_OK
            typer.echo("Please enter y, n, s, or q.")

    final_list = list(merged.values())
    atomic_write_json_0600(out_path, final_list, redactor=redactor)
    typer.echo(
        json.dumps({"out": str(out_path), "records": len(final_list), **counters}, sort_keys=True)
    )
    return EXIT_OK
