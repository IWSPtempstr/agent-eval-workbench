"""Deterministic BehaviorMiner orchestration: Catalog Match, Synthesis Loop, benchmark output."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec, match_catalog_spec
from agent_eval_workbench.datasets.decision_point import (
    BudgetExceededError,
    BudgetOvershootError,
    CorpusTrace,
    MiningBudgetLedger,
    assert_output_path_safe,
    atomic_write_text,
    build_prefix_messages,
    extract_corpus_traces,
    select_frame_evidence,
    snapshot_input_paths,
    verify_input_snapshots,
)
from agent_eval_workbench.datasets.decision_point_mining import (
    _DEFAULT_MODEL_ROLES,
    PROMPT_TEMPLATE_HASHES,
    AnchorTrialFeedback,
    AnchorTrialFeedbackResult,
    _call_model,
    _canonical_text,
    _confirmation_messages,
    _parse_confirmation,
    _parse_json_payload,
    _reviewer_messages,
    _spec_from_generated,
    _strong_messages,
    _with_review,
    make_cassette_store_responder,
    probe_corpus_schema,
)
from agent_eval_workbench.gateway.client import (
    CassetteMismatchError,
    GatewayConfig,
    GatewayLLMClient,
    InfraGatewayError,
)
from agent_eval_workbench.sandbox.anchor_sandbox import AnchorSandboxError, AnchorSubprocessRunner
from agent_eval_workbench.schemas.decision_point import (
    BehaviorSpec,
    DecisionPointBenchmark,
    DecisionPointInstance,
    MiningReport,
)
from agent_eval_workbench.security import SecretRedactor


def _build_instances(
    spec: BehaviorSpec,
    corpus: Any,
    *,
    runner: AnchorSubprocessRunner,
    redactor: SecretRedactor,
    k_max: int | None = None,
    confirm_fn: Callable[[list[dict[str, str]]], Any] | None = None,
    preconfirmed: Mapping[tuple[str, int], bool] | None = None,
    seed: int = 42,
) -> list[DecisionPointInstance]:
    traces = extract_corpus_traces(corpus, redactor)
    candidates_by_key: dict[tuple[str, int], tuple[CorpusTrace, Any, tuple[int, ...]]] = {}
    for item in sorted(traces, key=lambda entry: (entry.trace_id, entry.bundle_sha256)):
        try:
            candidates = runner.run(spec.anchor_code, item.trace)
        except AnchorSandboxError:
            continue
        for candidate in candidates:
            cut = candidate.step_index
            if cut < 1:
                continue
            evidence = select_frame_evidence(spec.frame, candidate.evidence_steps, item.trace, cut)
            if evidence is None:
                continue
            key = (item.trace_id, cut)
            if key not in candidates_by_key:
                candidates_by_key[key] = (item, candidate, evidence)

    cache = dict(preconfirmed or {})
    ordered_keys = sorted(candidates_by_key)
    if confirm_fn is not None and k_max is not None and len(ordered_keys) > k_max:
        confirmed_first = [k for k in ordered_keys if cache.get(k) is True]
        remaining = [k for k in ordered_keys if k not in cache]
        rng = random.Random(seed)
        rng.shuffle(remaining)
        ordered_keys = confirmed_first + remaining

    instances: dict[tuple[str, int], DecisionPointInstance] = {}
    for key in ordered_keys:
        if k_max is not None and len(instances) >= k_max:
            break
        item, candidate, evidence = candidates_by_key[key]
        if confirm_fn is not None:
            if key in cache:
                if not cache[key]:
                    continue
            else:
                messages = _confirmation_messages(
                    spec.model_dump(mode="json"), item, candidate, redactor
                )
                if not _parse_confirmation(confirm_fn(messages)):
                    continue
        cut = candidate.step_index
        try:
            prefix, status = build_prefix_messages(item.trace, cut, redactor=redactor)
            instance = DecisionPointInstance(
                instance_id=f"{item.trace_id}@step{cut}",
                source_bundle_sha256=item.bundle_sha256,
                source_trace_id=item.trace_id,
                cut_step_index=cut,
                frame=spec.frame,
                evidence_steps=evidence,
                marker=candidate.marker,
                prefix_messages=prefix,
                harness_turn_filtering_status=status,
            )
        except (ValidationError, ValueError, TypeError):
            continue
        instances[key] = instance
    return [instances[key] for key in sorted(instances)]


def _build_benchmark(
    spec: BehaviorSpec,
    instances: Sequence[DecisionPointInstance],
    *,
    seed: int,
    k_min: int,
    k_max: int,
    model_roles: Mapping[str, str],
) -> DecisionPointBenchmark:
    fields: dict[str, Any] = {
        "spec": spec,
        "seed": seed,
        "k_min": k_min,
        "k_max": k_max,
        "model_roles": dict(sorted((str(k), str(v)) for k, v in model_roles.items())),
        "prompt_template_hashes": dict(sorted(PROMPT_TEMPLATE_HASHES.items())),
        "source_bundle_sha256s": tuple(sorted({inst.source_bundle_sha256 for inst in instances})),
        "instances": tuple(instances),
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    return DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())


class BehaviorMiner:
    """Deterministic v1.2 decision-point behavior miner with catalog match and synthesis loop."""

    def __init__(
        self,
        *,
        llm: Any = None,
        strong_llm: Any = None,
        reviewer_llm: Any = None,
        fast_llm: Any = None,
        ledger: MiningBudgetLedger | None = None,
        max_budget_usd: float = 10.0,
        max_rounds: int = 3,
        max_candidates: int = 200,
        seed: int = 42,
        k_min: int = 1,
        k_max: int = 3,
        input_paths: Sequence[str | Path] | None = None,
        out_path: str | Path | None = None,
        cassette_store: Any = None,
        gateway_client: Any = None,
        gateway_config: Any = None,
        offline: bool | None = None,
        pricing: Mapping[str, Any] | None = None,
        model_roles: Mapping[str, str] | None = None,
        redactor: SecretRedactor | None = None,
        runner: AnchorSubprocessRunner | None = None,
        max_tokens: int = 512,
    ) -> None:
        self._llm = llm
        self._strong_llm = strong_llm
        self._reviewer_llm = reviewer_llm
        self._fast_llm = fast_llm
        self._ledger = ledger
        self._max_budget_usd = max_budget_usd
        self._max_rounds = max_rounds
        self._max_candidates = max_candidates
        self._seed = seed
        self._k_min = k_min
        self._k_max = k_max
        self._input_paths = tuple(input_paths) if input_paths is not None else None
        self._out_path = out_path
        self._cassette_store = cassette_store
        self._gateway_client = gateway_client
        self._gateway_config = gateway_config
        self._offline = offline
        self._pricing = dict(pricing) if pricing is not None else None
        self._model_roles = dict(model_roles) if model_roles is not None else {}
        self._redactor = redactor or SecretRedactor()
        self._runner = runner or AnchorSubprocessRunner(timeout_s=10.0, redactor=self._redactor)
        self._max_tokens = int(max_tokens)

    def _resolve_callers(
        self,
        llm: Any,
        strong_llm: Any,
        reviewer_llm: Any,
        fast_llm: Any,
        cassette_store: Any,
        offline: bool | None,
    ) -> tuple[Any, Any, Any, bool]:
        fallback = llm if llm is not None else self._llm
        strong = strong_llm if strong_llm is not None else (self._strong_llm or fallback)
        reviewer = reviewer_llm if reviewer_llm is not None else (self._reviewer_llm or fallback)
        fast = fast_llm if fast_llm is not None else (self._fast_llm or fallback)
        client = self._gateway_client
        store = cassette_store if cassette_store is not None else self._cassette_store
        effective_offline = offline if offline is not None else self._offline
        if client is None and (store is not None or self._gateway_config is not None):
            responder = make_cassette_store_responder(store) if store is not None else None
            config = self._gateway_config
            if config is None:
                config = GatewayConfig(
                    offline=True if effective_offline is None else bool(effective_offline),
                    cassette_responder=responder,
                )
            else:
                if not isinstance(config, GatewayConfig):
                    config = GatewayConfig(**dict(config))
                updates: dict[str, Any] = {}
                if responder is not None and config.cassette_responder is None:
                    updates["cassette_responder"] = responder
                if responder is not None and effective_offline is not False:
                    updates["offline"] = True
                elif effective_offline is not None:
                    updates["offline"] = bool(effective_offline)
                if updates:
                    config = config.model_copy(update=updates)
            client = GatewayLLMClient(config)
        if client is not None:
            strong = strong or client
            reviewer = reviewer or client
            fast = fast or client
        if effective_offline is None:
            if client is not None:
                config = getattr(client, "config", None)
                effective_offline = bool(getattr(config, "offline", False))
            else:
                effective_offline = True
        return strong, reviewer, fast, bool(effective_offline)

    def mine(
        self,
        *,
        behavior_id: str | None = None,
        query: str | None = None,
        input_paths: Sequence[str | Path] | None = None,
        inputs: Sequence[str | Path] | None = None,
        bundles: Any = None,
        out_path: str | Path | None = None,
        seed: int | None = None,
        max_rounds: int | None = None,
        max_candidates: int | None = None,
        k_min: int | None = None,
        k_max: int | None = None,
        ledger: MiningBudgetLedger | None = None,
        llm: Any = None,
        strong_llm: Any = None,
        reviewer_llm: Any = None,
        fast_llm: Any = None,
        cassette_store: Any = None,
        offline: bool | None = None,
        pricing: Mapping[str, Any] | None = None,
    ) -> tuple[MiningReport, DecisionPointBenchmark | None]:
        active_seed = self._seed if seed is None else int(seed)
        requested_rounds = self._max_rounds if max_rounds is None else int(max_rounds)
        if requested_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        rounds_limit = min(5, requested_rounds)
        cand_limit = self._max_candidates if max_candidates is None else int(max_candidates)
        if cand_limit < 0:
            raise ValueError("max_candidates must be >= 0")
        k_min_value = self._k_min if k_min is None else int(k_min)
        k_max_value = self._k_max if k_max is None else int(k_max)
        if k_min_value < 1 or k_max_value < k_min_value:
            raise ValueError("require 1 <= k_min <= k_max")
        active_ledger = ledger if ledger is not None else self._ledger
        if active_ledger is None:
            active_ledger = MiningBudgetLedger(self._max_budget_usd)
        active_pricing = dict(pricing) if pricing is not None else self._pricing
        strong_caller, reviewer_caller, fast_caller, is_offline = self._resolve_callers(
            llm, strong_llm, reviewer_llm, fast_llm, cassette_store, offline
        )
        paths = input_paths if input_paths is not None else inputs
        if paths is None:
            paths = self._input_paths
        out_target = out_path if out_path is not None else self._out_path
        snapshots: dict[Path, Any] = {}
        documents: list[Any] = []
        if paths is not None:
            snapshots = snapshot_input_paths(paths)
            if out_target is not None:
                assert_output_path_safe(out_target, snapshots)
            from agent_eval_workbench.analysis.io_safety import resolve_and_read_json

            for path in paths:
                _resolved, document = resolve_and_read_json(path)
                documents.append(document)
        elif out_target is not None:
            assert_output_path_safe(out_target, {})
        if documents:
            corpus_source: Any = documents
        else:
            corpus_source = bundles
        corpus_traces = extract_corpus_traces(corpus_source, self._redactor)

        rounds_used = 0
        candidates_scanned = 0
        candidates_confirmed = 0
        last_reason = "no_attempts"

        def finalize(
            outcome: str,
            *,
            reason: str | None = None,
            benchmark: DecisionPointBenchmark | None = None,
        ) -> tuple[MiningReport, DecisionPointBenchmark | None]:
            if snapshots:
                verify_input_snapshots(snapshots)
            ledger_now = active_ledger
            report = MiningReport(
                outcome=outcome,
                rejection_reason=reason if outcome == "rejected" else None,
                benchmark_path=str(out_target) if outcome == "built" and out_target else None,
                benchmark_sha256=benchmark.benchmark_sha256 if benchmark is not None else None,
                rounds_used=rounds_used,
                candidates_scanned=candidates_scanned,
                candidates_confirmed=candidates_confirmed,
                instances_built=len(benchmark.instances) if benchmark is not None else 0,
                budget_spent_usd=float(ledger_now.spent_usd),
                budget_overshoot_usd=float(ledger_now.overshoot_usd),
            )
            if outcome == "built" and out_target is not None and benchmark is not None:
                assert_output_path_safe(out_target, snapshots)
                text = _canonical_text(benchmark.model_dump(mode="json"))
                atomic_write_text(out_target, text)
            return report, benchmark

        feedback = AnchorTrialFeedback(
            runner=self._runner,
            redactor=self._redactor,
            max_samples=8,
            seed=active_seed,
            timeout_s=10.0,
        )

        def fast_confirm(messages: Sequence[Mapping[str, Any]]) -> Any:
            content, _cost = _call_model(
                fast_caller,
                messages,
                active_ledger,
                pricing=active_pricing,
                max_tokens=self._max_tokens,
                offline=is_offline,
            )
            return content

        def trial_for(spec: BehaviorSpec) -> AnchorTrialFeedbackResult:
            return feedback.run(
                spec,
                corpus_traces,
                confirm_fn=fast_confirm if fast_caller is not None else None,
                seed=active_seed,
            )

        def accepted_spec_to_benchmark(
            spec: BehaviorSpec,
            trial_result: AnchorTrialFeedbackResult | None = None,
        ) -> tuple[MiningReport, Any]:
            nonlocal candidates_confirmed
            if len(corpus_traces) == 0:
                return finalize("rejected", reason="empty_corpus")
            preconfirmed = (
                {
                    (str(d["trace_id"]), int(d["step_index"])): bool(d["confirmed"])
                    for d in trial_result.sample_diagnostics
                    if "trace_id" in d and "step_index" in d
                }
                if trial_result is not None
                else None
            )
            instances = _build_instances(
                spec,
                corpus_traces,
                runner=self._runner,
                redactor=self._redactor,
                k_max=k_max_value,
                confirm_fn=fast_confirm if fast_caller is not None else None,
                preconfirmed=preconfirmed,
                seed=active_seed,
            )
            if fast_caller is not None:
                candidates_confirmed = max(candidates_confirmed, len(instances))
            if len(instances) < k_min_value:
                return finalize("rejected", reason="insufficient_instances")
            roles = dict(_DEFAULT_MODEL_ROLES)
            roles.update(self._model_roles)
            benchmark = _build_benchmark(
                spec,
                instances,
                seed=active_seed,
                k_min=k_min_value,
                k_max=k_max_value,
                model_roles=roles,
            )
            return finalize("built", benchmark=benchmark)

        catalog_spec: BehaviorSpec | None = None
        if behavior_id is not None:
            catalog_spec = get_catalog_spec(behavior_id)
            if catalog_spec is None:
                return finalize("rejected", reason="unknown_behavior_id")
        elif query is not None:
            catalog_spec = match_catalog_spec(query)
        if catalog_spec is not None:
            rounds_used = 1
            trial = trial_for(catalog_spec)
            candidates_scanned += trial.hit_count
            candidates_confirmed += trial.confirmed_count
            if candidates_scanned > cand_limit:
                return finalize("rejected", reason="max_candidates_exceeded")
            if trial.hit_count == 0:
                return finalize("rejected", reason="no_anchor_hits")
            if trial.confirmation_rate < 0.25:
                return finalize("rejected", reason="confirmation_rate_below_threshold")
            return accepted_spec_to_benchmark(catalog_spec, trial)

        if not isinstance(query, str) or not query.strip():
            return finalize("rejected", reason="missing_behavior_id_or_query")
        if strong_caller is None or reviewer_caller is None:
            return finalize("rejected", reason="llm_unavailable")
        schema = probe_corpus_schema(corpus_traces, redactor=self._redactor)
        previous_feedback: dict[str, Any] | None = None
        selected: BehaviorSpec | None = None
        selected_trial: AnchorTrialFeedbackResult | None = None
        for round_index in range(1, rounds_limit + 1):
            rounds_used = round_index
            messages = _strong_messages(query, schema, round_index, previous_feedback, active_seed)
            try:
                raw_strong, _ = _call_model(
                    strong_caller,
                    messages,
                    active_ledger,
                    pricing=active_pricing,
                    max_tokens=self._max_tokens,
                    offline=is_offline,
                )
            except (
                BudgetExceededError,
                BudgetOvershootError,
                CassetteMismatchError,
                InfraGatewayError,
            ):
                raise
            except Exception as exc:  # noqa: BLE001 - deterministic rejection feedback
                last_reason = "strong_model_error"
                previous_feedback = {
                    "reason": last_reason,
                    "error": self._redactor.redact_text(str(exc))[:200],
                    "round": round_index,
                }
                continue
            generated = _parse_json_payload(raw_strong)
            spec = (
                _spec_from_generated(generated, fallback_query=query, round_index=round_index)
                if generated is not None
                else None
            )
            if spec is None:
                last_reason = "invalid_behavior_spec"
                previous_feedback = {"reason": last_reason, "round": round_index}
                continue
            try:
                raw_review, _ = _call_model(
                    reviewer_caller,
                    _reviewer_messages(spec),
                    active_ledger,
                    pricing=active_pricing,
                    max_tokens=self._max_tokens,
                    offline=is_offline,
                )
            except (
                BudgetExceededError,
                BudgetOvershootError,
                CassetteMismatchError,
                InfraGatewayError,
            ):
                raise
            except Exception as exc:  # noqa: BLE001
                last_reason = "reviewer_model_error"
                previous_feedback = {
                    "reason": last_reason,
                    "error": self._redactor.redact_text(str(exc))[:200],
                    "round": round_index,
                }
                continue
            review = _parse_json_payload(raw_review) or {}
            approved = review.get("approved") is True
            raw_score = review.get("score")
            score = (
                raw_score
                if isinstance(raw_score, int)
                and not isinstance(raw_score, bool)
                and 0 <= raw_score <= 5
                else None
            )
            raw_issues = review.get("issues", review.get("reviewer_issues", []))
            issues = (
                tuple(str(item) for item in raw_issues if isinstance(item, str))
                if isinstance(raw_issues, (list, tuple))
                else ()
            )
            if not approved or score is None or score < 4:
                last_reason = "reviewer_rejected"
                previous_feedback = {
                    "reason": last_reason,
                    "reviewer_approved": approved,
                    "reviewer_score": score,
                    "reviewer_issues": list(issues),
                    "round": round_index,
                }
                continue
            reviewed_spec = _with_review(spec, approved=True, score=score, issues=issues)
            if reviewed_spec is None:
                last_reason = "invalid_behavior_spec"
                previous_feedback = {"reason": last_reason, "round": round_index}
                continue
            try:
                trial = feedback.run(
                    reviewed_spec,
                    corpus_traces,
                    confirm_fn=fast_confirm if fast_caller is not None else None,
                    seed=active_seed,
                )
            except AnchorSandboxError as exc:
                last_reason = "anchor_validation_failed"
                previous_feedback = {
                    "reason": last_reason,
                    "error": str(exc),
                    "reviewer_issues": list(issues),
                    "round": round_index,
                }
                continue
            candidates_scanned += trial.hit_count
            candidates_confirmed += trial.confirmed_count
            if candidates_scanned > cand_limit:
                return finalize("rejected", reason="max_candidates_exceeded")
            if trial.hit_count == 0:
                last_reason = "no_anchor_hits"
                previous_feedback = {
                    "reason": last_reason,
                    "confirmation_rate": trial.confirmation_rate,
                    "round": round_index,
                }
                continue
            if trial.confirmation_rate < 0.25:
                last_reason = "confirmation_rate_below_threshold"
                previous_feedback = {
                    "reason": last_reason,
                    "confirmation_rate": trial.confirmation_rate,
                    "reviewer_issues": list(issues),
                    "sample_diagnostics": list(trial.sample_diagnostics),
                    "round": round_index,
                }
                continue
            selected = reviewed_spec
            selected_trial = trial
            break
        if selected is None:
            reason = f"rejected_after_max_rounds: {last_reason}"
            return finalize("rejected", reason=reason)
        return accepted_spec_to_benchmark(selected, selected_trial)

    def run(self, *args: Any, **kwargs: Any) -> tuple[MiningReport, DecisionPointBenchmark | None]:
        return self.mine(*args, **kwargs)


__all__ = ["BehaviorMiner"]
