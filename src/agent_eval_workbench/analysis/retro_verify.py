"""Trusted promotion evidence, strict-cassette paired verification, and ΔCPS gate recomputation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_eval_workbench.analysis.baseline_registry import (
    get_committed_head,
    record_issued_evidence,
    registry_exclusive_lock,
)
from agent_eval_workbench.analysis.retro_gate import (
    compute_evaluated_intervention_sha256,
    compute_evidence_sha256,
    compute_promotion_gate,
    load_evaluated_model_pricing,
)
from agent_eval_workbench.analysis.retro_patch import (
    RetroPatchError,
    ValidatedRetroPatch,
    prepare_retro_patch,
    validate_out_evidence_path,
    write_out_evidence,
)
from agent_eval_workbench.analysis.retro_policy import load_operator_policy
from agent_eval_workbench.cli.common import (
    EXIT_FAIL,
    EXIT_OK,
    CassetteMismatchCliError,
    CLIConfigError,
    GatewayUnavailableCliError,
    parse_json_document,
)
from agent_eval_workbench.datasets.decision_point import MiningBudgetLedger
from agent_eval_workbench.evaluation.decision_point_continuation import (
    ContinuationResult,
    DecisionPointContinuationRunner,
)
from agent_eval_workbench.evaluation.decision_point_judge import DualAxisDecisionPointJudge
from agent_eval_workbench.evaluation.decision_point_rollout import (
    DecisionPointRolloutRunner,
    extract_pre_mutation_observations,
)
from agent_eval_workbench.gateway.client import (
    CassetteMismatchError,
    GatewayConfig,
    GatewayLLMClient,
    InfraGatewayError,
)
from agent_eval_workbench.schemas.decision_point import (
    DecisionPointBenchmark,
    DecisionPointEvaluation,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.storage.cassette_source import load_cassette_source
from agent_eval_workbench.storage.cassette_strict import StrictCassetteSession

EVIDENCE_SCHEMA_VERSION = "1.0.0"
_ZERO_SHA = hashlib.sha256(b"").hexdigest()


def _collect_usage_records(results: Sequence[ContinuationResult]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for result in results:
        turns = result.rollout_turns or ()
        expected_turns = len(turns) if turns else 1
        usages = list(result.turn_usages) if result.turn_usages else []
        if not usages and result.usage is not None:
            usages = [result.usage]
        for index in range(expected_turns):
            usage = usages[index] if index < len(usages) else None
            records.append(
                {
                    "instance_id": result.instance_id,
                    "turn_index": index + 1,
                    "usage": dict(usage) if isinstance(usage, Mapping) else None,
                }
            )
    return records


class _ArmCaller:
    """Gateway caller wrapper binding strict cassette context and mapping transport errors."""

    def __init__(self, *, arm: str, kind: str, auto_context: bool = False) -> None:
        self._arm = arm
        self._kind = kind
        self._auto_context = auto_context
        self._context: dict[str, Any] = {}
        self._client: GatewayLLMClient | None = None

    def attach(self, client: GatewayLLMClient) -> None:
        self._client = client

    def set_call_context(self, **context: Any) -> None:
        self._context = dict(context)

    def _update_auto_context(self, messages: Any) -> None:
        if not self._auto_context or not isinstance(messages, list) or len(messages) < 2:
            return
        content = messages[1].get("content") if isinstance(messages[1], Mapping) else None
        if not isinstance(content, str):
            return
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return
        if not isinstance(parsed, Mapping):
            return
        instance_id = parsed.get("instance_id")
        turns = parsed.get("rollout_turns")
        turn_index = 1
        if isinstance(turns, list) and turns:
            turn_index = len(turns)
        if isinstance(instance_id, str) and instance_id:
            self._context = {"instance_id": instance_id, "turn_index": turn_index}

    async def complete(self, messages: Any, **overrides: Any) -> Any:
        if self._client is None:
            raise GatewayUnavailableCliError("gateway client not attached")
        self._update_auto_context(messages)
        try:
            return await self._client.complete(messages, **overrides)
        except CassetteMismatchError as exc:
            raise CassetteMismatchCliError(str(exc)) from None
        except InfraGatewayError as exc:
            raise GatewayUnavailableCliError(str(exc)) from None

    async def aclose(self) -> None:
        return None


def _build_arm_caller(
    *,
    arm: str,
    kind: str,
    model: str,
    offline: bool,
    session: StrictCassetteSession | None,
    auto_context: bool = False,
) -> _ArmCaller:
    wrapper = _ArmCaller(arm=arm, kind=kind, auto_context=auto_context)
    responder = None
    if offline and session is not None:
        responder = session.responder(arm, kind, lambda: wrapper._context)
    config = GatewayConfig(
        model=model,
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=None if offline else os.getenv("OPENAI_API_KEY"),
        request_timeout_s=120.0,
        max_retries=0,
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        offline=offline,
        cassette_responder=responder,
    )
    client = GatewayLLMClient(config)
    wrapper.attach(client)
    return wrapper


async def _close_callers(callers: Sequence[_ArmCaller]) -> None:
    for caller in callers:
        if caller._client is not None:
            try:
                await caller._client.aclose()
            except Exception:  # noqa: BLE001
                pass


def _load_verify_benchmark(
    benchmark_path: Path,
    bundle_paths: Sequence[Path],
    max_turns: int,
    simulator_model: str | None,
    allow_same: bool,
    model: str,
    redactor: SecretRedactor,
) -> tuple[DecisionPointBenchmark, list[Path], dict[str, Any] | None, dict[str, list[Any]]]:
    document = parse_json_document(benchmark_path)
    try:
        benchmark = DecisionPointBenchmark.model_validate(document)
    except (ValueError, TypeError) as exc:
        raise CLIConfigError(f"invalid decision_point_benchmark: {exc}") from None
    resolved_sim: str | None = None
    observations: dict[str, list[Any]] = {}
    resolved_bundles = [Path(p) for p in bundle_paths]
    if max_turns > 1:
        if not resolved_bundles:
            raise CLIConfigError("--max-turns > 1 requires at least one --bundle")
        resolved_sim = simulator_model or (benchmark.model_roles.get("judge") or model)
        if resolved_sim == model and not allow_same:
            raise CLIConfigError(
                "--simulator-model cannot equal --model without --allow-same-simulator-model"
            )
        bundles_by_id: dict[str, EvalBundle] = {}
        traces_by_bundle: dict[str, dict[str, Any]] = {}
        for bpath in resolved_bundles:
            bdoc = parse_json_document(bpath)
            try:
                bundle = EvalBundle.model_validate(bdoc)
            except (ValueError, TypeError) as exc:
                raise CLIConfigError(f"invalid EvalBundle {bpath}: {exc}") from None
            if bundle.bundle_id in bundles_by_id:
                raise CLIConfigError(f"duplicate bundle_id {bundle.bundle_id}")
            tmap = {traj.trace_id: traj for traj in bundle.trajectories}
            if len(tmap) != len(bundle.trajectories):
                raise CLIConfigError(f"duplicate trace_id in {bpath}")
            bundles_by_id[bundle.bundle_id] = bundle
            traces_by_bundle[bundle.bundle_id] = tmap
        for inst in benchmark.instances:
            tmap = traces_by_bundle.get(inst.source_bundle_sha256)
            if tmap is None:
                raise CLIConfigError(
                    f"instance {inst.instance_id} requires bundle {inst.source_bundle_sha256}"
                )
            traj = tmap.get(inst.source_trace_id)
            if traj is None:
                raise CLIConfigError(
                    f"trace_id {inst.source_trace_id!r} not found in {inst.source_bundle_sha256}"
                )
            idx = inst.cut_step_index
            if not (1 <= idx < len(traj.steps)) or traj.steps[idx].step_index != idx:
                raise CLIConfigError(f"invalid cut_step_index={idx} for {inst.instance_id}")
            _h_end, obs = extract_pre_mutation_observations(traj, idx, redactor)
            observations[inst.instance_id] = obs
    return benchmark, resolved_bundles, resolved_sim, observations


def _run_arm(
    *,
    arm: str,
    benchmark: DecisionPointBenchmark,
    continuation_caller: _ArmCaller,
    simulator_caller: _ArmCaller | None,
    judge_callers: Sequence[_ArmCaller],
    judge_names: Sequence[str],
    appendix_text: str,
    old_target_text: str,
    evaluated_model: str,
    max_turns: int,
    simulator_model: str | None,
    observations: Mapping[str, Sequence[Any]],
    ledger: MiningBudgetLedger,
    continuation_pricing: Mapping[str, Any] | None,
    simulator_pricing: Mapping[str, Any] | None,
    judge_pricing: Mapping[str, Any] | None,
    offline: bool,
    redactor: SecretRedactor,
    seed: int,
    labels: Any,
    allow_judge_mismatch: bool,
    allow_legacy: bool,
) -> tuple[DecisionPointEvaluation, list[ContinuationResult]]:
    if max_turns > 1:
        if simulator_caller is None or simulator_model is None:
            raise CLIConfigError("multi-turn verify requires a simulator caller")
        runner: Any = DecisionPointRolloutRunner(
            continuation_caller,
            simulator_caller,
            evaluated_model=evaluated_model,
            simulator_model=simulator_model,
            max_turns=max_turns,
            observations_by_instance=observations,
            ledger=ledger,
            continuation_pricing=continuation_pricing,
            simulator_pricing=simulator_pricing,
            offline=offline,
            redactor=redactor,
            concurrency=1,
            system_appendix=appendix_text,
            old_system_segment=old_target_text,
        )
    else:
        runner = DecisionPointContinuationRunner(
            continuation_caller,
            evaluated_model=evaluated_model,
            ledger=ledger,
            pricing=continuation_pricing,
            offline=offline,
            redactor=redactor,
            concurrency=1,
            system_appendix=appendix_text,
            old_system_segment=old_target_text,
        )
    results = runner.run(benchmark)
    judge = DualAxisDecisionPointJudge(
        judges=[(name, caller) for name, caller in zip(judge_names, judge_callers, strict=True)],
        seed=seed,
        evaluated_model=evaluated_model,
        runner=runner,
        redactor=redactor,
    )
    evaluation = judge.evaluate(
        benchmark,
        continuations=results,
        seed=seed,
        human_labels=labels,
        allow_judge_mismatch=allow_judge_mismatch,
        expected_evaluated_model=evaluated_model,
        allow_legacy_unscoped=allow_legacy,
        max_turns=max_turns if max_turns > 1 else None,
        simulator_model=simulator_model if max_turns > 1 else None,
        ledger=ledger if not offline else None,
        judge_pricing=judge_pricing,
        offline=offline,
        concurrency=1,
    )
    del arm
    return evaluation, list(results)


def _labels_bytes_sha256(labels_path: str | Path | None) -> tuple[str, Any]:
    if labels_path is None:
        return _ZERO_SHA, None
    raw = Path(labels_path).read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, (Mapping, list)):
        raise CLIConfigError("calibration labels must be a JSON object or list")
    return hashlib.sha256(raw).hexdigest(), doc


def execute_retro_verify(
    *,
    policy_path: str | Path,
    patch_path: str | Path,
    benchmark_path: str | Path,
    out_evidence: str | Path,
    model: str,
    judge_models: Sequence[str] | None = None,
    calibration_labels: str | Path | None = None,
    bundle_paths: Sequence[str | Path] | None = None,
    seed: int = 42,
    max_budget_usd: float = 0.50,
    cassette: str | Path | None = None,
    offline: bool = False,
    max_turns: int = 1,
    simulator_model: str | None = None,
    allow_same_simulator_model: bool = False,
    pricing_path: str | Path | None = None,
    allow_judge_mismatch: bool = False,
    allow_legacy_labels: bool = False,
    registry_override: str | Path | None = None,
) -> int:
    """Run paired baseline/candidate verification and issue a sealed promotion evidence bundle."""

    if not isinstance(max_turns, int) or isinstance(max_turns, bool) or not (1 <= max_turns <= 5):
        raise CLIConfigError("--max-turns must be an integer between 1 and 5")
    if not math.isfinite(float(max_budget_usd)) or float(max_budget_usd) < 0:
        raise CLIConfigError("--max-budget-usd must be a finite non-negative number")
    policy = load_operator_policy(policy_path)
    if registry_override is not None:
        if Path(registry_override).resolve() != policy.registry_path.resolve():
            raise RetroPatchError(
                "non_authoritative_registry", "--registry differs from policy registry_path"
            )
    patch_doc = parse_json_document(patch_path)
    if not isinstance(patch_doc, Mapping):
        raise RetroPatchError("invalid_patch_schema", "patch JSON must be an object")
    bundle_candidates = [Path(p) for p in (bundle_paths or ())]
    benchmark_file = Path(benchmark_path)
    labels_file = Path(calibration_labels) if calibration_labels is not None else None

    bundle_for_patch: Path | None = None
    if bundle_candidates:
        for candidate in bundle_candidates:
            try:
                raw_sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except OSError:
                continue
            if raw_sha == patch_doc.get("source_bundle_sha256"):
                bundle_for_patch = candidate
                break
        if bundle_for_patch is None:
            bundle_for_patch = bundle_candidates[0]
    else:
        embedded = patch_doc.get("source_bundle_path")
        if isinstance(embedded, str) and embedded.strip():
            bundle_for_patch = Path(embedded)
    if bundle_for_patch is None:
        raise RetroPatchError("missing_bundle", "retro verify requires --bundle")
    validated: ValidatedRetroPatch = prepare_retro_patch(
        patch_doc,
        policy,
        bundle_path=bundle_for_patch,
        benchmark_path=benchmark_file,
        attribution_path=(
            patch_doc.get("attribution_path")
            if isinstance(patch_doc.get("attribution_path"), str)
            else None
        ),
    )
    patch = validated.patch
    if patch.benchmark_sha256 != validated.patch.benchmark_sha256:
        raise RetroPatchError("benchmark_sha_mismatch", "benchmark binding mismatch")

    protected_paths = [
        validated.target_file,
        policy.registry_path,
        Path(f"{policy.registry_path}.lock"),
        policy.source_path,
        benchmark_file,
        *bundle_candidates,
        *([labels_file] if labels_file is not None else []),
        Path(patch_path),
    ]
    out_path = validate_out_evidence_path(
        out_evidence,
        workspace_root=policy.workspace_root,
        protected=[validated.target_file, policy.registry_path],
        alias_paths=protected_paths,
    )

    redactor = SecretRedactor()
    benchmark, resolved_bundles, resolved_sim, observations = _load_verify_benchmark(
        benchmark_file,
        bundle_candidates or [bundle_for_patch],
        max_turns,
        simulator_model,
        allow_same_simulator_model,
        model,
        redactor,
    )
    if benchmark.benchmark_sha256 != patch.benchmark_sha256:
        raise RetroPatchError("benchmark_sha_mismatch", "benchmark document mismatch")
    labels_sha, labels_doc = _labels_bytes_sha256(labels_file)
    pricing = load_evaluated_model_pricing(model, pricing_path)

    judge_names = list(judge_models or []) or [model]
    registry_path = policy.registry_path
    with registry_exclusive_lock(registry_path):
        head = get_committed_head(
            registry_path,
            workspace_root_id=policy.workspace_root_id,
            target_path=patch.target_path,
        )
        current_generation = int(head["target_generation"]) if head is not None else 0
        if head is not None and head["new_file_sha256"] != patch.expected_prev_file_sha256:
            raise RetroPatchError(
                "committed_head_mismatch", "target committed head differs from patch expected_prev"
            )
        # Read lock state atomically before any model dispatch.
        captured_generation = current_generation
        captured_prev_sha = (
            str(head["new_file_sha256"]) if head is not None else patch.expected_prev_file_sha256
        )

    if offline:
        if cassette is None:
            raise GatewayUnavailableCliError(
                "offline mode requires --cassette recording for verification"
            )
        source = load_cassette_source(cassette)
        try:
            session: StrictCassetteSession | None = StrictCassetteSession(source)
        except CassetteMismatchError as exc:
            raise CassetteMismatchCliError(str(exc)) from None
    else:
        if not os.getenv("OPENAI_API_KEY"):
            raise GatewayUnavailableCliError("missing gateway credentials")
        session = None

    role_models: dict[str, str] = {"continuation": model}
    for index, name in enumerate(judge_names):
        role_models[f"judge-{index}"] = name
    if resolved_sim is not None:
        role_models["simulator"] = resolved_sim
    role_pricing: dict[str, dict[str, float]] | None = None
    if not offline:
        from agent_eval_workbench.datasets.decision_point_commands import _load_role_pricing_map

        role_pricing = _load_role_pricing_map(role_models, pricing_path=pricing_path)
    cont_pricing = role_pricing["continuation"] if role_pricing else None
    sim_pricing = role_pricing.get("simulator") if role_pricing else None
    judge_pricing = None
    if role_pricing:
        judge_rates = [v for k, v in role_pricing.items() if k.startswith("judge-")]
        judge_pricing = {
            "input_price_per_token": max(v["input_price_per_token"] for v in judge_rates),
            "output_price_per_token": max(v["output_price_per_token"] for v in judge_rates),
        }

    callers: list[_ArmCaller] = []
    arm_evals: dict[str, DecisionPointEvaluation] = {}
    arm_results: dict[str, list[ContinuationResult]] = {}
    ledger = MiningBudgetLedger(float(max_budget_usd))
    try:
        for arm, appendix in (
            ("baseline", validated.prev_text),
            ("candidate", validated.projected_text),
        ):
            arm_callers: list[_ArmCaller] = []
            cont_caller = _build_arm_caller(
                arm=arm,
                kind="continuation",
                model=model,
                offline=offline,
                session=session,
            )
            arm_callers.append(cont_caller)
            sim_caller = None
            if resolved_sim is not None:
                sim_caller = _build_arm_caller(
                    arm=arm,
                    kind="simulator",
                    model=resolved_sim,
                    offline=offline,
                    session=session,
                )
                arm_callers.append(sim_caller)
            judge_callers: list[_ArmCaller] = []
            for name in judge_names:
                judge_caller = _build_arm_caller(
                    arm=arm,
                    kind="judge",
                    model=name,
                    offline=offline,
                    session=session,
                    auto_context=True,
                )
                arm_callers.append(judge_caller)
                judge_callers.append(judge_caller)
            callers.extend(arm_callers)
            evaluation, results = _run_arm(
                arm=arm,
                benchmark=benchmark,
                continuation_caller=cont_caller,
                simulator_caller=sim_caller,
                judge_callers=judge_callers,
                judge_names=judge_names,
                appendix_text=appendix,
                old_target_text=validated.prev_text,
                evaluated_model=model,
                max_turns=max_turns,
                simulator_model=resolved_sim,
                observations=observations,
                ledger=ledger,
                continuation_pricing=cont_pricing,
                simulator_pricing=sim_pricing,
                judge_pricing=judge_pricing,
                offline=offline,
                redactor=redactor,
                seed=seed,
                labels=labels_doc,
                allow_judge_mismatch=allow_judge_mismatch,
                allow_legacy=allow_legacy_labels,
            )
            arm_evals[arm] = evaluation
            arm_results[arm] = results
    except CassetteMismatchCliError:
        raise
    except GatewayUnavailableCliError:
        raise
    except CassetteMismatchError as exc:
        raise CassetteMismatchCliError(str(exc)) from None
    except InfraGatewayError as exc:
        raise GatewayUnavailableCliError(str(exc)) from None
    finally:
        try:
            asyncio.run(_close_callers(callers))
        except Exception:  # noqa: BLE001
            pass

    baseline_eval = arm_evals["baseline"]
    candidate_eval = arm_evals["candidate"]
    usage_records = {
        "baseline": _collect_usage_records(arm_results["baseline"]),
        "candidate": _collect_usage_records(arm_results["candidate"]),
    }
    cited_instance_ids = [f"{patch.trace_id}@step{patch.cut_step_index}"]
    issued_at = datetime.now(UTC).isoformat()
    evidence: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "policy_sha256": policy.policy_sha256,
        "patch_sha256": validated.patch_sha256,
        "patch_id": patch.patch_id,
        "workspace_root_id": policy.workspace_root_id,
        "target_path": patch.target_path,
        "target_generation": captured_generation,
        "prev_file_sha256": patch.expected_prev_file_sha256,
        "projected_file_sha256": validated.projected_file_sha256,
        "benchmark_sha256": benchmark.benchmark_sha256,
        "baseline_eval_sha256": baseline_eval.evaluation_sha256,
        "candidate_eval_sha256": candidate_eval.evaluation_sha256,
        "labels_sha256": labels_sha,
        "evaluated_intervention_sha256": compute_evaluated_intervention_sha256(
            validated.prev_text, validated.projected_text
        ),
        "issued_at": issued_at,
        "evaluated_model": model,
        "evaluated_model_pricing": pricing,
        "bundle_path": str(bundle_for_patch.resolve()),
        "benchmark_path": str(benchmark_file.resolve()),
        "seed": seed,
        "max_turns": max_turns if max_turns > 1 else None,
        "simulator_model": resolved_sim,
        "judge_models": judge_names,
        "allow_judge_mismatch": allow_judge_mismatch,
        "allow_legacy_unscoped": allow_legacy_labels,
        "labels_document": labels_doc,
        "baseline_system_appendix_sha256": hashlib.sha256(
            validated.prev_text.encode("utf-8")
        ).hexdigest(),
        "candidate_system_appendix_sha256": hashlib.sha256(
            validated.projected_text.encode("utf-8")
        ).hexdigest(),
        "baseline_eval": baseline_eval.model_dump(mode="json"),
        "candidate_eval": candidate_eval.model_dump(mode="json"),
        "usage_records": usage_records,
        "cited_failure_instance_ids": cited_instance_ids,
    }
    max_delta = policy.max_delta_cps
    if max_delta is None:
        raise CLIConfigError("operator policy missing max_delta_cps threshold")
    gate = compute_promotion_gate(
        evidence,
        cited_failure_instance_ids=cited_instance_ids,
        max_delta_cps=max_delta,
        min_repaired_flips=policy.min_repaired_flips,
    )
    evidence["gate"] = gate
    if redactor.contains_secret(canonical_json(evidence)):
        raise RetroPatchError("secret_leak_blocked", "promotion evidence contains secret material")
    evidence_sha = compute_evidence_sha256(evidence)
    evidence["evidence_sha256"] = evidence_sha
    summary = {
        "evidence_sha256": evidence_sha,
        "out_evidence": str(out_path),
        "gate": gate,
        "target_generation": captured_generation,
        "next_target_generation": captured_generation + 1,
    }
    if not gate["passed"]:
        print(json.dumps(summary, sort_keys=True))
        return EXIT_FAIL
    write_out_evidence(out_path, evidence, redactor)
    issued_row = {
        "evidence_sha256": evidence_sha,
        "policy_sha256": policy.policy_sha256,
        "patch_sha256": validated.patch_sha256,
        "workspace_root_id": policy.workspace_root_id,
        "target_path": patch.target_path,
        "target_generation": captured_generation,
        "prev_file_sha256": patch.expected_prev_file_sha256,
        "projected_file_sha256": validated.projected_file_sha256,
        "benchmark_sha256": benchmark.benchmark_sha256,
        "baseline_eval_sha256": baseline_eval.evaluation_sha256,
        "candidate_eval_sha256": candidate_eval.evaluation_sha256,
        "labels_sha256": labels_sha,
        "evaluated_intervention_sha256": evidence["evaluated_intervention_sha256"],
        "issued_at": issued_at,
    }
    with registry_exclusive_lock(registry_path):
        record_issued_evidence(registry_path, issued_row)
    print(
        json.dumps(
            {**summary, "issued": True, "captured_prev_file_sha256": captured_prev_sha},
            sort_keys=True,
        )
    )
    return EXIT_OK


__all__ = [
    "EVIDENCE_SCHEMA_VERSION",
    "compute_evaluated_intervention_sha256",
    "compute_evidence_sha256",
    "compute_promotion_gate",
    "execute_retro_verify",
    "load_evaluated_model_pricing",
]
