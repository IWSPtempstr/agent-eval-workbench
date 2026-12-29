"""`agenteval mine` and `agenteval eval-dp` command implementations."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import typer

from agent_eval_workbench.cli.common import (
    EXIT_FAIL,
    EXIT_OK,
    CassetteMismatchCliError,
    CLIConfigError,
    GatewayUnavailableCliError,
    parse_json_document,
    write_json_file,
)
from agent_eval_workbench.datasets.decision_point import (
    BehaviorMiner,
    BudgetExceededError,
    BudgetOvershootError,
    MiningBudgetLedger,
    SourceMutationError,
    assert_output_path_safe,
    snapshot_input_paths,
)
from agent_eval_workbench.evaluation.decision_point_judge import (
    DecisionPointContinuationRunner,
    DualAxisDecisionPointJudge,
)
from agent_eval_workbench.gateway.client import (
    CassetteMismatchError,
    ContentPolicyError,
    GatewayConfig,
    GatewayLLMClient,
    InfraGatewayError,
    ProviderTimeoutError,
)
from agent_eval_workbench.metrics.pricing import ModelPricing, PricingTable
from agent_eval_workbench.schemas.decision_point import DecisionPointBenchmark
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.storage.cassette_source import (
    load_cassette_source,
    make_cassette_responder,
)


class _PerCallGatewayClient:
    """Create and cleanly close a fresh GatewayLLMClient per event-loop call."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config

    async def complete(self, messages: Any, **overrides: Any) -> Any:
        client = GatewayLLMClient(self.config)
        try:
            return await client.complete(messages, **overrides)
        finally:
            await client.aclose()

    async def aclose(self) -> None:
        return None


class _MappedCaller:
    """Map gateway/cassette failures to public CLI exit-code exceptions."""

    def __init__(self, client: Any) -> None:
        self._client = client

    async def complete(self, messages: Any, **overrides: Any) -> Any:
        try:
            result = self._client.complete(messages, **overrides)
            if inspect.isawaitable(result):
                result = await result
            return result
        except CassetteMismatchError as exc:
            raise CassetteMismatchCliError(str(exc)) from None
        except (ContentPolicyError, ProviderTimeoutError):
            raise
        except InfraGatewayError as exc:
            raise GatewayUnavailableCliError(str(exc)) from None
        except httpx.HTTPError as exc:
            raise GatewayUnavailableCliError(
                f"gateway network error: {type(exc).__name__}"
            ) from None


def _build_clients(
    models: Mapping[str, str],
    *,
    offline: bool,
    cassette: str | Path | None,
    continuation_reasoning_effort: str | None = None,
) -> dict[str, Any]:
    responder: Any = None
    if offline:
        if cassette is None:
            raise GatewayUnavailableCliError(
                "offline mode requires --cassette recording for gateway-backed models"
            )
        source = load_cassette_source(cassette)
        if not source.exchanges and not source.wildcard_responses and not source.task_responses:
            raise CassetteMismatchCliError("cassette contains no recorded responses")
        responder = make_cassette_responder(source)
    elif not os.getenv("OPENAI_API_KEY"):
        raise GatewayUnavailableCliError(
            "missing gateway credentials and no offline cassette fallback"
        )
    clients: dict[str, GatewayLLMClient] = {}
    for role, model in models.items():
        use_effort = continuation_reasoning_effort if role == "continuation" else None
        config = GatewayConfig(
            model=model,
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=None if offline else os.getenv("OPENAI_API_KEY"),
            request_timeout_s=120.0,
            max_retries=0 if offline else 2,
            backoff_base_s=0.0 if offline else 1.0,
            backoff_max_s=0.0 if offline else 4.0,
            allow_reasoning_effort=use_effort is not None,
            reasoning_effort=use_effort,
            offline=offline,
            cassette_responder=responder if offline else None,
        )
        clients[role] = _PerCallGatewayClient(config)
    return clients


def _close_clients(clients: Sequence[Any]) -> None:
    targets = list(clients)
    if not targets:
        return

    async def close_all() -> None:
        for client in targets:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass

    try:
        asyncio.run(close_all())
    except Exception:  # noqa: BLE001
        pass


def _validate_budget(value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise CLIConfigError("--max-budget-usd must be a finite non-negative number")
    return float(value)


def _load_role_pricing_map(
    role_models: Mapping[str, str], *, pricing_path: str | Path | None = None
) -> dict[str, dict[str, float]]:
    from agent_eval_workbench.metrics.pricing import default_pricing_path

    path = Path(pricing_path) if pricing_path is not None else default_pricing_path()
    if not path.is_file():
        raise CLIConfigError(f"online dispatch refused: pricing table not found: {path}")
    try:
        table = PricingTable.from_yaml(path)
    except Exception as exc:  # noqa: BLE001 - fail closed on malformed pricing
        raise CLIConfigError(f"failed to load pricing table {path}: {exc}") from None
    rates: dict[str, ModelPricing] = dict(table.models)
    by_role: dict[str, dict[str, float]] = {}
    for role, model in role_models.items():
        pricing = rates.get(model)
        if pricing is None:
            raise CLIConfigError(f"online dispatch refused: no pricing entry for model {model!r}")
        input_price = pricing.input_per_million / 1_000_000.0
        output_price = pricing.output_per_million / 1_000_000.0
        if input_price <= 0.0 or output_price <= 0.0:
            raise CLIConfigError(
                f"online dispatch refused: non-positive pricing for model {model!r}"
            )
        by_role[role] = {
            "input_price_per_token": input_price,
            "output_price_per_token": output_price,
        }
    return by_role


def _load_online_pricing(
    role_models: Mapping[str, str], *, pricing_path: str | Path | None = None
) -> dict[str, float]:
    by_role = _load_role_pricing_map(role_models, pricing_path=pricing_path)
    return {
        "input_price_per_token": max(v["input_price_per_token"] for v in by_role.values()),
        "output_price_per_token": max(v["output_price_per_token"] for v in by_role.values()),
    }


def _has_overlapping_digests(raw_digests: list[str]) -> bool:
    """Return True if any digest is malformed/empty or two digests are prefix-aliases."""
    normalized = sorted(d.strip().lower().removeprefix("sha256:") for d in raw_digests)
    if any(not d or any(ch not in "0123456789abcdef" for ch in d) for d in normalized):
        return True
    return any(b.startswith(a) for a, b in zip(normalized, normalized[1:], strict=False))


def _cassette_requires_serial(cassette: str | Path | None) -> bool:
    if cassette is None:
        return False
    candidate = Path(cassette)
    if candidate.is_file():
        try:
            doc = parse_json_document(candidate)
        except Exception:  # noqa: BLE001
            return True
        if isinstance(doc, Mapping):
            exchanges = doc.get("exchanges")
            if (
                isinstance(exchanges, list)
                and exchanges
                and not doc.get("responses")
                and not doc.get("wildcard_responses")
                and not doc.get("task_responses")
            ):
                digests: list[str] = []
                for ex in exchanges:
                    if not isinstance(ex, Mapping):
                        return True
                    digest = ex.get("request_digest") or ex.get("digest")
                    if not digest:
                        return True
                    digests.append(str(digest))
                return _has_overlapping_digests(digests)
    try:
        source = load_cassette_source(cassette)
    except Exception:  # noqa: BLE001 - let client builder surface cassette errors
        return True
    if source.wildcard_responses or source.task_responses:
        return True
    src_digests: list[str] = []
    for ex in source.exchanges:
        if isinstance(ex, Mapping):
            digest = ex.get("request_digest") or ex.get("digest")
        else:
            digest = getattr(ex, "request_digest", None) or getattr(ex, "digest", None)
        if not digest:
            return True
        src_digests.append(str(digest))
    return _has_overlapping_digests(src_digests)


def execute_mine(
    input_paths: Sequence[str | Path] | None,
    *,
    query: str | None = None,
    behavior_id: str | None = None,
    out: str | Path,
    k_min: int = 5,
    k_max: int = 50,
    max_rounds: int = 3,
    max_candidates: int = 50,
    max_budget_usd: float = 0.50,
    seed: int = 42,
    strong_model: str | None = None,
    fast_model: str | None = None,
    reviewer_model: str | None = None,
    cassette: str | Path | None = None,
    offline: bool = False,
    pricing_path: str | Path | None = None,
    audit_negatives: int = 0,
) -> int:
    """Mine a decision-point benchmark from input bundles; return CLI exit code."""

    paths = list(input_paths or [])
    if not paths:
        raise CLIConfigError("--input is required at least once")
    if not behavior_id and not (isinstance(query, str) and query.strip()):
        raise CLIConfigError("at least one of --query or --behavior-id is required")
    if out is None:
        raise CLIConfigError("--out is required")
    if k_min < 1 or k_max < k_min:
        raise CLIConfigError("require --k-min >= 1 and --k-max >= --k-min")
    if max_rounds < 1:
        raise CLIConfigError("--max-rounds must be >= 1")
    if max_candidates < 0:
        raise CLIConfigError("--max-candidates must be >= 0")
    if (
        isinstance(audit_negatives, bool)
        or not isinstance(audit_negatives, int)
        or audit_negatives < 0
    ):
        raise CLIConfigError("--audit-negatives must be an integer >= 0")
    budget = _validate_budget(max_budget_usd)
    roles = {
        "strong": strong_model or "strong-model",
        "reviewer": reviewer_model or "reviewer-model",
        "fast": fast_model or "fast-model",
    }
    ledger = MiningBudgetLedger(budget)
    clients: dict[str, GatewayLLMClient] = {}
    try:
        clients = _build_clients(roles, offline=offline, cassette=cassette)
        online_pricing = None if offline else _load_online_pricing(roles, pricing_path=pricing_path)
        miner = BehaviorMiner(
            strong_llm=clients["strong"],
            reviewer_llm=clients["reviewer"],
            fast_llm=clients["fast"],
            ledger=ledger,
            max_budget_usd=budget,
            max_rounds=max_rounds,
            max_candidates=max_candidates,
            seed=seed,
            k_min=k_min,
            k_max=k_max,
            pricing=online_pricing,
            model_roles=roles,
            audit_negatives=audit_negatives,
        )
        try:
            report, _benchmark = miner.mine(
                behavior_id=behavior_id,
                query=query,
                input_paths=paths,
                out_path=out,
                seed=seed,
                max_rounds=max_rounds,
                max_candidates=max_candidates,
                k_min=k_min,
                k_max=k_max,
                ledger=ledger,
                offline=offline,
                audit_negatives=audit_negatives,
            )
        except (BudgetExceededError, BudgetOvershootError) as exc:
            typer.echo(f"error: {SecretRedactor().redact_text(str(exc))}", err=True)
            return EXIT_FAIL
        except CassetteMismatchError as exc:
            raise CassetteMismatchCliError(str(exc)) from None
        except (ContentPolicyError, ProviderTimeoutError):
            raise
        except InfraGatewayError as exc:
            raise GatewayUnavailableCliError(str(exc)) from None
        except httpx.HTTPError as exc:
            raise GatewayUnavailableCliError(
                f"gateway network error: {type(exc).__name__}"
            ) from None
        except SourceMutationError as exc:
            raise CLIConfigError(str(exc)) from None
        typer.echo(json.dumps(report.model_dump(mode="json"), sort_keys=True))
        return EXIT_OK if report.outcome == "built" else EXIT_FAIL
    finally:
        _close_clients(list(clients.values()))


def execute_eval_dp(
    benchmark: str | Path,
    *,
    model: str | None = None,
    out: str | Path,
    judge_models: Sequence[str] | None = None,
    calibration_labels: str | Path | None = None,
    seed: int = 42,
    max_budget_usd: float = 0.50,
    cassette: str | Path | None = None,
    offline: bool = False,
    allow_judge_mismatch: bool = False,
    allow_legacy_labels: bool = False,
    max_turns: int = 1,
    bundles: Sequence[str | Path] | None = None,
    simulator_model: str | None = None,
    allow_same_simulator_model: bool = False,
    pricing_path: str | Path | None = None,
    concurrency: int = 1,
    system_appendix: str | Path | None = None,
    reasoning_effort: str | None = None,
) -> int:
    """Evaluate single- or multi-turn decision-point continuations and write artifact."""

    if out is None:
        raise CLIConfigError("--out is required")
    if not isinstance(max_turns, int) or isinstance(max_turns, bool) or not (1 <= max_turns <= 5):
        raise CLIConfigError("--max-turns must be an integer between 1 and 5")
    if (
        not isinstance(concurrency, int)
        or isinstance(concurrency, bool)
        or not (1 <= concurrency <= 16)
    ):
        raise CLIConfigError("--concurrency must be an integer between 1 and 16")
    effective_concurrency = 1 if (offline and _cassette_requires_serial(cassette)) else concurrency
    bundle_paths = [Path(p) for p in (bundles or ())]
    if max_turns == 1:
        if bundle_paths or simulator_model is not None or allow_same_simulator_model:
            raise CLIConfigError(
                "--bundle, --simulator-model, and --allow-same-simulator-model "
                "require --max-turns > 1"
            )
    elif not bundle_paths:
        raise CLIConfigError("--max-turns > 1 requires at least one --bundle")
    budget = _validate_budget(max_budget_usd)
    benchmark_path = Path(benchmark)
    out_path = Path(out)
    guard_inputs = [benchmark_path, *bundle_paths]
    if calibration_labels is not None:
        guard_inputs.append(Path(calibration_labels))
    snapshots = snapshot_input_paths(guard_inputs)
    assert_output_path_safe(out_path, snapshots)
    appendix_text: str | None = None
    if system_appendix is not None:
        from agent_eval_workbench.analysis.retro_policy import read_system_appendix

        appendix_text = read_system_appendix(
            system_appendix,
            workspace_root=Path.cwd().resolve(),
            alias_paths=[benchmark_path, out_path, *bundle_paths]
            + ([Path(calibration_labels)] if calibration_labels is not None else []),
        )
        if not appendix_text.strip():
            raise CLIConfigError("--system-appendix must be non-empty")
    document = parse_json_document(benchmark_path)
    try:
        bench = DecisionPointBenchmark.model_validate(document)
    except (ValueError, TypeError) as exc:
        raise CLIConfigError(f"invalid decision_point_benchmark: {exc}") from None
    labels: Any = None
    if calibration_labels is not None:
        loaded_labels = parse_json_document(calibration_labels)
        if not isinstance(loaded_labels, (Mapping, list)):
            raise CLIConfigError("calibration labels must be a JSON object or list")
        labels = loaded_labels
    continuation_model = model or "evaluated-model"
    judge_names = list(judge_models or []) or [continuation_model]
    resolved_sim_model: str | None = None
    observations_by_instance: dict[str, list[Any]] = {}
    if max_turns > 1:
        from agent_eval_workbench.evaluation.decision_point_rollout import (
            extract_pre_mutation_observations,
        )
        from agent_eval_workbench.schemas.trajectory import EvalBundle

        resolved_sim_model = simulator_model or judge_names[0]
        if resolved_sim_model == continuation_model and not allow_same_simulator_model:
            raise CLIConfigError(
                "--simulator-model cannot equal --model without --allow-same-simulator-model"
            )
        bundles_by_id: dict[str, EvalBundle] = {}
        traces_by_bundle: dict[str, dict[str, Any]] = {}
        for bpath in bundle_paths:
            bdoc = parse_json_document(bpath)
            try:
                bundle = EvalBundle.model_validate(bdoc)
            except (ValueError, TypeError) as exc:
                raise CLIConfigError(f"invalid EvalBundle {bpath}: {exc}") from None
            if bundle.bundle_id in bundles_by_id:
                raise CLIConfigError(f"duplicate bundle_id {bundle.bundle_id}")
            tmap: dict[str, Any] = {}
            for traj in bundle.trajectories:
                if traj.trace_id in tmap:
                    raise CLIConfigError(f"duplicate trace_id {traj.trace_id!r} in {bpath}")
                tmap[traj.trace_id] = traj
            bundles_by_id[bundle.bundle_id] = bundle
            traces_by_bundle[bundle.bundle_id] = tmap
        redactor = SecretRedactor()
        for inst in bench.instances:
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
            observations_by_instance[inst.instance_id] = obs

    role_models: dict[str, str] = {"continuation": continuation_model}
    for index, name in enumerate(judge_names):
        role_models[f"judge-{index}"] = name
    if resolved_sim_model is not None:
        role_models["simulator"] = resolved_sim_model
    ledger = MiningBudgetLedger(budget)
    clients: dict[str, GatewayLLMClient] = {}
    try:
        clients = _build_clients(
            role_models,
            offline=offline,
            cassette=cassette,
            continuation_reasoning_effort=reasoning_effort,
        )
        role_pricing = (
            None if offline else _load_role_pricing_map(role_models, pricing_path=pricing_path)
        )
        cont_pricing = role_pricing["continuation"] if role_pricing is not None else None
        sim_pricing = role_pricing.get("simulator") if role_pricing is not None else None
        judge_pricing_map: dict[str, float] | None = None
        if role_pricing is not None:
            judge_rates = [v for k, v in role_pricing.items() if k.startswith("judge-")]
            if judge_rates:
                judge_pricing_map = {
                    "input_price_per_token": max(v["input_price_per_token"] for v in judge_rates),
                    "output_price_per_token": max(v["output_price_per_token"] for v in judge_rates),
                }
        callers = {role: _MappedCaller(client) for role, client in clients.items()}
        redactor = SecretRedactor()
        if max_turns > 1:
            from agent_eval_workbench.evaluation.decision_point_rollout import (
                DecisionPointRolloutRunner,
            )

            runner: Any = DecisionPointRolloutRunner(
                callers["continuation"],
                callers["simulator"],
                evaluated_model=continuation_model,
                simulator_model=resolved_sim_model or judge_names[0],
                max_turns=max_turns,
                observations_by_instance=observations_by_instance,
                ledger=ledger,
                continuation_pricing=cont_pricing,
                simulator_pricing=sim_pricing,
                offline=offline,
                redactor=redactor,
                concurrency=effective_concurrency,
                system_appendix=appendix_text,
            )
        else:
            runner = DecisionPointContinuationRunner(
                callers["continuation"],
                evaluated_model=continuation_model,
                ledger=ledger,
                pricing=cont_pricing,
                offline=offline,
                redactor=redactor,
                concurrency=effective_concurrency,
                system_appendix=appendix_text,
            )
        judge = DualAxisDecisionPointJudge(
            judges=[(name, callers[f"judge-{index}"]) for index, name in enumerate(judge_names)],
            seed=seed,
            evaluated_model=continuation_model,
            runner=runner,
            redactor=redactor,
        )
        try:
            evaluation = judge.evaluate(
                bench,
                runner=runner,
                seed=seed,
                human_labels=labels,
                allow_judge_mismatch=allow_judge_mismatch,
                expected_evaluated_model=continuation_model,
                allow_legacy_unscoped=allow_legacy_labels,
                max_turns=max_turns if max_turns > 1 else None,
                simulator_model=resolved_sim_model,
                ledger=ledger,
                judge_pricing=judge_pricing_map,
                offline=offline,
                concurrency=effective_concurrency,
            )
        except (CassetteMismatchCliError, GatewayUnavailableCliError):
            raise
        except (
            BudgetExceededError,
            BudgetOvershootError,
            RuntimeError,
        ) as exc:
            typer.echo(f"error: {SecretRedactor().redact_text(str(exc))}", err=True)
            return EXIT_FAIL
        except ValueError as exc:
            raise CLIConfigError(str(exc)) from None
        from agent_eval_workbench.datasets.decision_point import (
            verify_input_snapshots,
        )

        verify_input_snapshots(snapshots)
        from agent_eval_workbench.analysis.baseline_registry import check_calibration_staleness

        label_entries: list[Mapping[str, Any]] | None = None
        if isinstance(labels, list):
            label_entries = [r for r in labels if isinstance(r, Mapping)]
        elif isinstance(labels, Mapping) and isinstance(labels.get("records"), list):
            label_entries = [r for r in labels["records"] if isinstance(r, Mapping)]
        for warn in check_calibration_staleness(
            evaluation,
            expected_benchmark_sha256=bench.benchmark_sha256,
            label_records=label_entries,
        ):
            typer.echo(f"calibration_staleness: {warn}", err=True)
        payload = evaluation.model_dump(mode="json")
        write_json_file(out_path, payload, redactor=redactor)
        typer.echo(
            json.dumps(
                {
                    "out": str(out_path),
                    "evaluation_sha256": evaluation.evaluation_sha256,
                    "pass_rate": evaluation.pass_rate,
                    "raw_violation_rate": evaluation.raw_violation_rate,
                },
                sort_keys=True,
            )
        )
        return EXIT_OK
    finally:
        _close_clients(list(clients.values()))
