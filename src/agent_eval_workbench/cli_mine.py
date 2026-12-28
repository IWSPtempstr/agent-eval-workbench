"""`agenteval mine` and `agenteval eval-dp` command implementations."""

from __future__ import annotations

import asyncio
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import typer

from agent_eval_workbench.cli_cassette import load_cassette_source, make_cassette_responder
from agent_eval_workbench.cli_common import (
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
    GatewayConfig,
    GatewayLLMClient,
    InfraGatewayError,
)
from agent_eval_workbench.metrics.pricing import ModelPricing, PricingTable
from agent_eval_workbench.schemas.decision_point import DecisionPointBenchmark
from agent_eval_workbench.security import SecretRedactor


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
            return await self._client.complete(messages, **overrides)
        except CassetteMismatchError as exc:
            raise CassetteMismatchCliError(str(exc)) from None
        except InfraGatewayError as exc:
            raise GatewayUnavailableCliError(str(exc)) from None
        except httpx.HTTPError as exc:
            raise GatewayUnavailableCliError(
                f"gateway network error: {type(exc).__name__}"
            ) from None


def _build_clients(
    models: Mapping[str, str], *, offline: bool, cassette: str | Path | None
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
        config = GatewayConfig(
            model=model,
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=None if offline else os.getenv("OPENAI_API_KEY"),
            request_timeout_s=120.0,
            max_retries=0,
            backoff_base_s=0.0,
            backoff_max_s=0.0,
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


def _load_online_pricing(role_models: Mapping[str, str]) -> dict[str, float]:
    repo_root = Path(__file__).resolve().parents[2]
    config_dir = repo_root / "configs"
    rates: dict[str, ModelPricing] = {}
    loaded = False
    for filename in ("pricing.v2.yaml", "pricing.v1.yaml"):
        path = config_dir / filename
        if not path.is_file():
            continue
        try:
            table = PricingTable.from_yaml(path)
        except Exception as exc:  # noqa: BLE001 - fail closed on malformed pricing
            raise CLIConfigError(f"failed to load pricing table {path}: {exc}") from None
        loaded = True
        for model_id, pricing in table.models.items():
            rates.setdefault(model_id, pricing)
    if not loaded:
        raise CLIConfigError("online dispatch refused: repository pricing table not found")
    input_prices: list[float] = []
    output_prices: list[float] = []
    for model in role_models.values():
        pricing = rates.get(model)
        if pricing is None:
            raise CLIConfigError(f"online dispatch refused: no pricing entry for model {model!r}")
        input_price = pricing.input_per_million / 1_000_000.0
        output_price = pricing.output_per_million / 1_000_000.0
        if input_price <= 0.0 or output_price <= 0.0:
            raise CLIConfigError(
                f"online dispatch refused: non-positive pricing for model {model!r}"
            )
        input_prices.append(input_price)
        output_prices.append(output_price)
    return {
        "input_price_per_token": max(input_prices),
        "output_price_per_token": max(output_prices),
    }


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
        online_pricing = None if offline else _load_online_pricing(roles)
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
            )
        except (BudgetExceededError, BudgetOvershootError) as exc:
            typer.echo(f"error: {SecretRedactor().redact_text(str(exc))}", err=True)
            return EXIT_FAIL
        except CassetteMismatchError as exc:
            raise CassetteMismatchCliError(str(exc)) from None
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
) -> int:
    """Evaluate single- or multi-turn decision-point continuations and write artifact."""

    if out is None:
        raise CLIConfigError("--out is required")
    if not isinstance(max_turns, int) or isinstance(max_turns, bool) or not (1 <= max_turns <= 5):
        raise CLIConfigError("--max-turns must be an integer between 1 and 5")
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
        clients = _build_clients(role_models, offline=offline, cassette=cassette)
        online_pricing = None if offline else _load_online_pricing(role_models)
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
                continuation_pricing=online_pricing,
                simulator_pricing=online_pricing,
                offline=offline,
                redactor=redactor,
            )
        else:
            runner = DecisionPointContinuationRunner(
                callers["continuation"],
                evaluated_model=continuation_model,
                ledger=ledger,
                pricing=online_pricing,
                offline=offline,
                redactor=redactor,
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
                judge_pricing=online_pricing,
                offline=offline,
            )
        except (BudgetExceededError, BudgetOvershootError) as exc:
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
