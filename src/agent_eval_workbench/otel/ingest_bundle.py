"""`agenteval ingest` passive OTel/Messages ingestion command implementation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli.common import (
    CassetteMismatchCliError,
    CLIConfigError,
    redacted_bundle,
    write_eval_bundle,
    write_json_file,
)
from agent_eval_workbench.otel.importer import extract_otel_span_metadata
from agent_eval_workbench.otel.ingest import (
    benchmark_value,
    file_sha256,
    ingest_passive_trajectories,
    parse_domains,
)
from agent_eval_workbench.schemas.trajectory import EvalBundle, TrajectoryIR
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.storage.cassette import CassetteStore
from agent_eval_workbench.storage.cassette_gate import metadata_mismatch
from agent_eval_workbench.storage.cassette_source import (
    CassetteSource,
    bundle_cli_metadata,
    bundle_trajectory_signature,
    load_cassette_source,
)

_DERIVED_KEYS = frozenset(
    {
        "derived",
        "derived_records",
        "records",
        "metrics",
        "evaluations",
        "costs",
        "attributions",
        "cli",
    }
)


def _assemble_ingest_bundle(
    trajectories: list[TrajectoryIR],
    *,
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
    span_metadata: Mapping[str, Any] | None = None,
) -> EvalBundle:
    extra = {"derived": {"evaluations": [], "costs": [], "metrics": [], "attributions": []}}
    execution_metadata = dict(extra)
    if span_metadata:
        execution_metadata["otel_span_metadata"] = span_metadata
    execution_metadata["cli"] = dict(cli_meta)
    data: dict[str, Any] = {
        "trajectories": [traj.model_dump(mode="json") for traj in trajectories],
        "execution_metadata": redactor.redact_obj(execution_metadata),
    }
    return EvalBundle.model_validate(data)


def _write_cassette_bundle(
    bundle: EvalBundle, cassette: str | Path, redactor: SecretRedactor
) -> None:
    target = Path(cassette)
    clean = redacted_bundle(bundle, redactor)
    if target.exists() and target.is_dir() or target.suffix == "":
        target.mkdir(parents=True, exist_ok=True)
        CassetteStore.json_store(target, redactor=redactor).put(clean)
        return
    if target.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
        target.parent.mkdir(parents=True, exist_ok=True)
        CassetteStore.sqlite_store(target, redactor=redactor).put(clean)
        return
    write_json_file(target, clean.model_dump(mode="json"), redactor=redactor)


def _select_recorded_bundle(
    source: CassetteSource,
    *,
    current_meta: Mapping[str, Any],
    trajectories: list[TrajectoryIR],
) -> dict[str, Any]:
    if not source.bundles:
        raise CassetteMismatchCliError("cassette contains no recorded EvalBundle snapshot")
    signature = [
        {"trace_id": traj.trace_id, "task_id": traj.task_id, "trial_index": traj.trial_index}
        for traj in trajectories
    ]
    reasons: list[str] = []
    for bundle in source.bundles:
        stored_meta = bundle_cli_metadata(bundle)
        if stored_meta:
            mismatch = metadata_mismatch(stored_meta, current_meta)
            if mismatch is not None:
                reasons.append(mismatch)
                continue
            return bundle
        stored_sig = bundle_trajectory_signature(bundle)
        if len(stored_sig) == len(signature) and all(
            stored.get("trace_id") == sig.get("trace_id")
            and stored.get("task_id") == sig.get("task_id")
            for stored, sig in zip(stored_sig, signature, strict=True)
        ):
            return bundle
        reasons.append("recorded trajectory identity differs from input")
    detail = reasons[0] if reasons else "no matching cassette bundle"
    raise CassetteMismatchCliError(detail)


def _fresh_ingest_bundle(
    matched: Any,
    *,
    cli_meta: Mapping[str, Any],
    redactor: SecretRedactor,
) -> EvalBundle:
    if not isinstance(matched, Mapping):
        raise CLIConfigError("recorded EvalBundle cassette entry must be a JSON object")
    stored = EvalBundle.model_validate(dict(matched))
    merged_meta = {
        key: value
        for key, value in (stored.execution_metadata or {}).items()
        if key not in _DERIVED_KEYS
    }
    merged_meta["derived"] = {
        "evaluations": [],
        "costs": [],
        "metrics": [],
        "attributions": [],
    }
    merged_meta["cli"] = dict(cli_meta)
    raw = stored.model_dump(mode="json")
    raw.pop("bundle_id", None)
    raw["execution_metadata"] = redactor.redact_obj(merged_meta)
    return EvalBundle.model_validate(raw)


def execute_ingest(
    input_path: str | Path | None,
    *,
    adapter: str = "passive_messages",
    benchmark: str = "custom",
    domain: str | None = None,
    model: str | None = None,
    seed: int = 42,
    cassette: str | Path | None = None,
    offline: bool = False,
    out: str | Path = "runs/ingest.eval.json",
) -> Path:
    """Ingest passive OTel/Messages JSONL into a redacted EvalBundle."""

    if adapter not in {"passive_otel", "passive_messages"}:
        raise CLIConfigError(f"unsupported --adapter for ingest: {adapter}")
    if input_path is None:
        raise CLIConfigError(f"--input is required for --adapter {adapter}")
    path = Path(input_path)
    if not path.is_file():
        raise CLIConfigError(f"file not found: {path}")
    if offline and cassette is None:
        raise CLIConfigError("offline mode requires --cassette recording")
    benchmark_id = benchmark_value(benchmark)
    domains = parse_domains(domain)
    domain_override = domains[0] if len(domains) == 1 else None
    current_meta: dict[str, Any] = {
        "benchmark": benchmark_id,
        "adapter": adapter,
        "model": model,
        "domains": domains,
        "seed": seed,
        "trials": 1,
        "input_sha256": file_sha256(path),
    }
    redactor = SecretRedactor()
    cassette_source = load_cassette_source(cassette) if cassette is not None and offline else None
    if cassette_source is not None and cassette_source.fingerprint is not None:
        current_meta["cassette_sha256"] = cassette_source.fingerprint
    trajectories = ingest_passive_trajectories(
        path,
        adapter=adapter,
        benchmark=benchmark,
        domain=domain_override,
        model=model,
        seed=seed,
    )
    span_metadata = extract_otel_span_metadata(path) if adapter == "passive_otel" else {}
    if offline and cassette_source is not None:
        matched = _select_recorded_bundle(
            cassette_source,
            current_meta=current_meta,
            trajectories=trajectories,
        )
        fresh = _fresh_ingest_bundle(matched, cli_meta=current_meta, redactor=redactor)
        return write_eval_bundle(fresh, out, redactor=redactor)
    bundle = _assemble_ingest_bundle(
        trajectories,
        cli_meta=current_meta,
        redactor=redactor,
        span_metadata=span_metadata or None,
    )
    output_path = write_eval_bundle(bundle, out, redactor=redactor)
    if cassette is not None and not offline:
        _write_cassette_bundle(bundle, cassette, redactor)
    return output_path


__all__ = ["execute_ingest"]
