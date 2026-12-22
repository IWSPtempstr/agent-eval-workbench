"""Cassette recording/playback and CLI metadata matching for `agenteval run`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.cli_cassette import (
    CassetteSource,
    bundle_cli_metadata,
    bundle_trajectory_signature,
)
from agent_eval_workbench.cli_common import (
    CassetteMismatchCliError,
    CLIConfigError,
    redacted_bundle,
    write_eval_bundle,
    write_json_file,
)
from agent_eval_workbench.cli_run_ingest import _ADAPTER_META_MAP, _BENCHMARK_MAP, _parse_domains
from agent_eval_workbench.sandbox import CassetteStore
from agent_eval_workbench.schemas.trajectory import EvalBundle
from agent_eval_workbench.security import SecretRedactor


def _cli_meta(
    *,
    benchmark: str,
    adapter: str,
    model: str | None,
    domains: list[str],
    seed: int,
    trials: int,
    input_sha256: str | None,
    max_steps: int,
    harness_sha: str | None,
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "adapter": adapter,
        "model": model,
        "domains": domains,
        "seed": seed,
        "trials": trials,
        "input_sha256": input_sha256,
        "max_steps": max_steps,
        "harness_spec_sha256": harness_sha,
    }


def _metadata_mismatch(stored: Mapping[str, Any], current: Mapping[str, Any]) -> str | None:
    if not stored:
        return None
    for key in ("benchmark", "adapter", "model", "seed", "trials", "max_steps"):
        if key not in stored:
            continue
        expected, actual = stored.get(key), current.get(key)
        if key == "benchmark":
            expected = _BENCHMARK_MAP.get(str(expected), str(expected))
            actual = _BENCHMARK_MAP.get(str(actual), str(actual))
        if expected != actual:
            return f"metadata mismatch on {key}: recorded={expected!r}, requested={actual!r}"
    for key in ("input_sha256", "harness_spec_sha256"):
        if key not in stored:
            continue
        recorded, requested = stored.get(key), current.get(key)
        if key == "input_sha256" and (recorded is None or requested is None):
            continue
        if recorded != requested:
            return f"metadata mismatch on {key}"
    if "domains" in stored or "domain" in stored:
        expected_domains = stored.get("domains")
        if expected_domains is None and stored.get("domain") is not None:
            expected_domains = stored.get("domain")
        if isinstance(expected_domains, str):
            expected_domains = _parse_domains(expected_domains)
        if expected_domains is None:
            expected_domains = []
        actual_domains = current.get("domains") or []
        if actual_domains and sorted(str(item) for item in expected_domains) != sorted(
            str(item) for item in actual_domains
        ):
            return "metadata mismatch on domain"
    return None


def _validate_recorded_bundle(document: Any) -> EvalBundle:
    if not isinstance(document, Mapping):
        raise CLIConfigError("recorded EvalBundle cassette entry must be a JSON object")
    try:
        return EvalBundle.model_validate(dict(document))
    except (ValidationError, ValueError, TypeError) as exc:
        raise CLIConfigError(f"invalid recorded EvalBundle schema: {exc}") from exc


def validate_offline_external_cassette(
    source: CassetteSource,
    *,
    current_meta: Mapping[str, Any],
    current_adapter: str,
    model_explicit: bool,
) -> None:
    """Reject mismatched cassettes before any external adapter is constructed."""

    if source.is_response_cassette:
        if source.response_metadata:
            mismatch = _metadata_mismatch(source.response_metadata, current_meta)
            if mismatch is not None:
                raise CassetteMismatchCliError(mismatch)
        if current_adapter not in {"reference", "harness"}:
            raise CassetteMismatchCliError(
                f"cassette contains no recorded adapter responses for {current_adapter}"
            )
        if not source.task_responses:
            raise CassetteMismatchCliError("cassette contains no recorded responses")
        return
    if source.bundles:
        _select_cassette_bundle(
            source,
            current_meta=current_meta,
            current_adapter=current_adapter,
            model_explicit=model_explicit,
            input_signature=None,
        )
        return
    raise CassetteMismatchCliError(
        f"cassette contains no recorded adapter responses for {current_adapter}"
    )


def _select_cassette_bundle(
    source: CassetteSource,
    *,
    current_meta: Mapping[str, Any],
    current_adapter: str,
    model_explicit: bool,
    input_signature: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if not source.bundles:
        raise CassetteMismatchCliError("cassette contains no recorded EvalBundle snapshot")
    reasons: list[str] = []
    for bundle in source.bundles:
        _validate_recorded_bundle(bundle)
        stored_meta = bundle_cli_metadata(bundle)
        if stored_meta:
            mismatch = _metadata_mismatch(stored_meta, current_meta)
            if mismatch is not None:
                reasons.append(mismatch)
                continue
            return bundle
        if input_signature is not None:
            stored_sig = bundle_trajectory_signature(bundle)
            if len(stored_sig) == len(input_signature) and all(
                stored.get("trace_id") == sig.get("trace_id")
                and stored.get("task_id") == sig.get("task_id")
                for stored, sig in zip(stored_sig, input_signature, strict=True)
            ):
                return bundle
            reasons.append("recorded trajectory identity differs from input")
            continue
        if _fallback_bundle_meta_match(
            bundle,
            current_adapter=current_adapter,
            model_explicit=model_explicit,
            current_model=current_meta.get("model"),
        ):
            return bundle
        reasons.append("recorded trajectory metadata differs from requested adapter/model")
    detail = reasons[0] if reasons else "no matching cassette bundle"
    raise CassetteMismatchCliError(detail)


def _fallback_bundle_meta_match(
    bundle: Mapping[str, Any],
    *,
    current_adapter: str,
    model_explicit: bool,
    current_model: Any = None,
) -> bool:
    trajectories = None
    for key in ("trajectories", "traces", "trajectory_irs"):
        if isinstance(bundle.get(key), list):
            trajectories = bundle[key]
            break
    if not trajectories:
        return True
    expected_adapter = _ADAPTER_META_MAP.get(current_adapter, current_adapter)
    for item in trajectories:
        if not isinstance(item, Mapping):
            continue
        meta = item.get("agent_meta") if isinstance(item.get("agent_meta"), Mapping) else {}
        adapter_type = meta.get("adapter_type")
        if adapter_type is not None and adapter_type != expected_adapter:
            return False
        model_name = meta.get("model_name")
        if model_explicit and isinstance(model_name, str) and current_model is not None:
            if model_name != str(current_model):
                return False
    return True


def _write_cassette_bundle(
    bundle: EvalBundle, cassette_path: str | Path, redactor: SecretRedactor
) -> None:
    target = Path(cassette_path)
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


def _emit_bundle_document(document: Any, out: str | Path, redactor: SecretRedactor) -> Path:
    target = Path(out)
    bundle = _validate_recorded_bundle(document)
    return write_eval_bundle(bundle, target, redactor=redactor)
