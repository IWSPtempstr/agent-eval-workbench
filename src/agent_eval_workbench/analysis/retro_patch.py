"""Single-target RetroPatch schema, renderer, and Law 5 trusted-attribution binding."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from agent_eval_workbench.analysis.retro_policy import (
    ALLOWED_INSTRUCTION_SUFFIXES,
    PROTECTED_PATH_PREFIXES,
    OperatorPolicy,
    RetroPatchError,
    check_law3_limits,
    compute_policy_sha256,
    is_protected_relative_path,
    is_safe_instruction_target,
    load_operator_policy,
    normalize_instruction_text,
    path_is_protected_under,
    read_system_appendix,
    render_diff_preview,
    render_operations,
    safe_open_read_bytes,
    validate_out_evidence_path,
    validate_target_file,
    write_out_evidence,
)
from agent_eval_workbench.attribution.taxonomy import (
    AGENT_RX_CATEGORIES,
    CATEGORY_TO_AGENT_RX,
    deterministic_layer_mapping,
    is_auto_patchable_layer_dim,
    normalize_category,
)
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.security import SecretRedactor

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class RetroPatchOp(StrictImmutableModel):
    """One deterministic single-target edit operation."""

    op: Literal["add", "replace", "remove", "consolidate"]
    anchor_text: str | None = None
    content: str | None = None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_op_fields(self) -> RetroPatchOp:
        if not self.reason.strip():
            raise ValueError("operation reason must be non-empty")
        if self.anchor_text is not None and not self.anchor_text:
            raise ValueError("anchor_text must be None or non-empty")
        if self.op == "add":
            if not isinstance(self.content, str) or not self.content.strip():
                raise ValueError("add requires non-empty content")
        elif self.op == "remove":
            if not isinstance(self.anchor_text, str) or not self.anchor_text:
                raise ValueError("remove requires non-empty anchor_text")
            if self.content is not None:
                raise ValueError("remove requires content=None")
        else:
            if not isinstance(self.anchor_text, str) or not self.anchor_text:
                raise ValueError(f"{self.op} requires non-empty anchor_text")
            if not isinstance(self.content, str) or not self.content.strip():
                raise ValueError(f"{self.op} requires non-empty content")
        return self


class RetroPatch(StrictImmutableModel):
    """Single-target retrospective patch bound to one trusted failure attribution."""

    schema_version: str = "1.0.0"
    patch_id: str = Field(min_length=1)
    target_path: str = Field(min_length=1)
    expected_prev_file_sha256: str
    operations: tuple[RetroPatchOp, ...]
    verified_citations: tuple[dict[str, Any], ...]
    source_bundle_sha256: str
    trace_id: str = Field(min_length=1)
    cut_step_index: int = Field(ge=0)
    attribution_fingerprint: str
    benchmark_sha256: str
    instance_id: str | None = None
    agent_rx_category: str | None = None
    root_cause_layer: str | None = None
    learning_signature_dim: str | None = None
    reason: str | None = None
    source_bundle_path: str | None = None
    benchmark_path: str | None = None
    attribution_path: str | None = None
    attribution_result: dict[str, Any] | None = None
    patch_sha256: str | None = None
    projected_file_sha256: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_alias(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if "citations" in data and "verified_citations" not in data:
            data["verified_citations"] = data.pop("citations")
        if "prev_file_sha256" in data and "expected_prev_file_sha256" not in data:
            data["expected_prev_file_sha256"] = data.pop("prev_file_sha256")
        if "layer" in data and "root_cause_layer" not in data:
            data["root_cause_layer"] = data.pop("layer")
        for name in ("operations", "verified_citations"):
            if isinstance(data.get(name), list):
                data[name] = tuple(data[name])
        if isinstance(data.get("attribution_result"), Mapping):
            data["attribution_result"] = dict(data["attribution_result"])
        return data

    @model_validator(mode="after")
    def _validate_patch(self) -> RetroPatch:
        if not (1 <= len(self.operations) <= 10):
            raise ValueError("operations must contain 1..10 items")
        if not self.verified_citations:
            raise ValueError("verified_citations must be non-empty")
        for name, value in (
            ("expected_prev_file_sha256", self.expected_prev_file_sha256),
            ("source_bundle_sha256", self.source_bundle_sha256),
            ("attribution_fingerprint", self.attribution_fingerprint),
            ("benchmark_sha256", self.benchmark_sha256),
        ):
            if not isinstance(value, str) or not _SHA_RE.match(value):
                raise ValueError(f"{name} must be a 64-char lowercase SHA-256")
        if isinstance(self.cut_step_index, bool) or self.cut_step_index < 0:
            raise ValueError("cut_step_index must be an integer >= 0")
        expected_instance = f"{self.trace_id}@step{self.cut_step_index}"
        if self.instance_id is not None and self.instance_id != expected_instance:
            raise ValueError(f"instance_id must equal {expected_instance!r}")
        if self.patch_sha256 is not None and not _SHA_RE.match(self.patch_sha256):
            raise ValueError("patch_sha256 must be a 64-char lowercase SHA-256")
        if self.projected_file_sha256 is not None and not _SHA_RE.match(self.projected_file_sha256):
            raise ValueError("projected_file_sha256 must be a 64-char lowercase SHA-256")
        if self.schema_version != "1.0.0":
            raise ValueError("unsupported RetroPatch schema_version")
        return self


def compute_patch_sha256(patch: RetroPatch | Mapping[str, Any]) -> str:
    """Canonical hash of the patch payload excluding computed digest fields."""

    if isinstance(patch, RetroPatch):
        data = patch.model_dump(mode="json", exclude_none=True)
    elif isinstance(patch, Mapping):
        data = dict(patch)
    else:
        raise TypeError("patch must be RetroPatch or mapping")
    data.pop("patch_sha256", None)
    data.pop("projected_file_sha256", None)
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def _load_json_file(path: Path, label: str, error_code: str) -> dict[str, Any]:
    raw = safe_open_read_bytes(path, label=label)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RetroPatchError(error_code, f"{label} is not valid JSON") from None
    if not isinstance(doc, Mapping):
        raise RetroPatchError(error_code, f"{label} must be a JSON object")
    return dict(doc)


def _extract_attribution(bundle_doc: Mapping[str, Any], trace_id: str) -> Mapping[str, Any] | None:
    from agent_eval_workbench.analysis import formats as _fmt

    try:
        traces, _warnings = _fmt.index_raw_trajectories(bundle_doc)
    except Exception as exc:  # noqa: BLE001
        raise RetroPatchError("invalid_bundle", f"cannot index source bundle: {exc}") from exc
    trace = traces.get(trace_id)
    if trace is None:
        raise RetroPatchError("trace_not_found", "patch trace_id not found in source bundle")
    if isinstance(trace.attribution, Mapping):
        return trace.attribution
    return None


def _candidate_matches(candidate: Any, step: int) -> bool:
    return candidate.step_index == step or candidate.first_faulty_step == step


def _validate_law5(
    patch: RetroPatch,
    *,
    bundle_path: str | Path | None,
    benchmark_path: str | Path | None,
    attribution_path: str | Path | None,
    redactor: SecretRedactor,
) -> tuple[str, str, str]:
    from agent_eval_workbench.analysis.evidence_tools import verify_citations
    from agent_eval_workbench.schemas.decision_point import DecisionPointBenchmark
    from agent_eval_workbench.schemas.results import AttributionResult

    resolved_bundle = Path(bundle_path or patch.source_bundle_path or "")
    if not str(resolved_bundle) or str(resolved_bundle) == ".":
        raise RetroPatchError("missing_bundle", "Law 5 validation requires source bundle path")
    bundle_raw = safe_open_read_bytes(resolved_bundle, label="source bundle")
    if hashlib.sha256(bundle_raw).hexdigest() != patch.source_bundle_sha256:
        raise RetroPatchError("source_bundle_sha_mismatch", "source bundle bytes SHA mismatch")
    bundle_doc = _load_json_file(resolved_bundle, "source bundle", "invalid_bundle")

    resolved_benchmark = Path(benchmark_path or patch.benchmark_path or "")
    if not str(resolved_benchmark) or str(resolved_benchmark) == ".":
        raise RetroPatchError("missing_benchmark", "Law 5 validation requires benchmark path")
    bench_doc = _load_json_file(resolved_benchmark, "benchmark", "invalid_benchmark")
    try:
        benchmark = DecisionPointBenchmark.model_validate(bench_doc)
    except Exception as exc:  # noqa: BLE001
        raise RetroPatchError("invalid_benchmark", "benchmark schema invalid") from exc
    if benchmark.benchmark_sha256 != patch.benchmark_sha256:
        raise RetroPatchError("benchmark_sha_mismatch", "benchmark_sha256 binding mismatch")
    expected_instance = f"{patch.trace_id}@step{patch.cut_step_index}"
    instance = next(
        (inst for inst in benchmark.instances if inst.instance_id == expected_instance), None
    )
    if instance is None:
        raise RetroPatchError("instance_not_in_benchmark", "patch instance absent from benchmark")
    if (
        instance.source_bundle_sha256 != patch.source_bundle_sha256
        or instance.source_trace_id != patch.trace_id
        or instance.cut_step_index != patch.cut_step_index
    ):
        raise RetroPatchError(
            "instance_binding_mismatch", "benchmark instance does not match patch"
        )

    citations = [dict(c) if isinstance(c, Mapping) else c for c in patch.verified_citations]
    for citation in citations:
        if not isinstance(citation, Mapping):
            raise RetroPatchError("invalid_citation", "verified_citations entries must be objects")
        if citation.get("trace_id") != patch.trace_id:
            raise RetroPatchError("cross_trace_citation", "citation trace_id differs from patch")
        if citation.get("step_index") != patch.cut_step_index:
            raise RetroPatchError(
                "citation_step_mismatch", "citation step_index must match cut_step_index"
            )
        if not isinstance(citation.get("quote"), str) or not citation["quote"].strip():
            raise RetroPatchError("invalid_citation", "citation requires non-empty quote")
    verified = verify_citations(str(resolved_bundle), citations, redactor=redactor)
    if verified.get("status") != "ok" or verified.get("all_valid") is not True:
        raise RetroPatchError("citation_verification_failed", "verified_citations failed re-check")

    bundle_attr_doc = _extract_attribution(bundle_doc, patch.trace_id)
    if bundle_attr_doc is None:
        raise RetroPatchError(
            "missing_attribution", "trusted AttributionResult not found in locked source bundle"
        )
    try:
        attribution = AttributionResult.model_validate(dict(bundle_attr_doc))
    except Exception as exc:  # noqa: BLE001
        raise RetroPatchError(
            "invalid_attribution", "trusted AttributionResult schema invalid"
        ) from exc
    if attribution_path is not None:
        supplied_attr_doc = _load_json_file(
            Path(attribution_path), "attribution JSON", "invalid_attribution"
        )
        try:
            supplied_attr = AttributionResult.model_validate(dict(supplied_attr_doc))
        except Exception as exc:  # noqa: BLE001
            raise RetroPatchError(
                "invalid_attribution", "supplied AttributionResult schema invalid"
            ) from exc
        if supplied_attr.compute_result_fingerprint() != attribution.compute_result_fingerprint():
            raise RetroPatchError(
                "attribution_source_mismatch",
                "supplied attribution_path differs from locked source bundle attribution",
            )
    if patch.attribution_result is not None:
        try:
            patch_attr = AttributionResult.model_validate(dict(patch.attribution_result))
        except Exception as exc:  # noqa: BLE001
            raise RetroPatchError(
                "invalid_attribution", "patch attribution_result schema invalid"
            ) from exc
        if patch_attr.compute_result_fingerprint() != attribution.compute_result_fingerprint():
            raise RetroPatchError(
                "attribution_source_mismatch",
                "patch attribution_result differs from locked source bundle attribution",
            )
    if attribution.source_trace_id != patch.trace_id:
        raise RetroPatchError("cross_trace_attribution", "attribution trace_id mismatch")
    if attribution.verification_status == "inconclusive":
        raise RetroPatchError("inconclusive_attribution", "inconclusive attribution is not trusted")
    if attribution.compute_result_fingerprint() != patch.attribution_fingerprint:
        raise RetroPatchError(
            "attribution_fingerprint_mismatch", "attribution fingerprint mismatch"
        )
    if (
        attribution.first_faulty_step is not None
        and attribution.first_faulty_step != patch.cut_step_index
    ):
        raise RetroPatchError("failure_step_mismatch", "attribution first_faulty_step mismatch")

    candidates = list(attribution.root_cause_candidates)
    if not candidates:
        raise RetroPatchError("missing_candidate", "AttributionResult has no root_cause_candidates")
    chosen = next(
        (
            candidate
            for candidate in candidates
            if _candidate_matches(candidate, patch.cut_step_index)
        ),
        None,
    )
    if chosen is None:
        raise RetroPatchError("candidate_step_mismatch", "no candidate matches cited failure step")
    first = candidates[0]
    if (
        first.step_index is not None or first.first_faulty_step is not None
    ) and not _candidate_matches(first, patch.cut_step_index):
        raise RetroPatchError(
            "candidate_step_mismatch", "top-ranked candidate does not match failure step"
        )
    matching = [
        candidate for candidate in candidates if _candidate_matches(candidate, patch.cut_step_index)
    ]
    distinct_bindings = {
        (
            str(candidate.category).strip() if candidate.category is not None else "",
            str(candidate.agent_rx_category).strip()
            if candidate.agent_rx_category is not None
            else "",
        )
        for candidate in matching
    }
    if len(distinct_bindings) > 1:
        raise RetroPatchError("ambiguous_candidates", "multiple conflicting candidates match step")

    category_token = str(chosen.category).strip() if chosen.category is not None else ""
    if not category_token:
        raise RetroPatchError("missing_category", "selected candidate lacks category")
    try:
        normalized_cat = normalize_category(category_token)
        expected_rx = CATEGORY_TO_AGENT_RX.get(normalized_cat)
        category_key = normalized_cat.value
    except ValueError:
        expected_rx = None
        category_key = category_token
    mapping = deterministic_layer_mapping(category_key)
    if mapping is None:
        raise RetroPatchError(
            "unknown_category", "selected candidate category has no layer mapping"
        )

    top_rx = attribution.agent_rx_category
    if not isinstance(top_rx, str) or not top_rx.strip():
        raise RetroPatchError(
            "missing_agent_rx_category", "AttributionResult lacks agent_rx_category"
        )
    if top_rx not in {cat.value for cat in AGENT_RX_CATEGORIES} and category_key not in (
        "scorer_false_negative",
        "judge_false_negative",
    ):
        raise RetroPatchError("invalid_agent_rx_category", "unknown agent_rx_category")
    if expected_rx is not None and top_rx != expected_rx.value:
        raise RetroPatchError(
            "agent_rx_mismatch", "candidate.category and top-level agent_rx_category disagree"
        )
    if chosen.agent_rx_category is not None and chosen.agent_rx_category != top_rx:
        raise RetroPatchError("agent_rx_mismatch", "candidate agent_rx_category conflict")
    if patch.agent_rx_category is not None and patch.agent_rx_category != top_rx:
        raise RetroPatchError("agent_rx_mismatch", "patch agent_rx_category mismatch")

    layer, dim = mapping
    if not is_auto_patchable_layer_dim(layer, dim):
        if dim not in ("reasoning", "verification", "distractor"):
            raise RetroPatchError(
                "learning_signature_dim_not_auto_patchable",
                f"learning_signature_dim={dim!r} is not auto-patchable",
            )
        raise RetroPatchError(
            "layer_not_auto_patchable", f"root cause layer {layer!r} is not auto-patchable"
        )
    if patch.root_cause_layer is not None and patch.root_cause_layer != layer:
        raise RetroPatchError("layer_mismatch", "patch root_cause_layer mismatch")
    if patch.learning_signature_dim is not None and patch.learning_signature_dim != dim:
        raise RetroPatchError(
            "learning_signature_dim_mismatch", "patch learning_signature_dim mismatch"
        )
    if attribution.learning_signature_dim is not None and attribution.learning_signature_dim != dim:
        raise RetroPatchError(
            "learning_signature_dim_mismatch", "attribution learning_signature_dim mismatch"
        )
    return layer, dim, top_rx


@dataclass(frozen=True)
class ValidatedRetroPatch:
    """Fully rendered and Law 3/4/5 validated single-target patch."""

    patch: RetroPatch
    policy: OperatorPolicy
    target_file: Path
    prev_text: str
    projected_text: str
    prev_bytes: bytes
    projected_bytes: bytes
    patch_sha256: str
    projected_file_sha256: str
    layer: str | None
    learning_signature_dim: str | None
    agent_rx_category: str | None


def prepare_retro_patch(
    patch_doc: Mapping[str, Any] | RetroPatch,
    policy: OperatorPolicy,
    *,
    bundle_path: str | Path | None = None,
    benchmark_path: str | Path | None = None,
    attribution_path: str | Path | None = None,
    require_law5: bool = True,
    redactor: SecretRedactor | None = None,
) -> ValidatedRetroPatch:
    """Parse, render, and validate one patch against operator policy and trusted evidence."""

    active = redactor or SecretRedactor()
    if isinstance(patch_doc, RetroPatch):
        patch = patch_doc
    else:
        try:
            patch = RetroPatch.model_validate(dict(patch_doc))
        except Exception as exc:  # noqa: BLE001
            raise RetroPatchError(
                "invalid_patch_schema", f"RetroPatch schema invalid: {exc}"
            ) from exc
    payload = patch.model_dump(mode="json", exclude_none=True)
    if active.contains_secret(canonical_json(payload)):
        raise RetroPatchError("secret_leak_blocked", "patch contains secret material")

    target_file, prev_raw, prev_sha = validate_target_file(policy, patch.target_path)
    if prev_sha != patch.expected_prev_file_sha256:
        raise RetroPatchError(
            "prev_sha_mismatch", "expected_prev_file_sha256 does not match target"
        )
    try:
        prev_text = prev_raw.decode("utf-8")
    except UnicodeDecodeError:
        raise RetroPatchError("invalid_utf8", "target file is not valid UTF-8") from None
    if active.contains_secret(prev_text):
        raise RetroPatchError("secret_leak_blocked", "target file contains secret material")
    normalized_prev = normalize_instruction_text(prev_text)
    projected_text = render_operations(normalized_prev, patch.operations)
    if active.contains_secret(projected_text):
        raise RetroPatchError("secret_leak_blocked", "projected text contains secret material")
    projected_bytes = projected_text.encode("utf-8")
    projected_sha = hashlib.sha256(projected_bytes).hexdigest()
    if projected_sha == prev_sha:
        raise RetroPatchError("no_op_patch", "projected file SHA equals previous file SHA")
    patch_sha = compute_patch_sha256(patch)
    if patch.patch_sha256 is not None and patch.patch_sha256 != patch_sha:
        raise RetroPatchError("patch_sha_mismatch", "patch_sha256 does not match patch payload")
    if patch.projected_file_sha256 is not None and patch.projected_file_sha256 != projected_sha:
        raise RetroPatchError("projected_sha_mismatch", "projected_file_sha256 mismatch")
    check_law3_limits(policy, patch.target_path, normalized_prev, projected_text, patch.operations)

    layer: str | None = None
    dim: str | None = None
    rx: str | None = None
    if require_law5:
        layer, dim, rx = _validate_law5(
            patch,
            bundle_path=bundle_path,
            benchmark_path=benchmark_path,
            attribution_path=attribution_path,
            redactor=active,
        )
    return ValidatedRetroPatch(
        patch=patch,
        policy=policy,
        target_file=target_file,
        prev_text=normalized_prev,
        projected_text=projected_text,
        prev_bytes=prev_raw,
        projected_bytes=projected_bytes,
        patch_sha256=patch_sha,
        projected_file_sha256=projected_sha,
        layer=layer,
        learning_signature_dim=dim,
        agent_rx_category=rx,
    )


def validate_retro_patch_tool(
    patch_path: str,
    policy_path: str,
    bundle_path: str,
    benchmark_path: str,
    *,
    root_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    """Read-only MCP entry: validate one patch without writing anything to disk."""

    from agent_eval_workbench.analysis.io_safety import (
        AnalysisError,
        redact_deep,
        resolve_and_read_json,
    )

    active = redactor or SecretRedactor()
    try:
        _resolved_patch, patch_doc = resolve_and_read_json(patch_path, root_dir=root_dir)
        if root_dir is not None:
            for candidate in (Path(policy_path), Path(bundle_path), Path(benchmark_path)):
                resolved_root = root_dir.resolve()
                if not candidate.resolve().is_relative_to(resolved_root):
                    raise RetroPatchError("path_outside_root", "path escapes root_dir")
        if not isinstance(patch_doc, Mapping):
            raise RetroPatchError("invalid_patch_schema", "patch JSON must be an object")
        policy_file = Path(policy_path)
        policy = load_operator_policy(policy_file)
        if root_dir is not None:
            resolved_root = root_dir.resolve()
            if not policy.workspace_root.resolve().is_relative_to(resolved_root):
                raise RetroPatchError(
                    "path_outside_root", "policy workspace_root escapes MCP root_dir"
                )
            if not policy.registry_path.resolve().is_relative_to(resolved_root):
                raise RetroPatchError(
                    "path_outside_root", "policy registry_path escapes MCP root_dir"
                )
        validated = prepare_retro_patch(
            patch_doc,
            policy,
            bundle_path=bundle_path,
            benchmark_path=benchmark_path,
            redactor=active,
        )
        return redact_deep(
            {
                "status": "ok",
                "valid": True,
                "patch_id": validated.patch.patch_id,
                "target_path": validated.patch.target_path,
                "patch_sha256": validated.patch_sha256,
                "projected_file_sha256": validated.projected_file_sha256,
                "root_cause_layer": validated.layer,
                "learning_signature_dim": validated.learning_signature_dim,
                "agent_rx_category": validated.agent_rx_category,
                "system_appendix_preview": active.redact_text(validated.projected_text[:4000]),
                "diff_preview": render_diff_preview(
                    validated.prev_text, validated.projected_text, active
                ),
            },
            active,
        )
    except AnalysisError as exc:
        return redact_deep(
            {"status": "error", "valid": False, "error_code": exc.code, "message": exc.message},
            active,
        )
    except RetroPatchError as exc:
        return redact_deep(
            {
                "status": "error",
                "valid": False,
                "error_code": exc.error_code,
                "message": active.redact_text(str(exc)),
            },
            active,
        )


validate_retro_patch = validate_retro_patch_tool


__all__ = [
    "ALLOWED_INSTRUCTION_SUFFIXES",
    "OperatorPolicy",
    "PROTECTED_PATH_PREFIXES",
    "RetroPatch",
    "RetroPatchError",
    "RetroPatchOp",
    "ValidatedRetroPatch",
    "check_law3_limits",
    "compute_patch_sha256",
    "compute_policy_sha256",
    "is_protected_relative_path",
    "is_safe_instruction_target",
    "load_operator_policy",
    "normalize_instruction_text",
    "path_is_protected_under",
    "prepare_retro_patch",
    "read_system_appendix",
    "render_diff_preview",
    "render_operations",
    "validate_out_evidence_path",
    "validate_retro_patch",
    "validate_retro_patch_tool",
    "validate_target_file",
    "write_out_evidence",
]
