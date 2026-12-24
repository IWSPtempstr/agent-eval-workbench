#!/usr/bin/env python3
"""Anti-forgery verifier for the T-030 public v1.2 evaluation artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.schemas import EvalBundle

EXPECTED_MODELS = frozenset({"deepseek/deepseek-v4.1-flash", "gpt-6-luna"})
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_SHA = "examples/benchmarks/v12_public_corpus_manifest.sha256"


class InputError(Exception): ...


class VerificationError(Exception): ...


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_text(path: Path, label: str) -> str:
    if not path.is_file():
        raise InputError(f"{label} file not found: {path}")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"unable to read {label} {path}: {exc}") from exc


def _load_json(path: Path, label: str, *, malformed_error: type[Exception]) -> Any:
    try:
        return json.loads(_read_text(path, label))
    except json.JSONDecodeError as exc:
        raise malformed_error(f"invalid JSON in {label} {path}: {exc.msg}") from exc


def read_expected_manifest_sha256(path: Path) -> str:
    tokens = _read_text(path, "expected manifest sha256").split()
    if not tokens:
        raise InputError(f"empty expected manifest sha256 file: {path}")
    expected = tokens[0]
    if not _HEX64.fullmatch(expected):
        raise InputError(f"malformed expected manifest sha256 value: {expected!r}")
    return expected


def _resolve_source_path(raw: str, manifest_path: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    for base in (Path.cwd(), manifest_path.parent):
        if (base / candidate).exists():
            return base / candidate
    return manifest_path.parent / candidate


def _recompute_corpus(manifest: Mapping[str, Any], manifest_path: Path) -> dict[str, Any]:
    files = manifest.get("files")
    _require(
        isinstance(files, list) and bool(files), "manifest must contain a non-empty files list"
    )
    eligible_ids: set[str] = set()
    eligible_count = total_count = 0
    for item in files:
        _require(isinstance(item, Mapping), "manifest file entry must be an object")
        raw_path, expected_sha = item.get("path"), item.get("sha256")
        _require(
            isinstance(raw_path, str) and bool(raw_path.strip()),
            "manifest file entry missing path",
        )
        _require(
            isinstance(expected_sha, str) and bool(_HEX64.fullmatch(expected_sha)),
            f"manifest file entry has malformed sha256: {raw_path}",
        )
        source_path = _resolve_source_path(raw_path, manifest_path)
        _require(source_path.is_file(), f"manifest source file not found: {source_path}")
        actual_sha = _sha256(source_path)
        _require(
            actual_sha == expected_sha,
            f"source sha mismatch for {source_path}: manifest={expected_sha} actual={actual_sha}",
        )
        document = _load_json(source_path, "source EvalBundle", malformed_error=VerificationError)
        try:
            bundle = EvalBundle.model_validate(document)
        except (ValidationError, TypeError, ValueError) as exc:
            raise VerificationError(f"invalid source EvalBundle {source_path}: {exc}") from exc
        for trajectory in bundle.trajectories:
            total_count += 1
            trace_id = trajectory.trace_id
            valid_id = isinstance(trace_id, str) and bool(trace_id.strip()) and len(trace_id) >= 16
            if valid_id and len(trajectory.steps) >= 2:
                eligible_ids.add(trace_id)
                eligible_count += 1
    failed = total_count - eligible_count
    return {
        "eligible_trace_ids": sorted(eligible_ids),
        "eligible_count": eligible_count,
        "total_count": total_count,
        "excluded_trace_count": failed,
        "coverage_rate": (eligible_count / total_count) if total_count else 0.0,
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def verify_artifacts(
    *,
    manifest_path: Path,
    expected_manifest_sha256_file: Path,
    acceptance_doc: Path,
    benchmark_path: Path,
    summary_path: Path,
    report_doc: Path,
) -> dict[str, Any]:
    expected_hash = read_expected_manifest_sha256(expected_manifest_sha256_file)
    manifest_text = _read_text(manifest_path, "manifest")
    actual_hash = _sha256(manifest_path)
    _require(
        actual_hash == expected_hash,
        f"manifest sha256 mismatch: expected={expected_hash} actual={actual_hash}",
    )
    acceptance_text = _read_text(acceptance_doc, "acceptance doc")
    _require(
        expected_hash in acceptance_text,
        f"expected manifest sha256 {expected_hash} not recorded in acceptance doc {acceptance_doc}",
    )
    try:
        manifest = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise InputError(f"invalid JSON in manifest {manifest_path}: {exc.msg}") from exc
    _require(isinstance(manifest, Mapping), "manifest root must be a JSON object")

    recomputed = _recompute_corpus(manifest, manifest_path)
    eligible_ids = recomputed["eligible_trace_ids"]
    _require(
        recomputed["coverage_rate"] == 1.0,
        f"recomputed coverage_rate {recomputed['coverage_rate']} != 1.0 "
        f"(eligible={recomputed['eligible_count']}, total={recomputed['total_count']})",
    )
    summary = _load_json(summary_path, "summary", malformed_error=VerificationError)
    _require(isinstance(summary, Mapping), "summary root must be a JSON object")
    _require(
        isinstance(summary.get("scanned_trace_ids"), list)
        and summary["scanned_trace_ids"] == eligible_ids,
        "summary scanned_trace_ids does not match recomputed eligible_trace_ids",
    )
    excluded = summary.get("excluded_trace_count")
    _require(
        type(excluded) is int and excluded == recomputed["excluded_trace_count"],
        f"summary excluded_trace_count mismatch: summary={excluded!r} "
        f"recomputed={recomputed['excluded_trace_count']}",
    )
    coverage = summary.get("coverage_rate")
    _require(
        _is_number(coverage) and float(coverage) == 1.0,
        f"summary coverage_rate must be 1.0, got {coverage!r}",
    )
    models = summary.get("models")
    _require(
        isinstance(models, Mapping) and set(models) == EXPECTED_MODELS,
        f"summary models must be exactly {sorted(EXPECTED_MODELS)}, got {models!r}",
    )
    overshoot = summary.get("overshoot_usd")
    _require(
        _is_number(overshoot) and float(overshoot) == 0.0,
        f"summary overshoot_usd must be 0.0, got {overshoot!r}",
    )
    spend = summary.get("total_spend_usd")
    _require(
        _is_number(spend) and 0.0 <= float(spend) <= 1.0,
        f"summary total_spend_usd must be in [0.0, 1.00], got {spend!r}",
    )

    benchmark = _load_json(benchmark_path, "benchmark", malformed_error=VerificationError)
    instances = benchmark.get("instances") if isinstance(benchmark, Mapping) else None
    _require(isinstance(instances, list), "benchmark missing instances list")
    _require(len(instances) >= 5, f"benchmark requires >= 5 instances, got {len(instances)}")
    for index, instance in enumerate(instances):
        _require(isinstance(instance, Mapping), f"benchmark instance #{index} must be an object")
        trace_id = instance.get("source_trace_id")
        _require(
            isinstance(trace_id, str) and trace_id in set(eligible_ids),
            f"benchmark instance #{index} source_trace_id not eligible: {trace_id!r}",
        )
    report_text = _read_text(report_doc, "evaluation report")
    _require(
        "v12_dp_benchmark.json" in report_text,
        f"v12_dp_benchmark.json reference missing from report doc {report_doc}",
    )
    return recomputed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="examples/benchmarks/v12_public_corpus_manifest.json")
    parser.add_argument("--benchmark", default="examples/benchmarks/v12_dp_benchmark.json")
    parser.add_argument("--summary", default="examples/benchmarks/v12_dp_eval_summary.json")
    parser.add_argument("--acceptance-doc", default="docs/specs/agent-eval-workbench/acceptance.md")
    parser.add_argument("--report-doc", default="docs/EVALUATION_REPORT.md")
    parser.add_argument("--expected-manifest-sha256-file", default=_DEFAULT_SHA)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = verify_artifacts(
            manifest_path=Path(args.manifest),
            expected_manifest_sha256_file=Path(args.expected_manifest_sha256_file),
            acceptance_doc=Path(args.acceptance_doc),
            benchmark_path=Path(args.benchmark),
            summary_path=Path(args.summary),
            report_doc=Path(args.report_doc),
        )
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except VerificationError as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1
    print(
        "v12 public eval verification passed: "
        f"eligible={len(result['eligible_trace_ids'])} excluded={result['excluded_trace_count']} "
        f"coverage_rate={result['coverage_rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
