"""Passive OTel/Messages ingestion and task-normalization helpers for `agenteval ingest`."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_eval_workbench.cli.common import CLIConfigError, parse_json_document
from agent_eval_workbench.otel.importer import otel_jsonl_to_trajectory
from agent_eval_workbench.otel.messages import messages_to_trajectory
from agent_eval_workbench.schemas.trajectory import TokenBreakdown, TrajectoryIR

_BENCHMARK_MAP = {
    "tau2": "tau2-bench",
    "tau2-bench": "tau2-bench",
    "who_and_when": "who-and-when",
    "who-and-when": "who-and-when",
    "custom": "custom",
}
_ADAPTER_META_MAP = {
    "stdio": "subprocess_stdio",
    "http": "subprocess_http",
    "harness": "harness",
    "reference": "reference",
    "callable": "callable",
    "langgraph": "langgraph",
    "openai_agents": "openai_agents",
    "passive_otel": "passive_otel",
    "passive_messages": "passive_messages",
}
_PASSIVE_ADAPTERS = frozenset({"passive_otel", "passive_messages"})


def benchmark_value(value: str) -> str:
    if value not in _BENCHMARK_MAP:
        raise CLIConfigError(f"unsupported --benchmark: {value}")
    return _BENCHMARK_MAP[value]


def parse_domains(value: str | None) -> list[str]:
    if not value:
        return []
    return [token.strip() for token in value.split(",") if token.strip()]


def file_sha256(path: str | Path) -> str:
    from agent_eval_workbench.utils.hashing import sha256_file

    return sha256_file(path)


def _span_trace_id(span: Any) -> str | None:
    if not isinstance(span, Mapping):
        return None
    for key in ("trace_id", "traceId"):
        value = span.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    attrs = span.get("attributes")
    if isinstance(attrs, Mapping):
        for key in ("trace.id", "agenteval.trace.json"):
            value = attrs.get(key)
            if isinstance(value, str) and value.strip():
                if key == "agenteval.trace.json":
                    try:
                        parsed = json.loads(value)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, Mapping) and isinstance(parsed.get("trace_id"), str):
                        return parsed["trace_id"]
                else:
                    return value.strip()
    elif isinstance(attrs, list):
        paired = {}
        for item in attrs:
            if isinstance(item, Mapping) and "key" in item:
                raw = item.get("value")
                if isinstance(raw, Mapping) and "stringValue" in raw:
                    paired[item["key"]] = raw["stringValue"]
                else:
                    paired[item["key"]] = raw
        for key in ("trace.id", "agenteval.trace.json"):
            value = paired.get(key)
            if isinstance(value, str) and value.strip():
                if key == "agenteval.trace.json":
                    try:
                        parsed = json.loads(value)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, Mapping) and isinstance(parsed.get("trace_id"), str):
                        return parsed["trace_id"]
                else:
                    return value.strip()
    return None


def _ingest_passive_otel(
    input_path: str | Path,
    *,
    benchmark: str,
    domain: str | None,
    model: str | None,
    seed: int,
) -> list[TrajectoryIR]:
    document = parse_json_document(input_path)
    kwargs: dict[str, Any] = {
        "benchmark": benchmark,
        "adapter_type": "passive_otel",
        "seed": seed,
    }
    if domain:
        kwargs["domain"] = domain
    if model:
        kwargs["model_name"] = model
    try:
        return [otel_jsonl_to_trajectory(document, **kwargs)]
    except ValueError as exc:
        if "multiple trace IDs" not in str(exc) or not isinstance(document, list):
            raise CLIConfigError(f"failed to ingest OTel JSONL: {exc}") from exc
    groups: dict[str, list[Any]] = {}
    for span in document:
        trace_id = _span_trace_id(span)
        groups.setdefault(trace_id or "unknown", []).append(span)
    if len(groups) <= 1 and "unknown" in groups:
        raise CLIConfigError("OTel JSONL contains multiple trace IDs without trace metadata")
    trajectories: list[TrajectoryIR] = []
    for trace_id, spans in sorted(groups.items()):
        try:
            trajectories.append(otel_jsonl_to_trajectory(spans, trace_id=trace_id, **kwargs))
        except (ValidationError, ValueError, TypeError) as exc:
            raise CLIConfigError(f"failed to ingest OTel trace {trace_id}: {exc}") from exc
    if not trajectories:
        raise CLIConfigError("OTel JSONL payload contains no trajectories")
    return trajectories


def _ingest_passive_messages(
    input_path: str | Path,
    *,
    benchmark: str,
    domain: str | None,
    model: str | None,
    seed: int,
) -> list[TrajectoryIR]:
    document = parse_json_document(input_path)
    candidates: list[Any]
    if isinstance(document, Mapping):
        candidates = []
        for key in ("conversations", "traces", "runs", "message_threads"):
            if isinstance(document.get(key), list):
                candidates = list(document[key])
                break
        if not candidates:
            candidates = [document]
    elif isinstance(document, list):
        if document and all(
            isinstance(item, Mapping) and ("messages" in item or "events" in item)
            for item in document
        ):
            candidates = list(document)
        else:
            candidates = [document]
    else:
        candidates = [document]
    kwargs: dict[str, Any] = {
        "benchmark": benchmark,
        "adapter_type": "passive_messages",
        "seed": seed,
    }
    if domain:
        kwargs["domain"] = domain
    if model:
        kwargs["model_name"] = model
    trajectories: list[TrajectoryIR] = []
    for idx, item in enumerate(candidates):
        try:
            trajectories.append(messages_to_trajectory(item, **kwargs))
        except (ValidationError, ValueError, TypeError) as exc:
            raise CLIConfigError(f"failed to ingest messages trajectory #{idx + 1}: {exc}") from exc
    if not trajectories:
        raise CLIConfigError("messages input contains no trajectories")
    return trajectories


def ingest_passive_trajectories(
    input_path: str | Path,
    *,
    adapter: str,
    benchmark: str = "custom",
    domain: str | None = None,
    model: str | None = None,
    seed: int = 42,
) -> list[TrajectoryIR]:
    """Dispatch passive trajectory ingestion for the supported passive adapters."""

    if adapter not in _PASSIVE_ADAPTERS:
        raise CLIConfigError(f"unsupported --adapter for ingest: {adapter}")
    benchmark_id = benchmark_value(benchmark)
    ingestor = _ingest_passive_otel if adapter == "passive_otel" else _ingest_passive_messages
    return ingestor(
        input_path,
        benchmark=benchmark_id,
        domain=domain,
        model=model,
        seed=seed,
    )


def _load_tasks(
    dataset_path: str | Path, *, benchmark: str, domains: list[str], input_path: str | Path | None
) -> list[dict[str, Any]]:
    if dataset_path is None:
        prompt = f"Complete the {benchmark} evaluation task."
        if input_path is not None and Path(input_path).is_file():
            try:
                document = parse_json_document(input_path)
                prompt = _prompt_from_document(document) or prompt
            except CLIConfigError:
                pass
        domain_choices = domains or [None]
        return [
            {
                "task_id": f"task-{idx + 1:03d}",
                "domain": domain_choice or "default",
                "suite_type": "base",
                "user_instructions": prompt,
                "initial_state": {},
            }
            for idx, domain_choice in enumerate(domain_choices)
        ]
    path = Path(dataset_path)
    document = parse_json_document(path)
    raw_tasks: list[Mapping[str, Any]] = []
    if isinstance(document, Mapping):
        tasks_value = document.get("tasks")
        if isinstance(tasks_value, list):
            raw_tasks = [item for item in tasks_value if isinstance(item, Mapping)]
    elif isinstance(document, list):
        raw_tasks = [item for item in document if isinstance(item, Mapping)]
    tasks: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_tasks):
        task_id = str(item.get("task_id") or item.get("id") or f"task-{idx + 1:03d}")
        domain = str(item.get("domain") or (domains[0] if domains else "default"))
        instructions = (
            item.get("user_instructions")
            or item.get("instruction")
            or item.get("prompt")
            or f"Complete task {task_id}."
        )
        initial_state = item.get("initial_state")
        task: dict[str, Any] = {str(key): value for key, value in item.items()}
        task.update(
            {
                "task_id": task_id,
                "domain": domain,
                "suite_type": str(item.get("suite_type") or "base"),
                "user_instructions": str(instructions),
                "initial_state": (
                    dict(initial_state) if isinstance(initial_state, Mapping) else {}
                ),
            }
        )
        tasks.append(task)
    if domains:
        allowed = set(domains)
        tasks = [task for task in tasks if task["domain"] in allowed]
    if not tasks:
        raise CLIConfigError(f"dataset contains no usable tasks: {path}")
    return tasks


def _prompt_from_document(document: Any) -> str | None:
    if isinstance(document, Mapping):
        if isinstance(document.get("user_instructions"), str):
            return document["user_instructions"]
        if document.get("messages") is None and document.get("prompt"):
            return str(document["prompt"])
        messages = document.get("messages")
        if isinstance(messages, list):
            return _prompt_from_document(messages)
    if isinstance(document, list):
        for item in document:
            if isinstance(item, Mapping) and item.get("role") == "user":
                content = item.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, Mapping) and part.get("type") in {"text", "input_text"}
                    ]
                    if parts:
                        return "".join(parts)
    return None


def _usage_tokens(usage: Mapping[str, Any] | None) -> TokenBreakdown | None:
    if not isinstance(usage, Mapping):
        return None
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
    cached = usage.get("cached_input_tokens", usage.get("cache_read_input_tokens"))
    reasoning = usage.get("reasoning_tokens", usage.get("reasoning_output_tokens"))
    if input_tokens is None and output_tokens is None:
        return None
    return TokenBreakdown(
        input_tokens=int(input_tokens) if isinstance(input_tokens, int) else None,
        output_tokens=int(output_tokens) if isinstance(output_tokens, int) else None,
        cached_input_tokens=int(cached) if isinstance(cached, int) else None,
        reasoning_tokens=int(reasoning) if isinstance(reasoning, int) else None,
        cached_included_in_input=True,
        reasoning_included_in_output=True,
    )


# Backward-compatible private aliases.
_benchmark_value = benchmark_value
_parse_domains = parse_domains
_file_sha256 = file_sha256

__all__ = [
    "_ADAPTER_META_MAP",
    "_BENCHMARK_MAP",
    "_ingest_passive_messages",
    "_ingest_passive_otel",
    "_load_tasks",
    "_parse_domains",
    "_prompt_from_document",
    "_usage_tokens",
    "benchmark_value",
    "file_sha256",
    "ingest_passive_trajectories",
    "parse_domains",
]
