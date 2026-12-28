"""OpenTelemetry GenAI JSONL bridge for TrajectoryIR."""

from agent_eval_workbench.otel.attributes import (
    ATTR_STEP_JSON,
    ATTR_TRACE_JSON,
    OTEL_CACHE_READ_INPUT_TOKENS,
    OTEL_CACHE_READ_INPUT_TOKENS_LEGACY,
    OTEL_CACHE_WRITE_INPUT_TOKENS,
    OTEL_CACHE_WRITE_INPUT_TOKENS_LEGACY,
    OTEL_INPUT_TOKENS,
    OTEL_OUTPUT_TOKENS,
    OTEL_PROVIDER_NAME,
    OTEL_PROVIDER_NAME_LEGACY,
    OTEL_REASONING_OUTPUT_TOKENS,
    OTEL_REASONING_OUTPUT_TOKENS_LEGACY,
)
from agent_eval_workbench.otel.exporter import trajectory_to_otel_jsonl
from agent_eval_workbench.otel.importer import (
    extract_otel_span_metadata,
    otel_jsonl_to_trajectory,
)
from agent_eval_workbench.otel.ingest import ingest_passive_trajectories
from agent_eval_workbench.otel.messages import messages_to_trajectory

__all__ = [
    "ATTR_STEP_JSON",
    "ATTR_TRACE_JSON",
    "OTEL_CACHE_READ_INPUT_TOKENS",
    "OTEL_CACHE_READ_INPUT_TOKENS_LEGACY",
    "OTEL_CACHE_WRITE_INPUT_TOKENS",
    "OTEL_CACHE_WRITE_INPUT_TOKENS_LEGACY",
    "OTEL_INPUT_TOKENS",
    "OTEL_OUTPUT_TOKENS",
    "OTEL_PROVIDER_NAME",
    "OTEL_PROVIDER_NAME_LEGACY",
    "OTEL_REASONING_OUTPUT_TOKENS",
    "OTEL_REASONING_OUTPUT_TOKENS_LEGACY",
    "extract_otel_span_metadata",
    "ingest_passive_trajectories",
    "messages_to_trajectory",
    "otel_jsonl_to_trajectory",
    "trajectory_to_otel_jsonl",
]
