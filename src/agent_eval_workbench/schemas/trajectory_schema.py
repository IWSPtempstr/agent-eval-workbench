"""Frozen TrajectoryIR v1.2.0 Draft 2020-12 JSON Schema."""

from __future__ import annotations

import copy
import json
from typing import Any

_RAW_TRAJECTORY_IR_SCHEMA = r"""{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://agenteval.dev/schemas/trajectory-ir.v1_2.json",
  "title": "TrajectoryIR",
  "type": "object",
  "required": [
    "schema_version",
    "trace_id",
    "task_id",
    "benchmark",
    "domain",
    "trial_index",
    "seed",
    "capabilities",
    "agent_meta",
    "steps",
    "status"
  ],
  "properties": {
    "schema_version": { "const": "1.2.0" },
    "trace_id": { "type": "string", "minLength": 16 },
    "execution_fingerprint": {
      "type": ["string", "null"],
      "minLength": 8,
      "description": "SHA-256 of canonical ExecutionSpec"
    },
    "parent_trace_id": { "type": ["string", "null"] },
    "replay_mode": { "enum": [null, "exact_replay", "stateful_resume", "counterfactual_replay"] },
    "replay_from_step": { "type": ["integer", "null"], "minimum": 0 },
    "task_id": { "type": "string", "minLength": 1 },
    "benchmark": { "enum": ["tau2-bench", "who-and-when", "custom"] },
    "domain": { "type": "string", "minLength": 1 },
    "trial_index": { "type": "integer", "minimum": 0 },
    "seed": { "type": "integer" },
    "cache_bypassed": { "type": ["boolean", "null"] },
    "capabilities": { "$ref": "#/$defs/TraceCapabilities" },
    "agent_meta": {
      "type": "object",
      "required": ["adapter_type", "agent_id", "model_name"],
      "properties": {
        "adapter_type": {
          "enum": [
            "harness", "reference", "callable", "langgraph", "openai_agents",
            "subprocess_stdio", "subprocess_http", "passive_otel", "passive_messages"
          ]
        },
        "adapter_version": { "type": ["string", "null"] },
        "agent_id": { "type": "string", "minLength": 1 },
        "model_name": { "type": "string", "minLength": 1 },
        "temperature": { "type": ["number", "null"] },
        "system_prompt_sha256": { "type": ["string", "null"] },
        "harness_name": { "type": ["string", "null"] },
        "harness_spec_sha256": { "type": ["string", "null"] }
      }
    },
    "harness_telemetry": {
      "type": ["object", "null"],
      "properties": {
        "prefix_cache_hit_rate": { "type": ["number", "null"], "minimum": 0, "maximum": 1 },
        "static_prefix_hash_stable": { "type": ["boolean", "null"] },
        "compaction_events": { "type": ["integer", "null"], "minimum": 0 },
        "offloaded_artifacts": { "type": ["integer", "null"], "minimum": 0 },
        "memory_isolation_mode": { "enum": ["clean_room", "continual_ablation"] },
        "circuit_breaker_triggered": { "type": ["string", "null"] }
      }
    },
    "simulator_meta": {
      "type": ["object", "null"],
      "properties": {
        "model_name": { "type": "string", "minLength": 1 },
        "temperature": { "type": "number" },
        "prompt_version": { "type": "string", "minLength": 1 }
      }
    },
    "steps": {
      "type": "array",
      "items": { "$ref": "#/$defs/StepRecord" }
    },
    "initial_state_hash": { "type": ["string", "null"], "minLength": 1 },
    "terminal_state_hash": { "type": ["string", "null"], "minLength": 1 },
    "usage_ledgers": {
      "type": ["object", "null"],
      "required": ["agent", "simulator"],
      "properties": {
        "agent": { "$ref": "#/$defs/TokenBreakdown" },
        "simulator": { "$ref": "#/$defs/TokenBreakdown" },
        "infra_retries": { "anyOf": [{ "$ref": "#/$defs/TokenBreakdown" }, { "type": "null" }] }
      }
    },
    "runtime_cost_snapshot": {
      "type": ["object", "null"],
      "required": ["pricing_version", "currency", "agent_cost_usd"],
      "properties": {
        "pricing_version": { "type": "string", "minLength": 1 },
        "currency": { "const": "USD" },
        "agent_cost_usd": { "type": "number", "minimum": 0 },
        "simulator_cost_usd": { "type": ["number", "null"], "minimum": 0 },
        "infra_retry_cost_usd": { "type": ["number", "null"], "minimum": 0 }
      }
    },
    "status": {
      "enum": [
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault"
      ]
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_environment_state": { "const": true } },
            "required": ["has_environment_state"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["initial_state_hash", "terminal_state_hash"],
        "properties": {
          "initial_state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" },
          "terminal_state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_token_usage": { "const": true } },
            "required": ["has_token_usage"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["usage_ledgers"],
        "properties": {
          "usage_ledgers": {
            "type": "object",
            "required": ["agent"],
            "properties": {
              "agent": {
                "type": "object",
                "required": ["input_tokens", "output_tokens"],
                "properties": {
                  "input_tokens": { "type": "integer", "minimum": 0 },
                  "output_tokens": { "type": "integer", "minimum": 0 }
                }
              }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_cost_ledger": { "const": true } },
            "required": ["has_cost_ledger"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["runtime_cost_snapshot"],
        "properties": {
          "runtime_cost_snapshot": {
            "type": "object",
            "required": ["pricing_version", "currency", "agent_cost_usd"],
            "properties": {
              "agent_cost_usd": { "type": "number", "minimum": 0 }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "supports_replay": { "const": true } },
            "required": ["supports_replay"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "properties": {
          "capabilities": {
            "properties": { "has_step_checkpoints": { "const": true } },
            "required": ["has_step_checkpoints"]
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_step_checkpoints": { "const": true } },
            "required": ["has_step_checkpoints"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "properties": {
          "steps": {
            "type": "array",
            "minItems": 1,
            "items": {
              "required": ["checkpoint_ref"],
              "properties": {
                "checkpoint_ref": { "type": "string", "minLength": 1 }
              }
            }
          }
        }
      }
    }
  ],
  "$defs": {
    "TraceCapabilities": {
      "type": "object",
      "required": [
        "has_environment_state",
        "has_step_checkpoints",
        "has_token_usage",
        "has_cost_ledger",
        "supports_replay",
        "supports_actor_attribution"
      ],
      "properties": {
        "has_environment_state": { "type": "boolean" },
        "has_step_checkpoints": { "type": "boolean" },
        "has_token_usage": { "type": "boolean" },
        "has_cost_ledger": { "type": "boolean" },
        "supports_replay": { "type": "boolean" },
        "supports_actor_attribution": { "type": "boolean" }
      }
    },
    "TokenBreakdown": {
      "type": "object",
      "required": [
        "input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens",
        "cached_included_in_input", "reasoning_included_in_output"
      ],
      "properties": {
        "input_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "output_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "cached_input_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "reasoning_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "cached_included_in_input": { "type": "boolean", "default": true },
        "reasoning_included_in_output": { "type": "boolean", "default": true }
      }
    },
    "StepRecord": {
      "type": "object",
      "required": ["step_index", "span_id", "actor_type", "actor_id", "role"],
      "properties": {
        "step_index": { "type": "integer", "minimum": 0 },
        "source_step_index": { "type": ["integer", "string", "null"] },
        "span_id": { "type": "string", "minLength": 8 },
        "actor_type": { "enum": ["system", "user_simulator", "human_user", "agent", "tool_env"] },
        "actor_id": { "type": "string", "minLength": 1 },
        "role": { "enum": ["system", "user", "assistant", "tool"] },
        "content": { "type": ["string", "null"] },
        "reasoning_summary": { "type": ["string", "null"] },
        "tool_calls": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "arguments"],
            "properties": {
              "call_id": { "type": "string", "minLength": 1 },
              "event_order": { "type": ["integer", "null"], "minimum": 0 },
              "tool_name": { "type": "string", "minLength": 1 },
              "arguments": { "type": "object" },
              "is_mutating": { "type": ["boolean", "null"] },
              "idempotency_key": { "type": ["string", "null"] }
            }
          }
        },
        "tool_outputs": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "status", "output"],
            "properties": {
              "call_id": { "type": "string", "minLength": 1 },
              "event_order": { "type": ["integer", "null"], "minimum": 0 },
              "tool_name": { "type": "string", "minLength": 1 },
              "status": { "enum": ["ok", "tool_error", "injected_fault"] },
              "commit_status": {
                "enum": [null, "not_mutating", "committed", "commit_unknown", "not_committed"]
              },
              "output": {},
              "injected_fault_type": {
                "enum": [null, "timeout", "http_503", "corrupted_payload", "rate_limit_429"]
              }
            }
          }
        },
        "pre_state_snapshot": {
          "anyOf": [{ "$ref": "#/$defs/EnvStateSnapshotRef" }, { "type": "null" }]
        },
        "post_state_snapshot": {
          "anyOf": [{ "$ref": "#/$defs/EnvStateSnapshotRef" }, { "type": "null" }]
        },
        "checkpoint_ref": { "type": ["string", "null"] },
        "started_at_ms": { "type": ["number", "null"] },
        "duration_ms": { "type": ["number", "null"], "minimum": 0 },
        "tokens": { "anyOf": [{ "$ref": "#/$defs/TokenBreakdown" }, { "type": "null" }] },
        "error": {
          "type": ["object", "null"],
          "properties": {
            "category": {
              "enum": [
                "infra_error",
                "tool_schema_error",
                "tool_execution_error",
                "injected_env_fault",
                "guardrail_violation",
                "simulator_or_env_fault"
              ]
            },
            "code": { "type": "string" },
            "message": { "type": "string" },
            "retryable": { "type": "boolean" }
          }
        }
      }
    },
    "EnvStateSnapshotRef": {
      "type": "object",
      "required": ["snapshot_id", "state_hash", "summary"],
      "properties": {
        "snapshot_id": { "type": "string", "minLength": 1 },
        "state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" },
        "summary": { "type": "object" }
      }
    }
  }
}"""
TRAJECTORY_IR_SCHEMA: dict[str, Any] = json.loads(_RAW_TRAJECTORY_IR_SCHEMA)
TRAJECTORY_IR_JSON_SCHEMA = TRAJECTORY_IR_SCHEMA


def export_trajectory_ir_json_schema() -> dict[str, Any]:
    """Return a defensive copy of the frozen Draft 2020-12 TrajectoryIR schema."""

    return copy.deepcopy(TRAJECTORY_IR_SCHEMA)
