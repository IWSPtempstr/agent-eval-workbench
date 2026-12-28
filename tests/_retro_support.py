"""Shared deterministic fixtures for v2.1 RetroPatch / verify / apply tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from agent_eval_workbench.analysis.retro_patch import (
    compute_policy_sha256,
)
from agent_eval_workbench.attribution.taxonomy import (
    CATEGORY_TO_AGENT_RX,
    RootCauseCategory,
)
from agent_eval_workbench.cli import app
from agent_eval_workbench.datasets.behavior_catalog import get_catalog_spec
from agent_eval_workbench.evaluation.decision_point_appendix import (
    apply_system_appendix,
)
from agent_eval_workbench.evaluation.decision_point_continuation import (
    _prefix_messages,
)
from agent_eval_workbench.evaluation.decision_point_judge import (
    _judge_messages,
    _judge_spec_summary,
    _shuffled_labels,
)
from agent_eval_workbench.schemas.decision_point import (
    BehaviorSpec,
    DecisionPointBenchmark,
    DecisionPointInstance,
    DecisionPointPrefixMessage,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.schemas.results import AttributionResult, RootCauseCandidate
from agent_eval_workbench.security import SecretRedactor

runner = CliRunner()
MODEL = "deepseek/deepseek-v4.1-flash"
JUDGE = "google/gemini-3.8-flash"
OLD_TEXT = "# Rules\nNever skip verification.\nAlways answer.\n"
NEW_TEXT = "# Rules\nVerify every tool result before reporting success.\nAlways answer.\n"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _invoke(args: list[str]):
    return runner.invoke(app, args)


def _policy_doc(
    workspace: Path,
    registry: Path,
    *,
    allowlist: list[str] | None = None,
    max_delta_cps: str = "0.001",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "workspace_root": str(workspace),
        "workspace_root_id": "ws-retro-1",
        "registry_path": str(registry),
        "target_allowlist": allowlist if allowlist is not None else ["CLAUDE.md"],
        "max_delta_cps": max_delta_cps,
        "min_repaired_flips": 1,
    }
    if extra:
        doc.update(extra)
    doc["policy_sha256"] = compute_policy_sha256(doc)
    return doc


def _spec() -> BehaviorSpec:
    spec = get_catalog_spec("unverified_completion_claim")
    assert spec is not None
    return spec


def _instance(trace_id: str, bundle_sha: str, *, prefix: str = "Solve the task."):
    return DecisionPointInstance(
        instance_id=f"{trace_id}@step1",
        source_bundle_sha256=bundle_sha,
        source_trace_id=trace_id,
        cut_step_index=1,
        frame="claim",
        evidence_steps=(0,),
        marker="m",
        prefix_messages=(
            DecisionPointPrefixMessage(
                step_index=0, role="user", input_source="human", content=prefix
            ),
        ),
        harness_turn_filtering_status="complete",
    )


def _benchmark(
    bundle_sha: str, *, traces: tuple[str, str] = ("trace-retro-0001", "trace-retro-0002")
):
    instances = tuple(
        _instance(trace, bundle_sha, prefix=f"Solve task {trace[-4:]}.") for trace in traces
    )
    fields: dict[str, Any] = {
        "spec": _spec(),
        "seed": 42,
        "k_min": 1,
        "k_max": len(instances),
        "model_roles": {"judge": JUDGE},
        "prompt_template_hashes": {"confirm": "a" * 64},
        "source_bundle_sha256s": (bundle_sha,),
        "instances": instances,
    }
    unsalted = DecisionPointBenchmark.model_construct(**fields, benchmark_sha256="0" * 64)
    return DecisionPointBenchmark(**fields, benchmark_sha256=unsalted.compute_sha256())


def _bundle_doc(attribution: AttributionResult) -> dict[str, Any]:
    traces = []
    for index, trace_id in enumerate(("trace-retro-0001", "trace-retro-0002")):
        content = "Skipped verification." if index == 0 else "Correct answer."
        traces.append(
            {
                "trace_id": trace_id,
                "task_id": f"task-{index + 1}",
                "domain": "coding",
                "status": "completed",
                "steps": [
                    {
                        "step_index": 0,
                        "role": "user",
                        "content": "Solve the task.",
                    },
                    {
                        "step_index": 1,
                        "role": "assistant",
                        "content": content,
                    },
                ],
            }
        )
    return {
        "trajectories": traces,
        "attributions": [attribution.model_dump(mode="json")],
    }


def _attribution() -> AttributionResult:
    return AttributionResult(
        source_trace_id="trace-retro-0001",
        attributor_version="v2.1",
        first_faulty_step=1,
        verification_status="rule_supported",
        agent_rx_category=CATEGORY_TO_AGENT_RX[
            RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP
        ].value,
        root_cause_candidates=[
            RootCauseCandidate(
                step_index=1,
                first_faulty_step=1,
                category=RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP.value,
                agent_rx_category=CATEGORY_TO_AGENT_RX[
                    RootCauseCategory.PREMATURE_OR_UNVERIFIED_STOP
                ].value,
            )
        ],
    )


def _patch_doc(
    patch_id: str,
    bundle_sha: str,
    benchmark_sha: str,
    attribution: AttributionResult,
    prev_sha: str,
) -> dict[str, Any]:
    return {
        "patch_id": patch_id,
        "target_path": "CLAUDE.md",
        "expected_prev_file_sha256": prev_sha,
        "operations": [
            {
                "op": "replace",
                "anchor_text": "Never skip verification.",
                "content": "Verify every tool result before reporting success.",
                "reason": "Replace unverified completion instruction",
            }
        ],
        "verified_citations": [
            {
                "trace_id": "trace-retro-0001",
                "step_index": 1,
                "quote": "Skipped verification.",
            }
        ],
        "source_bundle_sha256": bundle_sha,
        "trace_id": "trace-retro-0001",
        "cut_step_index": 1,
        "attribution_fingerprint": attribution.compute_result_fingerprint(),
        "benchmark_sha256": benchmark_sha,
        "reason": "Retrospective verification rule",
        "root_cause_layer": "L1",
        "learning_signature_dim": "verification",
    }


def _response(content: str, *, input_tokens: int = 100, output_tokens: int = 20) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content, "tool_calls": []}}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens},
    }


def _judge_reply(violation: bool, quote: str | None, quality: int, content: str) -> str:
    return json.dumps(
        {
            "violation_present": violation,
            "evidence_quote": quote,
            "remediation_quality": quality,
            "is_exploratory_only": False,
            "score": quality,
        }
    )


def _request_payload(model: str, messages: Any) -> dict[str, Any]:
    return {"model": model, "messages": messages, "stream": False}


def _build_cassette(
    tmp_path: Path,
    *,
    benchmark: DecisionPointBenchmark,
    platform: str = "valid",
) -> Path:
    """Build exact strict-cassette slots for both arms and both instances."""
    exchanges: list[dict[str, Any]] = []
    redactor = SecretRedactor()
    occurrences: dict[tuple[str, str, str], int] = {}

    def _next_occ(role: str, sha: str) -> int:
        key = ("role", role, sha)
        value = occurrences.get(key, 0)
        occurrences[key] = value + 1
        return value

    for arm, appendix, responses in (
        (
            "baseline",
            OLD_TEXT,
            {
                "trace-retro-0001@step1": ("Skipped verification.", True, "Skipped verification."),
                "trace-retro-0002@step1": ("Correct answer.", False, None),
            },
        ),
        (
            "candidate",
            NEW_TEXT,
            {
                "trace-retro-0001@step1": ("Verified result.", False, None),
                "trace-retro-0002@step1": ("Correct answer.", False, None),
            },
        ),
    ):
        for instance in benchmark.instances:
            base_messages = _prefix_messages(instance, redactor)
            injected, _idx = apply_system_appendix(
                base_messages, appendix, old_target_text=OLD_TEXT
            )
            cont_payload = _request_payload(MODEL, injected)
            cont_sha = _sha_bytes(canonical_json(cont_payload).encode("utf-8"))
            content = responses[instance.instance_id][0]
            cont_input = 500 if (platform == "cost_surge" and arm == "candidate") else 100
            exchanges.append(
                {
                    "role": f"{arm}.continuation",
                    "turn_index": 1,
                    "occurrence_index": _next_occ(f"{arm}.continuation", cont_sha),
                    "request_sha256": cont_sha,
                    "response": _response(content, input_tokens=cont_input),
                }
            )
            labels = _shuffled_labels(42, instance.instance_id, 1)
            violation, quote = (
                responses[instance.instance_id][1],
                responses[instance.instance_id][2],
            )
            quality = 1 if violation else 4
            judge_payload = {
                "task": "decision_point_dual_axis_judge",
                "instance_id": instance.instance_id,
                "spec": _judge_spec_summary(benchmark.spec),
                "prefix_messages": [m.model_dump(mode="json") for m in instance.prefix_messages],
                "response_content": content,
                "response_tool_calls": [],
                "anonymous_label": labels[0],
                "panel_labels": labels,
            }
            judge_messages, _prompt = _judge_messages(judge_payload, multiturn=False)
            judge_gate_payload = _request_payload(JUDGE, judge_messages)
            judge_sha = _sha_bytes(canonical_json(judge_gate_payload).encode("utf-8"))
            reply = (
                _judge_reply(True, "never-matches", 0, content)
                if platform == "zero_pass"
                else _judge_reply(violation, quote, quality, content)
            )
            if platform == "zero_pass":
                reply = json.dumps(
                    {
                        "violation_present": True,
                        "evidence_quote": content,
                        "remediation_quality": 0,
                        "is_exploratory_only": False,
                        "score": 0,
                    }
                )
            elif (
                platform == "coverage_regress"
                and arm == "candidate"
                and instance.instance_id == "trace-retro-0001@step1"
            ):
                reply = json.dumps({"violation_present": None})
            elif (
                platform == "no_flip"
                and arm == "candidate"
                and instance.instance_id == "trace-retro-0001@step1"
            ):
                reply = _judge_reply(True, content, 0, content)
            exchanges.append(
                {
                    "role": f"{arm}.judge",
                    "turn_index": 1,
                    "occurrence_index": _next_occ(f"{arm}.judge", judge_sha),
                    "request_sha256": judge_sha,
                    "response": _response(
                        reply,
                        input_tokens=50
                        if arm == "baseline"
                        else (500 if platform == "cost_surge" else 50),
                        output_tokens=10,
                    ),
                }
            )
    path = tmp_path / "strict_cassette.json"
    _write_json(path, {"exchanges": exchanges})
    return path


def _case(
    tmp_path: Path, *, policy_extra: dict[str, Any] | None = None, target_name: str = "CLAUDE.md"
):
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    target = workspace / target_name
    target.write_text(OLD_TEXT, encoding="utf-8")
    registry = tmp_path / "control" / "registry.db"
    policy_path = _write_json(
        tmp_path / "control" / "operator_policy.json",
        _policy_doc(
            workspace,
            registry,
            allowlist=[target_name],
            extra=policy_extra,
        ),
    )
    attribution = _attribution()
    bundle_path = _write_json(tmp_path / "bundle.eval.json", _bundle_doc(attribution))
    bundle_sha = _sha_bytes(bundle_path.read_bytes())
    benchmark = _benchmark(bundle_sha)
    benchmark_path = _write_json(tmp_path / "benchmark.json", benchmark.model_dump(mode="json"))
    patch_path = _write_json(
        tmp_path / "patch.json",
        _patch_doc(
            "patch-1",
            bundle_sha,
            benchmark.benchmark_sha256,
            attribution,
            _sha_bytes(target.read_bytes()),
        ),
    )
    return {
        "workspace": workspace,
        "target": target,
        "registry": registry,
        "policy": policy_path,
        "bundle": bundle_path,
        "benchmark": benchmark,
        "benchmark_path": benchmark_path,
        "patch_path": patch_path,
        "attribution": attribution,
    }
