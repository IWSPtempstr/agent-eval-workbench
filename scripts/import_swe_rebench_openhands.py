#!/usr/bin/env python3
"""Stratified sampler converting nebius/SWE-rebench-openhands-trajectories into Messages JSONL.

Reads the downloaded Parquet file row-group by row-group (low memory), samples failed
trajectories across diverse repositories and failure buckets, deserializes OpenHands
tool-call arguments, redacts secrets, and writes a passive_messages JSONL ready for
``agenteval ingest``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from agent_eval_workbench.security import SecretRedactor

DEFAULT_INPUT = Path("data/downloads/nebius_swe_rebench_openhands/trajectories.parquet")
DEFAULT_OUT = Path("data/exports/swe_rebench_50.jsonl")
DEFAULT_MODEL = "qwen3-coder-480b-a35b-instruct"


def _bucket(row: dict[str, Any]) -> str | None:
    if row.get("resolved") != 0:
        return None
    status = str(row.get("exit_status") or "")
    if status == "submit":
        pred = row.get("pred_passes_gen_tests")
        corr = row.get("gen_tests_correct")
        if pred is not None and pred > 0 and corr is not None and corr == 0:
            return "submit_bogus_tests"
        return "submit_other"
    if status.startswith("RuntimeError: Agent reached maximum iteration"):
        return "max_iter"
    if status.startswith("AgentStuckInLoopError"):
        return "stuck_loop"
    return "other_error"


def _normalize_message(raw: dict[str, Any]) -> dict[str, Any] | None:
    role = raw.get("role")
    if role not in {"system", "user", "assistant", "tool"}:
        return None
    msg: dict[str, Any] = {"role": role}
    content = raw.get("content")
    msg["content"] = "" if content is None else str(content)
    if role == "tool":
        if raw.get("name"):
            msg["name"] = str(raw["name"])
        if raw.get("tool_call_id"):
            msg["tool_call_id"] = str(raw["tool_call_id"])
    elif role == "assistant":
        raw_calls = raw.get("tool_calls")
        if raw_calls:
            normalized_calls: list[dict[str, Any]] = []
            for call in raw_calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed_args: Any = json.loads(args)
                    except json.JSONDecodeError:
                        parsed_args = {"_raw": args}
                else:
                    parsed_args = args
                normalized_calls.append(
                    {
                        "id": str(call.get("id") or ""),
                        "type": str(call.get("type") or "function"),
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": parsed_args,
                        },
                    }
                )
            if normalized_calls:
                msg["tool_calls"] = normalized_calls
    return msg


def _select_indices(
    pf: pq.ParquetFile,
    quotas: dict[str, int],
    seed: int,
) -> dict[int, str]:
    rng = random.Random(seed)
    meta = pf.read(
        columns=[
            "trajectory_id",
            "repo",
            "exit_status",
            "resolved",
            "gen_tests_correct",
            "pred_passes_gen_tests",
        ]
    ).to_pylist()
    by_bucket: dict[str, list[tuple[int, str]]] = {name: [] for name in quotas}
    for idx, row in enumerate(meta):
        b = _bucket(row)
        if b in by_bucket:
            by_bucket[b].append((idx, str(row.get("repo") or "unknown")))

    selected: dict[int, str] = {}
    used_repos: set[str] = set()
    for name, quota in quotas.items():
        pool = by_bucket[name]
        rng.shuffle(pool)
        picked = 0
        # Pass 1: maximize unique repositories across the entire sample.
        for idx, repo in pool:
            if picked >= quota:
                break
            if repo not in used_repos:
                selected[idx] = name
                used_repos.add(repo)
                picked += 1
        # Pass 2: fill remaining quota if fewer unique repos exist in this bucket.
        if picked < quota:
            for idx, _repo in pool:
                if picked >= quota:
                    break
                if idx not in selected:
                    selected[idx] = name
                    picked += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--submit-bogus-tests", type=int, default=25)
    parser.add_argument("--submit-other", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--stuck-loop", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=0, help="0 keeps full trajectory")
    args = parser.parse_args()

    quotas = {
        "submit_bogus_tests": args.submit_bogus_tests,
        "submit_other": args.submit_other,
        "max_iter": args.max_iter,
        "stuck_loop": args.stuck_loop,
    }
    pf = pq.ParquetFile(args.input)
    selected = _select_indices(pf, quotas, args.seed)
    redactor = SecretRedactor()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bucket_counts: dict[str, int] = {}
    repos: set[str] = set()
    total_msgs = 0
    total_tool_calls = 0
    written = 0

    row_offset = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for rg_idx in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            local_targets = [
                (global_idx - row_offset, selected[global_idx])
                for global_idx in range(row_offset, row_offset + rg_rows)
                if global_idx in selected
            ]
            row_offset += rg_rows
            if not local_targets:
                continue
            rg_table = pf.read_row_group(
                rg_idx,
                columns=[
                    "trajectory_id",
                    "instance_id",
                    "repo",
                    "trajectory",
                    "exit_status",
                    "resolved",
                    "gen_tests_correct",
                    "pred_passes_gen_tests",
                ],
            )
            local_idx_list = [i for i, _ in local_targets]
            taken = rg_table.take(local_idx_list).to_pylist()
            for (_local_i, bucket), row in zip(local_targets, taken, strict=True):
                raw_traj = row.get("trajectory") or []
                msgs = [m for item in raw_traj if (m := _normalize_message(item)) is not None]
                if args.max_turns > 0:
                    msgs = msgs[: args.max_turns]
                if not msgs:
                    continue
                total_msgs += len(msgs)
                total_tool_calls += sum(len(m.get("tool_calls") or ()) for m in msgs)
                repo = str(row.get("repo") or "unknown")
                repos.add(repo)
                bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
                record = {
                    "trace_id": f"swe-rebench-{row.get('trajectory_id')}",
                    "task_id": str(row.get("instance_id") or ""),
                    "domain": "coding",
                    "model": DEFAULT_MODEL,
                    "messages": msgs,
                    "metadata": {
                        "source_dataset": "nebius/SWE-rebench-openhands-trajectories",
                        "bucket": bucket,
                        "repo": repo,
                        "exit_status": str(row.get("exit_status") or ""),
                        "resolved": row.get("resolved"),
                        "gen_tests_correct": row.get("gen_tests_correct"),
                        "pred_passes_gen_tests": row.get("pred_passes_gen_tests"),
                    },
                }
                clean = redactor.redact_obj(record)
                fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
                written += 1

    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    summary = {
        "out": str(args.out),
        "written": written,
        "unique_repos": len(repos),
        "buckets": bucket_counts,
        "total_messages": total_msgs,
        "total_tool_calls": total_tool_calls,
        "sha256": sha,
        "size_mb": round(args.out.stat().st_size / 1e6, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
