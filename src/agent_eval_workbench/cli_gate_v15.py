"""v1.5 gate helpers: per-trial P95 latency, (task_id, trial_index) cohort diff, PR GFM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli_common import CLIConfigError
from agent_eval_workbench.security import SecretRedactor

PR_COMMENT_MARKER = "<!-- agenteval-gate-comment -->"


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def escape_md_inline(value: Any, *, max_chars: int = 200) -> str:
    """Redact FIRST, then truncate, then escape for safe GFM table/quote rendering."""
    redacted = SecretRedactor().redact_text("" if value is None else str(value))
    if len(redacted) > max_chars:
        redacted = redacted[: max(0, max_chars - 3)] + "..."
    return (
        redacted.replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "\\|")
        .replace("`", "\\`")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _linear_percentile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def compute_p95_latency_ms(records: Sequence[Any]) -> tuple[float | None, int, int]:
    """Compute per-trial P95 latency (ms) from full-step `duration_ms` sums.

    Returns (p95_ms_or_none, valid_latency_trials, total_trials).
    Raises CLIConfigError (exit 2) on duplicate `(task_id, trial_index)`.
    """
    seen: set[tuple[str, int]] = set()
    valid: list[float] = []
    for rec in records:
        key = (str(rec.task_id), int(rec.trial_index))
        if key in seen:
            raise CLIConfigError(
                f"duplicate trial identity for P95 latency: task_id={key[0]!r}, trial={key[1]}"
            )
        seen.add(key)
        traj = rec.trajectory if isinstance(rec.trajectory, dict) else {}
        steps = traj.get("steps") or []
        if not steps:
            continue
        durations: list[float] = []
        all_ok = True
        for step in steps:
            d = step.get("duration_ms") if isinstance(step, dict) else None
            if not _is_finite_num(d) or float(d) < 0:
                all_ok = False
                break
            durations.append(float(d))
        if all_ok:
            valid.append(sum(durations))
    total = len(seen)
    if not valid:
        return None, 0, total
    valid.sort()
    return _linear_percentile(valid, 0.95), len(valid), total


def _trial_cost_usd(rec: Any) -> float | None:
    for val in (rec.execution_cost_usd, rec.total_billed_spend, rec.cost_per_run):
        if _is_finite_num(val):
            return float(val)
    return None


def _cohort_cps(records: Sequence[Any]) -> float | None:
    solved = sum(1 for r in records if r.benchmark_passed is True)
    if solved == 0:
        return None
    costs = [_trial_cost_usd(r) for r in records]
    if any(c is None for c in costs):
        return None
    return sum(c for c in costs if c is not None) / solved


def compute_trial_cohort_diff(
    base_records: Sequence[Any], cand_records: Sequence[Any]
) -> dict[str, Any]:
    """Align base/candidate strictly by `(task_id, trial_index)` using `benchmark_passed`."""
    base_map: dict[tuple[str, int], Any] = {}
    cand_map: dict[tuple[str, int], Any] = {}
    for rec in base_records:
        key = (str(rec.task_id), int(rec.trial_index))
        if key in base_map:
            raise CLIConfigError(f"duplicate baseline trial identity: {key}")
        base_map[key] = rec
    for rec in cand_records:
        key = (str(rec.task_id), int(rec.trial_index))
        if key in cand_map:
            raise CLIConfigError(f"duplicate candidate trial identity: {key}")
        cand_map[key] = rec

    common_keys = sorted(set(base_map) & set(cand_map))
    if not common_keys:
        raise CLIConfigError(
            "no common (task_id, trial_index) trials between baseline and candidate"
        )
    missing_in_cand = sorted(set(base_map) - set(cand_map))
    extra_in_cand = sorted(set(cand_map) - set(base_map))

    base_cohort = [base_map[k] for k in common_keys]
    cand_cohort = [cand_map[k] for k in common_keys]
    base_cps = _cohort_cps(base_cohort)
    cand_cps = _cohort_cps(cand_cohort)
    delta_cps = (cand_cps - base_cps) if (base_cps is not None and cand_cps is not None) else None

    newly_failing: list[dict[str, Any]] = []
    for key in common_keys:
        b = base_map[key]
        c = cand_map[key]
        if b.benchmark_passed is True and c.benchmark_passed is False:
            newly_failing.append(
                {
                    "task_id": key[0],
                    "trial_index": key[1],
                    "first_faulty_step": (
                        c.first_faulty_step if c.first_faulty_step is not None else "unknown"
                    ),
                }
            )
    return {
        "common_trial_count": len(common_keys),
        "missing_in_candidate_count": len(missing_in_cand),
        "extra_in_candidate_count": len(extra_in_cand),
        "base_cps": base_cps,
        "candidate_cps": cand_cps,
        "delta_cps": delta_cps,
        "newly_failing_trials": newly_failing,
    }


def write_pr_comment_file(path: Path, content: str) -> None:
    """Write GFM PR comment content safely (mkdir parents, UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def append_bundle_pr_attribution(md_lines: list[str], cohort_diff: dict[str, Any] | None) -> None:
    if cohort_diff is None:
        return
    dcps = cohort_diff["delta_cps"]
    dcps_str = f"{dcps:+.6f}" if isinstance(dcps, float) else "n/a"
    md_lines.extend(
        [
            "",
            "<details><summary>Attribution & Cohort Diff</summary>",
            "",
            f"- Aligned trials `(task_id, trial_index)`: `{cohort_diff['common_trial_count']}` "
            f"(missing in candidate: `{cohort_diff['missing_in_candidate_count']}`, "
            f"extra in candidate: `{cohort_diff['extra_in_candidate_count']}`)",
            f"- `ΔCPS` (aligned cohort, `benchmark_passed`): `{dcps_str}`",
        ]
    )
    nf = cohort_diff["newly_failing_trials"]
    if nf:
        md_lines.extend(
            [
                "",
                "| Newly Failing Trial | First Faulty Step |",
                "| --- | --- |",
            ]
        )
        for item in nf:
            tid = escape_md_inline(item["task_id"])
            ffs = escape_md_inline(item["first_faulty_step"])
            md_lines.append(f"| `{tid}` (trial `{item['trial_index']}`) | `{ffs}` |")
    else:
        md_lines.append("- Newly failing trials: `0`")
    md_lines.extend(["", "</details>"])


def render_gate_markdown(payload: Any, fmt: Any) -> str:
    lines = [
        f"## Gate Summary (k={payload['k']}, pass^k)",
        "",
        "| Check | Value | Threshold | Status | Detail |",
        "| --- | --- | --- | --- | --- |",
    ] + [
        f"| {i['name']} | {fmt(i['value'])} | {i['operator']} {fmt(i['threshold'])} "
        f"| {i['status'].upper()} | {i['detail']} |"
        for i in payload["checks"]
    ]
    lines.extend(["", f"Overall: **{str(payload['status']).upper()}**"])
    return "\n".join(lines)


def render_gate_table(payload: Any, fmt: Any) -> Any:
    from rich.table import Table

    table = Table(title=f"Gate Summary (k={payload['k']})")
    for col in ("Check", "Value", "Threshold", "Status", "Detail"):
        table.add_column(col)
    for i in payload["checks"]:
        table.add_row(
            str(i["name"]),
            fmt(i["value"]),
            f"{i['operator']} {fmt(i['threshold'])}",
            str(i["status"]).upper(),
            str(i["detail"]),
        )
    return table


__all__ = [
    "PR_COMMENT_MARKER",
    "append_bundle_pr_attribution",
    "compute_p95_latency_ms",
    "compute_trial_cohort_diff",
    "escape_md_inline",
    "render_gate_markdown",
    "render_gate_table",
    "write_pr_comment_file",
]
