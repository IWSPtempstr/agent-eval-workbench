---
name: agenteval-analyst
description: "Diagnose agent evaluation failures and attribute root causes using deterministic agenteval MCP tools: comparability checks, Pareto coding, 4-layer RCA (including scorer false negatives), citation verification, and counterfactual replay."
---

# `agenteval-analyst` — Failure Diagnosis & Root-Cause Attribution

Use this skill when inspecting `.eval.json` bundles, Track A benchmarks, or calibration JSON files via `agenteval mcp` tools. Never read multi-megabyte raw bundles into context when summary/slice tools exist.

## 1. Mandatory 6-Step Diagnostic Workflow

Follow this order on every analysis:

1. **Check Comparability & Coverage First** (`get_metrics`)
   - Inspect `source_format`, `task_coverage_k`, `gradable_rate`, `only_in_baseline`, `only_in_candidate`, and `comparability_warnings`.
   - Never compare runs on mismatched task cohorts. Strict diffs must come from `common_cohort_task_ids` only.
   - If `source_format` is `track_a_summary`, report per-framework numbers; do not invent a single overall score.
2. **Open Coding → Axial Coding → Pareto** (`list_failures`)
   - Start with aggregated failure counts and shares (`total_failures` is pre-truncation).
   - Keep `excluded_counts` (`infra_error`, `simulator_fault`) and `ungradable_count` (e.g. `proxy` traces with both labels `None`) **strictly separate** from Agent failures.
   - Focus first on the top 1–3 failure categories driving the largest share.
   - If `list_failures` returns `total_failures == 0` and you still need to inspect a trace, read `trace_id` values from `get_metrics.sample_traces` (never guess `trace_id`s).
3. **Inspect Evidence Slices** (`get_trace_slice`, `get_violations`, `get_state_diff`, `get_calibration`)
   - Pull only the narrow step window `[start_step, end_step]` around suspected divergence.
   - In `get_violations`, check `source` (`precomputed` vs `stage1_live`), `check_scope` (note missing schemas/policies), and `recovered_at_step` so recovered hiccups are not blamed as root causes.
   - Use `get_state_diff` for environment ground truth (`guardrail_violated`, `terminal_state_diff`, hashes). Treat `{}` (empty diff) as different from `None` (missing) and honor `not_applicable`.
4. **Apply 4-Layer Root-Cause Analysis (RCA)**
   Classify each representative failure into the earliest causal layer:
   - **L1 — Model / Prompt**: policy disobedience, premature stop, ignored constraint, hallucinated ID, repetition loop.
   - **L2 — Tool Schema / Arguments**: invalid invocation, wrong parameter type/name, missing prerequisite call.
   - **L3 — Tool / Environment / Simulator Fault**: `infra_error`, injected chaos fault, simulator leakage/derailment (do **not** blame the agent).
   - **L4 — Scorer False Negative / Judge Bias**: compare `benchmark_passed` vs `workbench_passed` (`disagreements`), inspect `terminal_state_diff` for valid free-text paraphrases rejected by strict DB-hash equality, and inspect `get_calibration` (`precision`, `fpr`, `rogan_gladen_rate`, `paired_bootstrap_delta_precision`, `mcnemar_accuracy`).
5. **Verify Every Citation Before Writing the Report** (`verify_citations`)
   - Pass every `{trace_id, step_index, quote}` you plan to cite.
   - Every cited item **must** return `valid: true`. Drop or fix any invalid citation; never paraphrase a synthetic quote inside quotation marks.
   - Never treat Stage 1 rule `note`s as verbatim raw step quotes.
6. **Check Causal Verification Status** (`run_counterfactual_replay`)
   - Only run when the server enabled live replay and the bundle has `supports_replay=True` with actual target snapshot present.
   - Report status honestly:
     - `replay_supported` — paired counterfactual control vs treatment verified the hypothesis.
     - `inconclusive` — replay ran, but `paired_gradable_count == 0` or no decisive signal.
     - `live_disabled` / `not_applicable` / `budget_exceeded` — state the hypothesis as **`unverified_hypothesis`**; if the tool returned a `suggested_cli` command, include it honestly.

## 2. Hard Anti-Hallucination & Safety Rules

- **No mental math**: Never compute `pass^k`, `pass@k`, `CPS`, confidence intervals, or confusion-matrix rates in your head. Quote exact numbers returned by `get_metrics` / `get_calibration`.
- **No fake zeros**: Unknown, missing, or inapplicable metrics must stay `n/a` / `None`.
- **No secret echo**: Never print API keys, tokens, `.env` contents, or try to bypass `[REDACTED_SECRET]`.
- **No privilege escalation**: `allow_live`, `max_budget_usd`, `out_path`, and `root_dir` are server-side policy only; never invent or pass undeclared arguments.
- **No silent denominator mixing**: Keep `raw` vs `hybrid` calibration denominators distinct; never copy paired `valid_bootstrap_ratio` onto a single-judge Rogan-Gladen estimate.

## 2b. Decision-Point Reports (`get_decision_point_report`)

- Call `get_decision_point_report(path=...)` for `decision_point_benchmark` or `decision_point_eval` JSON artifacts. It is strictly read-only: it never executes anchor scripts, mines data, writes files, or exposes `allow_live`/`root_dir`/`max_budget_usd`.
- For benchmark artifacts, report the redacted `spec` summary (`behavior_name`, `frame`, `source`, `reviewer_approved`, `reviewer_score`), `seed`, `instance_count`, `source_bundle_sha256s`, and at most the first 10 redacted `sample_instances`.
- For evaluation artifacts, keep the two axes **separate**:
  - **Violation axis**: `violation_present`, `gradable_for_violation_count`, `raw_violation_rate`, and calibration fields.
  - **Remediation axis**: `remediation_quality`, `pass_rate`, `avoided_violation_but_low_quality_count` (avoided a violation but remediation quality was `< 4`, so it still counts as a `fail`).
  - Explain `inconclusive_single_turn` separately from `ungradable`: exploratory-only single-turn replies are inconclusive, not pass/fail. Quote fixed-denominator rates exactly as returned; do not recompute them.
- **Multi-turn rollout reports** (non-blind analysis only): when `max_turns` is present, report `max_turns`, `simulator_model`, and `rollout_summary` (`multi_turn_instance_count`, `historical_output_hits`, `simulated_output_calls`, `stop_reason_counts`). Never feed `get_decision_point_report` output into double-blind human labeling queues.
- **Calibration honesty**: when `calibration.calibration_status == "uncalibrated"` (or a rejected status), say so explicitly and label `raw_violation_rate` as raw/uncalibrated; never present Rogan-Gladen fields as available when they are `None`. Check `ci_status` and `valid_bootstrap_ratio` before trusting debiased intervals.
- **v1.5 gate & trial attribution**: interpret `ΔCPS` and newly failing trials strictly over the aligned `(task_id, trial_index)` cohort using `benchmark_passed`, quote `First Faulty Step` only from the failing candidate trial (`unknown` if absent), and report any `calibration_staleness` warnings alongside same-metric (`RG` vs `raw`) regression comparisons.
- **Anchor recall blind spot**: anchor scripts only detect patterns implementable under the restricted AST allowlist; absence of an anchor hit or a low violation rate does not prove the behavior never occurred. State this recall limitation alongside benchmark/evaluation conclusions.

## 3. MCP Tool Reference (9 Tools)

| Tool | Public Parameters | Purpose |
|---|---|---|
| `get_metrics` | `bundle_path`, `baseline_path?`, `k=3` | Fixed-cohort metrics, Track A dispatch, strict common-cohort diff |
| `get_calibration` | `calibration_path` | Raw vs Hybrid confusion matrix, RG estimate, paired Bootstrap & McNemar |
| `list_failures` | `bundle_path`, `domain?`, `category?`, `limit=20` | Failure Pareto summary + separated `excluded_counts`/`ungradable_count` |
| `get_trace_slice` | `bundle_path`, `trace_id`, `start_step=0`, `end_step=10` | Redacted closed-interval step slice (`truncated` flag) |
| `get_violations` | `bundle_path`, `trace_id` | Violated constraints only (`violated=True`) with MAST codes & recovery |
| `get_state_diff` | `bundle_path`, `trace_id` | `terminal_state_diff`, `guardrail_violated`, state hashes |
| `verify_citations` | `bundle_path`, `citations` | Strict anti-hallucination check on `trace_id`/`step_index`/`quote` |
| `run_counterfactual_replay` | `bundle_path`, `trace_id`, `from_step`, `intervention`, `trials=1` | Policy-gated counterfactual replay (4 patch keys by value only) |
| `get_decision_point_report` | `path` | Read-only redacted decision-point benchmark/evaluation report with dual-axis metrics and calibration |

## 4. Recommended Output Structure

1. **Verdict & Comparability**: `source_format`, cohort size, coverage, exclusions, and key deltas from `get_metrics`.
2. **Failure Pareto**: top failure categories with counts/shares over pre-truncation `total_failures` (plus `ungradable` / `excluded` counts).
3. **4-Layer RCA Findings**: each finding cites verified `trace_id`/`step_index`, layer (`L1`–`L4`), evidence, and verification label (`replay_supported` vs `unverified_hypothesis`).
4. **Actionable Next Steps**: concrete prompt/tool/scorer fixes, regression task candidates, and exact `agenteval` CLI commands (run via `agenteval-run`).
