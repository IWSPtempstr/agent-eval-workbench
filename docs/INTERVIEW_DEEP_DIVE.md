# Architecture & Engineering Deep Dive (Interview Notes)

This document summarizes the key design choices, mathematical subtleties, and real failure modes caught and fixed during the build of **`agent-eval-workbench`**.

---

## 1. Dual-Core Design: Why Both White-Box `Harness` and Black-Box `Adapters`?

- **Problem**: Evaluating external frameworks (LangGraph, CrewAI, smolagents, OpenAI Agents, Go/Node/Rust agents) requires **black-box protocol adapters** (`callable`, `langgraph`, `openai_agents`, `stdio` NDJSON, `HTTP POST /v1/agent/step`) plus **passive ingestion** (OTel JSONL / Messages JSONL). Meanwhile, measuring the ROI of context compaction, KV prefix locking, memory isolation, or idempotency guards requires a **controlled white-box `AgentHarness`** holding the base model constant.
- **Boundary**: `TrajectoryIR v1.2.0` (`src/agent_eval_workbench/schemas/trajectory.py`) stores **only immutable raw execution facts** plus explicit `TraceCapabilities` (`has_environment_state`, `has_step_checkpoints`, `has_token_usage`, `has_cost_ledger`, `supports_replay`, `supports_actor_attribution`). Derived objects (`EvaluationResult`, `CostResult`, `AttributionResult`, `CalibrationResult`, `MetricsResult`, `ReplayRun`) live separately so old runs can be re-graded, re-priced, or re-attributed without mutating historical bundles. Unknown observations stay `None` — never synthesized into `0` or `""`.

## 2. Three Subtle Statistical Traps We Explicitly Eliminated

1. **Rogan-Gladen Prevalence ≠ Per-Trial Labels**:  
   $\hat{\theta}_{RG} = (\hat{p}_{raw} - \widehat{FPR}) / (\widehat{TPR} - \widehat{FPR})$ estimates *population* true pass rate — it cannot tell you *which* trial succeeded. Two 50%-overall agents can have `pass^2 = 50%` (tasks `[5/5, 0/5]`) vs `pass^2 = 20%` (tasks `[3/5, 2/5]`). Therefore Layer 1+2 produce boolean per-trial verdicts for `pass@k`/`pass^k`, while Layer 3 produces population-level debiased rate + Bootstrap CI.
2. **Dynamic Task Denominator Drift (`fixed_cohort` vs `available_case`)**:  
   If a candidate drops a hard failing task due to `infra_error`, a naive dynamic denominator silently boosts `pass^3` from 90% to 100%! Our CLI `diff` and `gate` freeze `common_cohort = {t in base ∩ cand : eligible(t, k_max)}` **once** before evaluating both sides across `k=1..k_max`, catching the exact 10-task / 90%-coverage / **11.11 pp** regression counterexample.
3. **Mutually Exclusive Nested Token Buckets**:  
   Live gateway probing of `deepseek/deepseek-v4.1-flash` proved `completion_tokens` *includes* `reasoning_tokens` (e.g. `16/16`) and `prompt_tokens` *includes* `cached_tokens`. Pricing tables (`configs/pricing.v2.yaml`) declare `cached_included_in_input` and `reasoning_included_in_output` per model to prevent double-billing.

## 3. Hardest Real Bugs Caught by Independent Codex Reviews

- **Fake-Green CI (`P0-01`)**: The initial `run --cassette --offline` shortcut returned a pre-baked snapshot bundle without running candidate code. Fixed by replacing the cassette with recorded step responses (`examples/ci_regression_cassette/{responses.json,tasks.json}`) so CI executes real candidate tools, sandbox state transitions, and `BenchmarkRewardPolicy` offline — proven by negative regression tests dropping pass rate to `0%` (exit `1`) while distinguishing `cassette_mismatch` (wrong model/seed).
- **Structured Secret Leakage Before Serialization (`P0-02` / `P0-R1`)**: Calling `redact_text()` on raw HTTP error bodies or pre-serialized `function.arguments` strings loses JSON key semantics, letting opaque secrets slip past regexes. Fixed by parsing JSON → `SecretRedactor.redact_obj()` → re-serializing *before* logging, raising, sending across `stdio`/`HTTP`, or embedding in HTML (plus escaping `<` as `\u003c` so `<!--<script>` cannot trigger HTML5 script double-escape parsing).
- **Cross-Step Temporal Leakage in Attribution (`D-08` / `D-10`)**: Attaching delayed tool outputs from step 1 onto step 0's call event retroactively marked `verified_identity=True` before a mutating call at step 1. Guarded with `output_step_index == step_index` for prefix entity/identity updates while preserving cross-step error detection and `recovered_at_step`.
- **Orphaned Tool-Message Window Trimming (Phase 4 Smoke Test)**: Sliding-window truncation (`dynamic[-8:]`) cut between `assistant.tool_calls` and `role="tool"`, triggering HTTP 400 on OpenAI-compatible gateways. Fixed by advancing past leading `role="tool"` entries after trimming.
- **Free-Text DB-Hash False Negatives (`tau2_retail`)**: Verbatim `cancellation_reason` strings caused 9/15 framework failures on exact `get_data_hash()` despite correct state mutations — motivating pairing strict DB hashes with `ENV_ASSERTION` and structured field diagnostics.

## 4. Security & Reliability Checklist

- Explicit env allowlist (`scrub_subprocess_env`) prevents `OPENAI_API_KEY` / `*_TOKEN` / `*_SECRET` from reaching `stdio` child processes.
- `SubprocessStdioAdapter` applies a full-lifecycle deadline covering **both** blocking `stdin.write` and `stdout.readline`, with bounded background `stderr` draining.
- `CallableAgentAdapter` and `OpenAIAgentsAdapter` determine calling convention *before* invoking user code — never retrying side-effecting callables after `KeyError`/`TypeError`/`AttributeError`.
- `agenteval view` enforces loopback-only binding (`127.0.0.1` / `localhost` / `::1`), path-traversal rejection, and a custom redacted HTTP 422 validation error handler.
- `pytest --agent-eval` installs a non-loopback network guard (`socket`/DNS/`httpx`) unless `--agent-eval-live` is explicitly passed.
- Zero Redis / zero message queues: local-first JSON/SQLite + in-process `asyncio` locks keep deployment trivial and CI reproducible.

## 5. Honest Scope Boundaries

- Planning is intentionally **not** hardcoded in `AgentHarness`; reasoning/planning lives inside the evaluated model or external orchestrator.
- `Who&When` pure-chat transcripts lack `tool_calls` and state hashes, so deterministic rules abstain (`inconclusive=100%`) rather than guessing.
- The 24-case Judge calibration set is a controlled decoy-heavy test confirming Layer 1 hard-gating effectiveness (`Precision: 60% → 100%`), not a general population prevalence study.
- `agenteval view` currently exposes backend annotation endpoints (`/api/annotations`) with CLI `calibrate --eval-bundle` join support; the Vue UI panel for direct browser annotation submission is a natural future enhancement.
