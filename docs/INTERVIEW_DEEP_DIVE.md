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
   Live gateway probing of `deepseek/deepseek-v4.1-flash` proved `completion_tokens` *includes* `reasoning_tokens` (e.g. `16/16`) and `prompt_tokens` *includes* `cached_tokens`. Pricing tables (`src/agent_eval_workbench/_configs/pricing.v2.yaml`) declare `cached_included_in_input` and `reasoning_included_in_output` per model to prevent double-billing.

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

## 6. v1.1 Engineering Lessons (`proxy`, `mcp`, Dual Skills & Public Ablation)

- **Why control plane (`MCP`) + procedural playbook (`SKILL.md`) beat either alone**: In our 100%-public 3-arm ablation (`tau2-bench` + ICML `Who&When`), `bare` raw JSON reading failed cross-bundle diffs (`0/3`) on both `deepseek-v4.1-flash` and `gpt-6-luna` and cost **3.9×–5.7× more**. Adding `MCP` alone solved large-file costs (`-78%` to `-88%` input tokens) but both models still stumbled on 0-failure bundles (`c4_ci_baseline_step0`: `0/4` DeepSeek, `3/4` GPT-6-Luna) until `agenteval-analyst/SKILL.md` guided them to `get_metrics.sample_traces` — lifting both to **`100%`** on every MCP-supported task (`deepseek` overall `43.8% → 75.0% → 87.5%`, McNemar **`p = 0.039062`**) while cutting reasoning tokens **>80%** vs `bare`.
- **Subtle security & I/O bugs caught by independent Codex reviews (`F-01`–`F-09`)**:
  - Doubly-encoded JSON strings (`"{\"api_key\":\"...\"}"`) escaped naive `{`/`[`-prefix parsers; fixed via separate `json_depth` tracking across string wrappers (`max_depth=6`) so non-`sk-` markers are redacted while deeply nested normal fields stay intact.
  - Opening a write-less FIFO with blocking `os.open` hung before `stat.S_ISREG`; fixed with `os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK`.
  - Wrapping Pydantic `ValidationError` messages via `str(exc)` leaked `input_value` even behind an MCP redactor; fixed by summarizing `loc` + `type` only (`include_input=False`).
  - `SharedBudgetLedger` runs an idempotent single `account()` covering initialization errors and normal zero-dispatch returns (refund on zero dispatch; conservative keep-charged on dispatched cancel/unknown spend).
- **Eval-driven UX fix (`v1.1.1`)**: When `total_failures == 0`, `list_failures` returned `[]` and both `deepseek` and `gpt-6.3-astra` deadlocked guessing `trace_id`s. Adding `trace_count` + `sample_traces` (top 10) to `get_metrics` eliminated the loop (`0/4` 24 calls → `4/4` 6 calls) with zero extra tool-schema bloat.

---

## 7. `v2.0` Single-Trunk B-Track Slimdown & Performance

> Note: the earlier active A-track engine (`harness/`, `adapters/`, `replay/`, `tau2*`) is preserved intact under git tag **`v1.5-full`**. `v2.0` converges `main` onto a single-trunk B-track product: **Observe & Measure (`proxy` / `ingest` / `bundle` / `view` / `gate`) → Failure & Anomaly Attribution (`mcp` + `agenteval-analyst`) → Fix Verification (`retro`) → Trace-to-Benchmark Re-Testing (`mine` / `eval-dp` / `label-dp`)**.

- **Architecture convergence (`-14,201` net lines in `src/`)**: split root `cli_*.py` into thin `cli/` modules (`≤ 250` lines each), consolidated shared atomic/hashing/path/redaction helpers into `utils/`, moved cassette & `anchor_runner_worker.py` into `storage/`, and packaged `_configs/pricing.v2.yaml` inside the wheel (verified outside checkout).
- **PEP 562 lazy loading**: CLI cold-start import median dropped to **`52.9 ms`** (zero eager `fastapi`/`uvicorn`/`httpx`/`jsonschema` imports).
- **Exact `Decimal` budget accounting & concurrency**: `MiningBudgetLedger` enforces exact caps with `ROUND_CEILING` quantum `0.00000001` on reservations only, nonblocking `reserve()` / `reserve_group()` member tokens, and deterministic `eval-dp --concurrency 1..16` with offline serialized byte parity.
- **Soft-anomaly detection (`c7d8a65`)**: `get_metrics.anomalies` surfaces `high_cost_traces` (`≥ 2×` median + `heaviest_step`), `high_latency_traces` (`≥ 2×` median + `slowest_step`), and `low_cache_hit_traces` (`< 20%`) even when `total_failures == 0`, with zero extra MCP tool bloat (**9** read-only tools total).

## 8. `v2.1` Governed `RetroPatch` Loop (Law 1–5 + Atomic `fsync` Transaction)

- **Separation of proposal and authority**: external host agents (Claude Code / Codex) may propose a single-target patch to an operator-allowlisted instruction file (`SKILL.md` / `CLAUDE.md` / `prompts/*.md|txt`). `agenteval` never runs an unconstrained self-rewriting LLM loop.
- **Law 1–5 guardrails**:
  - **Law 1 (Provenance)**: `evidence_sha256` must match SQLite `issued_evidence` and in-memory re-rendered bytes under the current `policy_sha256` (rejecting P-evidence/Q-patch swaps and revoked policies).
  - **Law 2 (Monotonicity)**: monotonic `target_generation` under exclusive `<registry>.lock`; `pending` journals are reconciled first (A rollback / B re-sync finish / third hash stop) before verifying the `committed` head.
  - **Law 3 (Anti-bloat)**: absolute line/char caps + `≥ 90%` near-limit strict net reduction (LF-normalized).
  - **Law 4 (Surface safety)**: exact relative allowlist, hard protected-path exclusion, `policy`/`registry`/`.lock` outside `workspace_root`, full-surface secret redaction, hardlink-safe `0600` backup (`mkstemp` + `fsync` + `os.replace`).
  - **Law 5 (Same-failure binding)**: only trusts `AttributionResult` extracted from the SHA-256-locked source bundle (rejects caller overrides, `inconclusive`, ambiguous candidates, `L3`/`L4`, and `knowledge`).
- **Durable apply**: `pending` journal → `0600` backup `fsync` → temp `fsync` + hash check → live `(dev, ino, size, sha256) == captured_stat` recheck → `os.replace` → parent-dir `fsync` → `committed`.

## 9. `v2.2` Real-World `SWE-rebench-openhands` Validation (250 Repos, 136 Decision Points)

- **Corpus**: sampled **250 failed trajectories across 250 unique real-world GitHub repos** from `nebius/SWE-rebench-openhands-trajectories` (`35,324` messages, `17,535` tool calls).
- **4 real production defects surfaced & fixed**:
  1. `decision_point.py` circular import (fixed via PEP 562 `__getattr__`) and standalone `role == "tool"` predicates (`is_failure_event` / `is_execution_result_event`) lifting zero-LLM pilot hit rates from `0/50 → 37/50` (`unchanged_retry_after_error`) and `0/50 → 49/50` (`ignored_error_remediation`).
  2. Reasoning tokens exhausting `max_tokens = 512 / 1024`: raising defaults to `2048` dropped `ungradable` from **`13/15 (86.7%) → 1/15 (6.7%)`** at slightly lower cost (`$0.1292 → $0.1287`).
  3. Per-item `HTTP 400 / 502` policy-refusal & exhausted `ReadTimeout` degradation (`provider_content_policy` / `provider_timeout`) cleanly releasing ledger reservations instead of aborting the batch.
  4. `_parse_judge_payload` `score → remediation_quality` fallback when `remediation_quality` is omitted (explicit `null` stays `None`), recovering **13/16** `secret_leak` verdicts.
- **Mining suite (all 3 frames, `$1.62` spend, `overshoot = 0.0`)**: **`136` built** (`ignored_error_remediation`: `50`, `unchanged_retry_after_error`: `35`, `unverified_completion_claim`: `26`, `secret_leak`: `25`; `hallucinated_tool_or_args` honestly rejected `1/44`), `negative_sample_miss_rate = 0.000–0.125` (`0` ungradable across `60` audited negatives).
- **Live `gpt-6.1-terra` eval & cross-family blind calibration**: `135/136` gradable, **`0` `ReadTimeout`**, `78/78` fails were `avoided_violation_but_low_quality` (mostly score `3/5` honest partial remediation without write tools). **85-row** cross-family blind pre-screening (`Gemini Flash` + `gpt-6-luna`: **79/85 = 92.9%**, `Neon` 6/6 adjudication) gave `calibration_n = 81` (`≥ 60`) and honestly emitted `rejected_degenerate_judge / missing_class` because `0/81` were positive violations.
- **Live `RetroPatch` proven in both directions**:
  - **§13.3 `REJECT`**: headline `pass_rate` rose `50% → 60%`, `raw_violation_rate` fell `20% → 13.3%`, yet `0` true `fail → pass` flips and `ΔCPS = +$0.000329` → gate blocked the false improvement.
  - **§13.5 `PASS`**: 8 real items (`2` base `pass`, `6` base `fail q=3`), 4-point patch yielded `pass 2 → 5` (**`3` true `fail → pass` flips**), `pass_rate 28.6% → 62.5%`, **`CPS $0.5154 → $0.2060` (`-60.0%`)**.
