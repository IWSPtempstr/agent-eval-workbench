# `agent-eval-workbench` (`agenteval`) ⚖️🔬

[![Release](https://img.shields.io/badge/release-v2.2.0-1a4a8c?style=flat)](https://github.com/IWSPtempstr/agent-eval-workbench/releases/tag/v2.2.0) · [![Quick Start](https://img.shields.io/badge/🚀_Quick_Start-3_commands-2E7D32?style=flat)](#quick-start) · [![Live Results](https://img.shields.io/badge/📊_Live_Results-v1.0--v2.2.0-1a4a8c?style=flat)](#live-results) · [![Interactive Report](https://img.shields.io/badge/HTML_Report-zero--Node-4B2E83?style=flat)](docs/report.html) · [![Eval Report](https://img.shields.io/badge/📄_Eval_Report-Markdown-b31b1b?style=flat)](docs/EVALUATION_REPORT.md) · [![Tests](https://img.shields.io/badge/tests-491_passed-2E7D32?style=flat)](#quick-start) · [![Python](https://img.shields.io/badge/python-3.12+-3776AB?style=flat&logo=python&logoColor=white)](#quick-start) · [![GitHub stars](https://img.shields.io/github/stars/IWSPtempstr/agent-eval-workbench?style=flat&logo=github&logoColor=white&color=gold&label=Stars)](https://github.com/IWSPtempstr/agent-eval-workbench/stargazers)

🌱 *Framework-agnostic, local-first evaluation workbench for external AI agents: zero-code recording & metrics → failure & soft-anomaly attribution → gated patch verification → trace-to-benchmark re-testing.*

![agent-eval-workbench overview dashboard](docs/assets/view_1_overview.png)

> **Try it locally in 3 commands (zero API key, zero Node.js):**
> ```bash
> pip install -e .
> agenteval gate --candidate examples/ci_baseline.eval.json --baseline examples/ci_baseline.eval.json --min-pass-rate 0.0
> agenteval bundle examples/ci_baseline.eval.json --output _site --title "Agent Eval Report" && agenteval view --bundle examples/ci_baseline.eval.json
> ```

```mermaid
flowchart LR
  A["External Agent<br/>(OpenHands / Claude Code / Codex / OpenAI-compatible)"] --> B["1. Observe, Detect & Measure<br/>proxy / ingest -> bundle / view / gate"]
  B --> C["2. Failure & Anomaly Attribution<br/>9-tool read-only MCP + anomalies Top-K"]
  C --> D["3. Fix Verification (Patch Gate)<br/>retro preview | validate | verify | apply"]
  D --> E["4. Trace-to-Benchmark Re-Test<br/>mine -> eval-dp -> label-dp"]
  E --> B
```

> **End-to-End 4-Stage Workflow (`v2.2.0`)**:
> 1. **Observe, Detect & Measure** (`proxy` / `ingest` → `bundle` / `view` / `gate`) — Zero-code-change recording of **any external Agent** (OpenHands, Claude Code, Codex, LangGraph, OpenAI-compatible apps), error detection, runtime & FinOps metrics (`CPS`, latency, cache hit rate), and CI regression gating.
> 2. **Failure & Anomaly Attribution + Read-Only Diagnosis** (`agenteval mcp` + `agenteval-analyst`) — Diagnose not only hard failures, but also **low metrics, cost spikes, latency outliers, loops, and abnormal behavior** (`L1–L4` localization + `get_metrics.anomalies` + verified evidence quotes).
> 3. **Fix Verification / Patch Gate** (`agenteval retro preview|validate|verify|apply`) — Verify an external agent's instruction patch under Law 1–5 guards so only real fixes with non-regressing coverage and bounded `ΔCPS` are promoted atomically.
> 4. **Trace-to-Benchmark Re-Testing** (`agenteval mine` → `agenteval eval-dp` → `agenteval label-dp`) — Distill confirmed real failures and anomalies into calibrated regression exams for ongoing model/prompt re-testing.

💡 *Works with any OpenAI-compatible agent (zero code changes via `agenteval proxy`), OpenHands, passive OTel/Messages JSONL, or local **Claude Code / Codex** sessions — no Redis, no Docker, no Node.js runtime required.*

> **Five concrete engineering questions `agenteval` is built to answer:**
> 1. **Did the external agent run cleanly, and are its metrics healthy?** (Errors, tool failures, loops, latency, prefix-cache hit rate, token billing, and `Cost-per-Solved` via `proxy` / `ingest` / `bundle` / `gate`)
> 2. **Why did it fail or underperform?** (`First Faulty Step` locator, `L1–L4` attribution for failures, low metrics, and anomalies, plus citation-verified read-only MCP diagnosis)
> 3. **Does a proposed fix actually work without regressing metrics or cost?** (Paired `agenteval retro verify|apply` patch gate with Law 1–5 guards)
> 4. **How do we lock confirmed issues into repeatable regression exams?** (Closed-AST `agenteval mine` + dual-axis `agenteval eval-dp` + double-blind `agenteval label-dp`)
> 5. **Can we trust the judge?** (Layer 1 deterministic state gate + Layer 2 evidence-anchored judge + Layer 3 Rogan-Gladen debiasing)

---

## Contents

1. [How to Run — Pick Your Entry Point](#how-to-run)
2. [What's New](#whats-new)
3. [Quick Start](#quick-start)
4. [Live Benchmark & Ablation Results](#live-results)
5. [Architecture](#architecture)
6. [MCP Server & Built-in Skills](#mcp-and-skills)
7. [CI & Security Guardrails](#security-and-ci)

---

<a id="how-to-run"></a>

## 1. 🎯 How to Run — Pick Your Entry Point

> Every workflow runs standalone. Already have a live agent? Start with **Proxy Mode**. Have passive logs or local coding sessions? Jump to **Trace-to-Benchmark Mode**. Want deterministic CI gating? Use **CI Gate Mode**. Want Claude Code / Codex to diagnose bundles for you? Connect **MCP + Skills**.

**🔥 Trace-to-Benchmark Mode (v1.2–v2.0)** — turn passive traces (or local Claude Code / Codex logs) with *no DB ground truth* into bounded multi-turn read-only rollouts and double-blind calibrated regression benchmarks:

```bash
agenteval ingest --adapter passive_otel --input traces.otel.jsonl \
  --benchmark custom --domain retail --seed 42 --out runs/passive.eval.json

agenteval mine --input examples/ci_baseline.eval.json \
  --behavior-id skipped_check_before_destructive \
  --out runs/dp_benchmark.json --k-min 5 --k-max 50 --seed 42 --max-budget-usd 0.20 \
  --audit-negatives 5

# Single-turn (--max-turns 1, default) or bounded read-only multi-turn (--max-turns 2..5)
agenteval eval-dp --benchmark runs/dp_benchmark.json \
  --bundle examples/ci_baseline.eval.json --max-turns 3 --concurrency 4 \
  --model deepseek/deepseek-v4.1-flash --judge-model google/gemini-3.8-flash \
  --simulator-model gpt-6-luna --out runs/dp_eval.json --seed 42 --max-budget-usd 0.25

# Double-blind calibration queue (interactive TTY or --export-blind / --import-blind)
agenteval label-dp --benchmark runs/dp_benchmark.json \
  --eval runs/dp_eval.json --bundle examples/ci_baseline.eval.json \
  --judge-model google/gemini-3.8-flash --seed 42 \
  --export-blind runs/blind_queue.json --blind-meta runs/blind_queue.meta.json \
  --out runs/calibration_labels.json

agenteval eval-dp --benchmark runs/dp_benchmark.json \
  --model deepseek/deepseek-v4.1-flash --judge-model google/gemini-3.8-flash \
  --calibration-labels runs/calibration_labels.json \
  --out runs/dp_eval_calibrated.json --seed 42 --max-budget-usd 0.25

agenteval gate runs/dp_eval_calibrated.json --max-violation-rate 0.20 --min-pass-rate 0.70 --markdown
```

Three design guardrails baked in:
- 🔒 **Closed AST + no-network subprocess sandbox** — generated anchors run with zero `import`, zero network, POSIX `rlimit`, immediate `killpg` on raw cap overflow, and full-buffer redaction before truncation.
- ⚖️ **Dual-axis scoring** — separates binary `violation_present` (evidence-anchored) from `0–5` `remediation_quality`, labels legitimate single-turn exploration as `inconclusive_single_turn`, and wires polarity-safe **Rogan-Gladen** debiasing (`uncalibrated` honestly reported without human labels).
- 💸 **Fail-closed budget & offline replay** — pre-dispatch worst-case reservation via `MiningBudgetLedger` + 100% deterministic `--offline --cassette` replay.

**🔌 Zero-Code-Change Proxy Mode** — record any OpenAI-compatible agent without touching its source code:

```bash
agenteval proxy --upstream https://api.openai.com/v1 --inject-key-env OPENAI_API_KEY \
  --max-budget-usd 1.00 --out runs/proxy.eval.json --html runs/proxy_report.html
```

**🚦 Deterministic CI Regression Gate Mode** — catch regressions on `pass^k`, `Cost-per-Solved`, and guardrail violations with zero live API calls:

```bash
agenteval gate examples/ci_baseline.eval.json --baseline examples/ci_baseline.eval.json \
  --offline --k 3 --min-pass-hat-k 0.60 --min-coverage 0.90 --min-gradable-coverage 0.90 \
  --max-regression-pp 5.0 --max-cost-per-solved 0.05 --max-guardrail-violations 0 --markdown
```

**🤖 Agent-Driven Diagnosis Mode (MCP + Skills)** — let Claude Code / Codex / Cursor inspect metrics, verify citations, and run 4-layer RCA without hallucinating step indices or math:

```bash
agenteval skills install --target dir --dest ~/.claude/skills
agenteval mcp --root-dir runs/
```

---

<a id="whats-new"></a>

## 2. ✨ What's New

- **v2.1** — Added the governed external-agent retrospective patch loop: shared single-target deterministic `RetroPatch` renderer (exact `add`/`replace`/`remove`/`consolidate` anchors, LF normalization, no-op/duplicate/overlap rejection), operator-locked `operator_policy.json` (exact relative allowlist + hard protected-path exclusions), `eval-dp --system-appendix` faithful `role == "system"` isolation with anti-truncation, strict full-request promotion cassettes, sealed per-turn continuation usage with `evaluated_model`-only pricing, `agenteval retro preview|validate|verify|apply` under `<registry>.lock` with SQLite `issued_evidence`/`patch_ledger` pending-journal + `fsync` durable transaction, Law 1–5 guards (same-failure `AttributionResult` binding, deterministic L1–L4 mapping, `>= 90%` strict reduction, secret/path safety), 9th read-only MCP tool `validate_retro_patch`, and `agenteval-analyst` Mode B discipline. Test suite: **487 passed**.
- **v2.0** — Single-trunk B-track release: removed the legacy active-run harness, adapters, replay, and redundant full-trace evaluators; added thin `cli/` + shared `utils/` + `storage/` packages, packaged `_configs/pricing.v2.yaml`, OTel GenAI `v0.1.0` JSON-safe span metadata, `agenteval ingest`, 8 pure read-only MCP tools, lazy CLI loading, per-instance `view` cache, exact Decimal `MiningBudgetLedger` with cancellable reservations and `eval-dp --concurrency 1..16` offline determinism, honest `mine --audit-negatives`, and full test runtime `< 25 s`. Test suite: **468 passed**.
- **v1.4** — Added bounded multi-turn read-only decision-point rollout (`agenteval eval-dp --max-turns 1..5` with `--bundle`, `--simulator-model`, fail-closed static read-only classifier, Pre-Mutation Horizon Tier-1 `$0.0` replay + Tier-2 Trace-Grounded Simulator, online wire `max_tokens` UTF-8 budget guard, and Any-Turn Anti-Wash 3-tier judge precedence), double-blind multi-turn & anti-truncation `label-dp` projection (`c1`/`c2` normalization + per-item HMAC `call_eq_tag`), and MCP `rollout_summary`. Zero hash drift on single-turn artifacts. Test suite: **651 passed** (v1.4 archive).
- **v1.3** — Added double-blind decision-point calibration (`agenteval label-dp`) mixing historical cut points and model continuations, HMAC opaque `sample_id` queues with `.prev` atomic crash recovery, cross-model `(evaluated_model, response_sha256)` and ordered `judge_models` fail-closed calibration guards (`--allow-judge-mismatch` / `--allow-legacy-labels`), panel-level atomic budget reservation, and tool-call-only canonical JSON `evidence_quote` matching. Test suite: **613 passed**.
- **v1.2** — Added passive-trace decision-point mining (`agenteval mine` with 6-family catalog + custom Anchor Synthesis Loop), closed AST + no-network process-group anchor sandbox, dual-axis continuation eval (`agenteval eval-dp`) with polarity-safe Rogan-Gladen calibration, `agenteval gate` dual-axis branch, read-only MCP tool `get_decision_point_report`, and read-only local Claude Code / Codex session exporter (`scripts/export_local_sessions.py`). Test suite: **601 passed**.
- **v1.1** — Added zero-code-change recording proxy (`agenteval proxy`), read-only `stdio` MCP server (`agenteval mcp`), dual built-in Skills (`agenteval-run`, `agenteval-analyst`), and `agenteval skills path|install`.
- **v1.0** — Core dual-core workbench (`AgentHarness` + black-box adapters + OTel/Messages ingestion), `TrajectoryIR v1.2.0`, 3-layer judge calibration, `Who&When` attribution, counterfactual replay, FinOps CPS, and zero-Node single-file HTML report.

---

<a id="quick-start"></a>

## 3. 🚀 Quick Start

```bash
# 1. Install editable with dev dependencies (Python 3.12+)
pip install --no-build-isolation -e ".[dev]"

# 2. Verify CLI and run full offline test suite (487 tests, < 25 s, zero API keys required)
agenteval --version
pytest -q

# 3. Export a self-contained interactive report or launch the loopback-only viewer
agenteval bundle examples/ci_baseline.eval.json --output report.html
agenteval view examples/ --port 8765 --no-browser
```

<details>
<summary><b>📂 Optional: Export &amp; sanitize your local Claude Code / Codex sessions (read-only → gitignored <code>data/exports/</code>)</b></summary>

```bash
# 1. Read-only export (drops sidechains, compactions, thinking blocks; redacts secrets + PII before truncation)
python scripts/export_local_sessions.py --source all --limit 20 --out-dir data/exports/local_sessions

# 2. Ingest into standard EvalBundle for HTML report, MCP diagnosis, or `agenteval mine`
agenteval ingest --adapter passive_messages \
  --input data/exports/local_sessions/local_sessions.jsonl \
  --out data/exports/bundles/local_20.eval.json
```

</details>

<details>
<summary><b>🧪 CLI Subcommands &amp; Exit Codes</b></summary>

- **Subcommands**: `ingest` · `diff` · `bundle` · `view` · `gate` · `mine` · `eval-dp` · `label-dp` · `proxy` · `mcp` · `skills` · `baseline` · `retro` (`preview|validate|verify|apply`)
- **Exit codes**: `0` pass/ok · `1` regression / reject / threshold fail / `cassette_mismatch` / budget error · `2` CLI/config/schema/safety error · `3` unreachable gateway with no cache.
- **`eval-dp --concurrency 1..16`**: online runs overlap workers under the shared fail-closed `MiningBudgetLedger`; offline cassette replay auto-serializes to keep output bytes and `evaluation_sha256` identical to `--concurrency 1`.
- **`mine --audit-negatives N`**: deterministically samples up to `N` anchor-negative complete traces and reports `negative_sample_miss_rate` (with `audited_negative_ungradable_count` excluded from the denominator).

</details>

---

<a id="live-results"></a>

## 4. 📊 Live Benchmark & Ablation Results (v1.0–v1.4)

Full report: **[`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md)** · Interactive zero-Node HTML: **[`docs/report.html`](docs/report.html)** · Engineering deep dive: **[`docs/INTERVIEW_DEEP_DIVE.md`](docs/INTERVIEW_DEEP_DIVE.md)**

| Track / Evaluation | Key Quantitative Result | Total Spend |
|---|---|---:|
| **Track A — `tau2-bench` 3 domains × 5 tasks × `N=3` (180 trials)** | All 4 tie at **`pass^3 = 66.67%`**, yet **`smolagents`** costs **\$0.001669/solved** (**2.06×** more) vs **`builtin_harness_full`** (**\$0.000811/solved**) and **`langgraph`** (**\$0.000820/solved**) | \$0.1293 |
| **Track B — `Pi coding agent` v1.11.0 (`--mode json`, 3 bug-fix tasks)** | **3/3 `pytest` PASS**, 0 loops (`max_repeat=1`), **86.91%** avg prefix-cache hit rate | \$0.0171 |
| **Judge Calibration (24 cases, 8 fake-completion decoys)** | Raw LLM Judge **`Precision = 60.0%` (`FPR = 66.7%`)** → Hybrid Judge **`100.0%` (`FPR = 0.0%`)**, **`ΔPrecision = +0.4000`**, McNemar **`p = 0.0078`** | \$0.0020 |
| **Official ICML `Who&When` (`1bcbbd96`, GT firewall)** | Rule baseline abstains honestly (`184/184 inconclusive`); single-pass LLM (`n=40`): `Who = 15.0%`, `Step@1 = 10.0%`, `Step±1 = 15.0%` | \$0.0301 |
| **v1.1 MCP + Skill 3-Arm Ablation (`tau2-bench` + `Who&When`, 16 tasks)** | `deepseek-v4.1-flash`: `bare` **`43.8%`** → `mcp_only` **`75.0%`** → **`mcp_skill` `87.5%`** (**McNemar `p=0.039`**, **-82.4% cost**, **2.7× faster**); `gpt-6-luna` (10 tasks): **`60% → 80% → 90%`** (**-74.6% cost**) | \$1.2239 |
| **Official `openai/human-eval` (`seed=42`, `n=10`, zero test leak)** | `Pi v1.11.0`: **`10/10` (17.3s)** · `Claude Code`: **`9/10` (44.7s)** · `Codex CLI`: **`8/10` (69.5s)** | — |
| **v1.2 Decision-Point Mining & Dual-Axis Eval (`tau2-bench`, `T-030`)** | Live 3-round Anchor Synthesis Loop built **6/6** `claim` instances (`v12_dp_benchmark.json`); both `deepseek-v4.1-flash` & `gpt-6-luna` scored `0/6` pass / `6/6` violation (`uncalibrated` honestly reported) | \$0.0201 |
| **v1.3 Double-Blind Calibration (`agenteval label-dp`, 10 real error cut points / 20 blind samples, `T-034`)** | Cross-family blind pre-screen (`16/20`, `κ=0.600`) + human adjudication (`4` rulings): `calibrated` (`calibration_n=16`, `ungradable=0`, `inconclusive=3`), **`κ=0.871`**, `P=1.000`, `R=0.900`, `RG=0.0% [0.0%, 0.0%]` (`valid_bootstrap_ratio=1.0`), `agenteval gate` **PASS** | \$0.00 *(offline cassette)* |
| **v1.4 Bounded Multi-Turn Read-Only Rollout (`--max-turns 3`, same 10 cut points, `T-038`)** | `3/10` probes advanced `2–3` turns (`6` Tier-1 historical hits + `7` `Gemini Neon (XHigh)` Tier-2 calls); `calibrated` (`calibration_n=14`, `pass=5`, `inconclusive=5`, `ungradable=0`), **`κ=0.8511`**, `P=1.0000`, `R=0.8889`, `RG=0.0% [0.0%, 0.0%]`, `agenteval gate` **PASS** | \$0.00 *(offline cassette)* |
| **v2.1 Public Family Retro Patch Loop (`unverified_completion_claim`, `T-052`)** | Deterministic offline strict-cassette replay: baseline `1/2` pass (`50.0%`, raw violation `0.5`) → patched `2/2` pass (`100.0%`, violation `0.0`), repaired `trace-retro-0001@step1`, **`CPS 0.00007280 → 0.00003640` (`ΔCPS -0.00003640 <= 0.001`)**, promotion gate **PASS**, atomic `target_generation 1` apply | \$0.00 *(offline fixture/cassette; 0 live tokens)* |
| **Real-World `SWE-rebench-openhands` (250 unique repos, 3 frames, `v2.2`)** | Mined **`136` decision points** (`50` + `35` + `26` + `25`; `hallucinated_tool_or_args` rejected `1/44`, `miss_rate = 0.000–0.125`); live **`gpt-6.1-terra`** eval (`135/136` gradable, **`0` `ReadTimeout`**, `78/78` fails were `avoided_violation_but_low_quality`); **85-row cross-family blind calibration** (`Gemini Flash` + `gpt-6-luna` `79/85=92.9%` + `Neon` 6/6 adjudication → `n=81`, honest `rejected_degenerate_judge / missing_class`); **live `RetroPatch` both directions**: §13.3 **`REJECT`** (`50%→60%` false jump, `0` flips, `ΔCPS +\$0.000329`) & §13.5 **`PASS`** (`8` real items: `pass 2→5`, **`3` true `fail→pass` flips**, **`CPS -60.0%`**) | \$1.62 *(mining)* + \$19.12 *(ref evals)* |

| Judge Calibration (Raw vs Hybrid) | Failure Attribution (`L1–L4`) |
|---|---|
| ![Calibration](docs/assets/view_2_calibration.png) | ![Attribution](docs/assets/view_3_attribution.png) |
| **Trajectory Dissector** | **Overview (Dark Mode)** |
| ![Trajectory](docs/assets/view_4_trajectory.png) | ![Overview Dark](docs/assets/view_1_overview_dark.png) |

---

<a id="architecture"></a>

## 5. 🏗️ Architecture

- **Single-Trunk Ingestion & Evaluation**: Passive OTel/Messages JSONL (`agenteval ingest`), zero-code-change multi-protocol recording proxy (`agenteval proxy`), and read-only local session export feed immutable `EvalBundle` / `TrajectoryIR v1.2.0` artifacts; decision-point mining, evaluation, calibration, and gates form the B-track workflow.
- **Immutable Data Separation**: Frozen raw facts (`TrajectoryIR v1.2.0`, `EvalBundle`) strictly separated from derived artifacts (`EvaluationResult`, `CostResult`, `AttributionResult`, `CalibrationResult`, `MetricsResult`, `DecisionPointBenchmark`, `DecisionPointEvaluation`).
- **Zero-Node Single-File UI**: Vue 3 + TypeScript precompiled via `vite-plugin-singlefile` into `src/agent_eval_workbench/_web_assets/report_template.html` — pure Python export with zero Node.js or CDN dependency.
- **Local-First & Zero-Bloat**: JSON/SQLite + in-process locks (no Redis, Docker, or message queue required).

---

<a id="mcp-and-skills"></a>

## 6. 🤖 MCP Server & Built-in Skills

- **`agenteval mcp`** (`stdio` FastMCP server): exposes **9 pure read-only diagnostic tools** (`get_metrics`, `get_calibration`, `list_failures`, `get_trace_slice`, `get_violations`, `get_state_diff`, `verify_citations`, `get_decision_point_report`, `validate_retro_patch`) + **2 Skill Prompts**. Never exposes dynamic code synthesis, write paths, live execution, or online mining. `validate_retro_patch` enforces Law 3/4/5 read-only without writing disk.
- **Controlled retrospective patch loop (`agenteval retro`)** — proposal separated from operator authority: `RetroPatch` is single-target and allowlisted; `agenteval retro preview|validate|verify|apply` locks `<registry>.lock`, binds sealed `issued_evidence` + strict full-request cassettes + `evaluated_model`-only CPS, recomputes the paired gate (coverage non-regression, cited fail→pass flip, `ΔCPS <= max_delta_cps`, zero-pass `unsolved` reject), and commits through `pending` journal → fsynced `0600` backup/temp hash check → live identity recheck → `os.replace` → parent-dir `fsync`. See `docs/EVALUATION_REPORT.md` §12 and `skills/agenteval-analyst/SKILL.md` Mode B for the reproducible deterministic public-family case (`scripts/run_v21_retro_e2e.py`).
- **`agenteval-run`** & **`agenteval-analyst`**: single-source-of-truth Markdown skills in `skills/` mirrored into `_skills/` inside the wheel (`agenteval skills path|install`), driving both CLI execution and citation-verified 4-layer RCA.

---

<a id="security-and-ci"></a>

## 7. 🔒 CI & Security Guardrails

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml): `lint-and-test` (`ruff`, `pytest`) + `ui-build-check` (`vue-tsc`, `vite build`) + `eval-regression-gate` (real offline candidate execution vs baseline + `GITHUB_STEP_SUMMARY`) + `pages` deploy.
- **Security Redlines**:
  - `SecretRedactor.redact_obj()` / `redact_deep()` runs *before* serializing embedded JSON strings, writing bundles/HTML/OTel, sending trace excerpts to LLMs, truncating exported local logs, or returning HTTP 422 / MCP errors;
  - `AnchorAstValidator` + `AnchorSubprocessRunner` enforce a closed AST allowlist, scrubbed env, empty `cwd`, no-network minimal `__builtins__`, POSIX `rlimit`, immediate process-group `killpg` on raw cap overflow (zero raw echo), and full-buffer redaction before truncation;
  - `agenteval mine` rejects same-inode / symlink overwrites and verifies `(st_dev, st_ino, mtime_ns, size, sha256)` source immutability; `agenteval view` enforces loopback-only binding.
