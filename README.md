# `agent-eval-workbench` (`agenteval`)

Framework-agnostic, local-first evaluation, calibration, FinOps, failure-attribution, and **trace-to-benchmark** workbench for tool-calling AI agents — built to answer five concrete engineering questions:

1. **Does this agent actually work?** (`pass@k` vs `pass^k` on stateful DB/env assertions & Milestone DAGs)
2. **Why did it fail?** (Guard-checked Stage 1 invariants, `First Faulty Step` locator, `Who&When` dual-subset benchmark, and counterfactual replay)
3. **Can we trust the judge?** (Layer 1 deterministic state gate + Layer 2 evidence-anchored LLM judge + Layer 3 Rogan-Gladen debiasing)
4. **How much does a truly solved task cost?** (Versioned mutually-exclusive token billing, `Cost-per-Solved`, wasted spend %, and prefix-cache hit rate)
5. **How do we turn passive deployment/coding logs (with no DB ground truth) into calibrated CI benchmarks?** (Zero-code-change `agenteval proxy` & read-only local session export → closed-AST sandboxed `agenteval mine` → dual-axis `agenteval eval-dp` with Rogan-Gladen debiasing → `agenteval gate`)

---

## Live Benchmark & Ablation Results (v1.0–v1.2)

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

| Overview (Light — OKLCH `seed-188`) | Judge Calibration (Raw vs Hybrid) |
|---|---|
| ![Overview](docs/assets/view_1_overview.png) | ![Calibration](docs/assets/view_2_calibration.png) |

---

## Architecture

- **Dual-Core**: Pluggable white-box `AgentHarness` (`ContextManager`, `PrefixStabilityGuard`, 3-tier `MemoryManager`, 5-stage `ToolMiddlewarePipeline` + `IdempotencyLedger`, `ConcurrentBudgetGuard`, `CircuitBreaker`, `StepCheckpoint`) + black-box `adapters/` (`reference`, `callable`, `langgraph`, `openai_agents`, `subprocess_stdio`, `subprocess_http`) + passive OTel/Messages JSONL ingestion & zero-code-change `agenteval proxy`.
- **Decision-Point Mining & Dual-Axis Calibration (v1.2)**:
  - **Catalog + Anchor Synthesis Loop (`agenteval mine`)**: 6 predefined behavior families (`Action` / `Failure` / `Claim`) + custom natural-language synthesis loop with corpus schema probing, Reviewer LLM audit, and fail-closed `MiningBudgetLedger` (100% reproducible via `--seed` and `--offline --cassette`).
  - **Closed Anchor Sandbox**: Closed AST allowlist (no `Import`/`ImportFrom`, no `_`-prefixed names/attrs, no indirect calls, no `while`/`lambda`) + isolated no-network process-group subprocess worker with minimal `__builtins__`, pre-bound `re`/`json`/`math`, and POSIX `rlimit`.
  - **Dual-Axis Continuation Eval (`agenteval eval-dp`)**: Decouples binary `violation_present` (evidence-anchored) from `0–5` `remediation_quality`, labels legitimate single-turn exploration as `inconclusive_single_turn`, and wires polarity-safe `RoganGladenCalibrator` + `compute_cohens_kappa` (`uncalibrated` honestly reported when human labels are absent).
  - **Read-Only Local Session Exporter**: `scripts/export_local_sessions.py` sanitizes local Claude Code & Codex JSONL logs (drops sidechains, compaction summaries, and thinking blocks; redacts secrets + PII before head/tail truncation) into gitignored `data/exports/`.
- **Data Separation**: Frozen raw execution facts (`TrajectoryIR v1.2.0`, `EvalBundle`) strictly decoupled from derived results (`EvaluationResult`, `CostResult`, `AttributionResult`, `CalibrationResult`, `MetricsResult`, `ReplayRun`, `DecisionPointBenchmark`, `DecisionPointEvaluation`).
- **Zero-Node Single-File UI**: Vue 3 + TypeScript compiled once via `vite-plugin-singlefile` into `src/agent_eval_workbench/_web_assets/report_template.html` — end users export self-contained `report.html` using pure Python with zero Node.js runtime or CDN requests.
- **Local-First & Zero-Bloat**: JSON/SQLite + in-process locks (no Redis, Docker, or message queue required).

---

## Quickstart

```bash
# Install editable with dev dependencies (Python 3.12+)
pip install --no-build-isolation -e ".[dev]"

# Verify CLI and run offline test suite (601 tests, zero API keys required)
agenteval --version
pytest -q

# Run the real offline CI regression gate pipeline
agenteval run --benchmark tau2 --adapter reference --model ci-reference \
  --domain retail --trials 3 --seed 42 --max-steps 30 \
  --cassette examples/ci_regression_cassette --offline \
  --out runs/ci_candidate.eval.json

agenteval gate runs/ci_candidate.eval.json \
  --baseline examples/ci_baseline.eval.json \
  --cassette examples/ci_regression_cassette --offline \
  --k 3 --min-pass-hat-k 0.60 --max-cost-per-solved 0.05 \
  --max-guardrail-violations 0 --markdown

# Export self-contained interactive report (zero Node.js required)
agenteval bundle runs/ci_candidate.eval.json --output report.html

# Launch loopback-only local viewer & annotation API (127.0.0.1)
agenteval view runs/ --port 8765 --no-browser
```

### CLI Subcommands & Exit Codes

`run` · `diff` · `replay` · `calibrate` · `bundle` · `view` · `gate` · `proxy` · `mine` · `eval-dp` · `mcp` · `skills`
Exit codes: `0` pass/ok · `1` regression / reject / threshold fail / `cassette_mismatch` / budget error · `2` CLI/config/schema/safety error · `3` unreachable gateway with no cache.

### Zero-Code-Change Proxy, MCP Diagnostic Server & Built-in Skills (v1.1–v1.2)

```bash
# 1. Record any OpenAI-compatible agent with zero code changes (placeholder key mode)
agenteval proxy --upstream https://api.openai.com/v1 --inject-key-env OPENAI_API_KEY \
  --max-budget-usd 1.00 --out runs/proxy.eval.json --html runs/proxy_report.html

# 2. Start read-only stdio MCP server (8 read-only tools + 1 gated replay facade + 2 skill prompts)
agenteval mcp --root-dir runs/

# 3. Inspect or install built-in skills (`agenteval-run`, `agenteval-analyst`)
agenteval skills path
agenteval skills install --target dir --dest ~/.claude/skills
```

- `agenteval-run`: chooses between `proxy`, active adapters, offline cassettes, passive ingestion, and `mine` / `eval-dp` / `gate`, with exact CLI flags and exit codes.
- `agenteval-analyst`: drives comparability checks, Pareto coding, 4-layer RCA (including scorer false negatives), `verify_citations`, dual-axis decision-point inspection (`get_decision_point_report`), and honest `replay_supported` vs `unverified_hypothesis` reporting.

### Passive-Trace Mining & Dual-Axis Decision-Point Evaluation (v1.2)

```bash
# 1. (Optional) Export & sanitize local Claude Code / Codex sessions into gitignored data/exports/
python scripts/export_local_sessions.py --source all --limit 20 --out-dir data/exports/local_sessions
agenteval run --benchmark custom --adapter passive_messages \
  --input data/exports/local_sessions/local_sessions.jsonl \
  --out data/exports/bundles/local_20.eval.json

# 2. Mine a decision-point benchmark (catalog family or natural-language --query)
agenteval mine --input examples/ci_baseline.eval.json \
  --behavior-id skipped_check_before_destructive \
  --out runs/dp_benchmark.json --k-min 5 --k-max 50 --seed 42 --max-budget-usd 0.20

# 3. Run cross-model single-turn continuation + dual-axis judge (+ optional --calibration-labels)
agenteval eval-dp --benchmark runs/dp_benchmark.json \
  --model deepseek/deepseek-v4.1-flash --judge-model google/gemini-3.8-flash \
  --out runs/dp_eval.json --seed 42 --max-budget-usd 0.25

# 4. Enforce dual-axis CI regression gate (uses Rogan-Gladen rate when calibrated, raw rate otherwise)
agenteval gate runs/dp_eval.json --max-violation-rate 0.20 --min-pass-rate 0.70 --markdown
```

### `pytest` Native Plugin

- `pytest` skips `@pytest.mark.agent_eval` and `@pytest.mark.agent_eval_live` by default.
- `pytest --agent-eval` runs deterministic offline cassette gates with a non-loopback network guard enabled.
- `pytest --agent-eval-live` explicitly opts into live LLM gateway tests.

---

## CI & Security Guardrails

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml): `lint-and-test` (`ruff`, `pytest`) + `ui-build-check` (`vue-tsc`, `vite build`) + `eval-regression-gate` (real offline candidate execution vs baseline + `GITHUB_STEP_SUMMARY`) + `pages` deploy (depends on both gate and UI checks).
- **Security**:
  - `SecretRedactor.redact_obj()` / `redact_deep()` runs *before* serializing embedded JSON strings, writing bundles/HTML/OTel, sending trace excerpts to LLMs, truncating exported logs, or returning HTTP 422 / MCP errors;
  - `AnchorAstValidator` + `AnchorSubprocessRunner` enforce a closed AST allowlist, scrubbed env, empty `cwd`, no-network minimal `__builtins__`, POSIX `rlimit`, immediate process-group `killpg` on raw output cap overflow (zero raw echo), and full-buffer redaction before truncation;
  - `agenteval mine` rejects same-inode / symlink overwrites and verifies `(st_dev, st_ino, mtime_ns, size, sha256)` source immutability; `agenteval mcp` never exposes dynamic code synthesis or online mining; `agenteval view` enforces loopback-only binding.
