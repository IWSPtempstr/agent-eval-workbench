---
name: agenteval-run
description: "Run framework-agnostic passive trace ingestion, zero-code-change recording proxy, decision-point mining, labeling, calibration, diffs, CI gates, and interactive HTML bundles using the agenteval CLI."
---

# `agenteval-run` — How to Run Evaluations with `agenteval`

Use this skill when capturing agent traffic, ingesting passive traces, mining or evaluating decision points, labeling calibration samples, comparing runs, gating CI, or exporting reports. For diagnosing failures and attributing root causes, switch to `agenteval-analyst`.

## 1. Choose the Right Entry Mode

1. **Zero-code-change live recording (`agenteval proxy`)** — Best when you cannot modify the agent and it speaks an OpenAI-compatible, Anthropic Messages, or OpenAI Responses API.
   - Records prompts, tool calls, SSE streaming (`TTFT`/`TPOT`/`usage`), and flushes `.eval.json` (atomic replace) + optional HTML.
   - Limitation: the proxy has **no database ground truth**, so recorded traces set `has_environment_state=False`, `has_step_checkpoints=False`, and `supports_replay=False`.
2. **Passive log ingestion (`agenteval ingest`)** — Convert existing OpenTelemetry GenAI JSONL or standard Messages JSONL into redacted `.eval.json` bundles.
3. **Decision-point workflow (`agenteval mine` → `agenteval eval-dp` → `agenteval label-dp` → `agenteval gate`)** — Mine behavior benchmarks from passive traces, evaluate bounded read-only continuations, double-blind label calibration data, and gate regressions offline.

## 2. Exact CLI Workflows

### A. Zero-Code-Change Recording Proxy
```bash
# Preferred: host injects real key; agent only sees a safe placeholder token
agenteval proxy \
  --upstream https://api.openai.com/v1 \
  --inject-key-env OPENAI_API_KEY \
  --max-budget-usd 1.00 \
  --out runs/proxy.eval.json \
  --html runs/proxy_report.html
```
Point the target agent's `OPENAI_BASE_URL` to `http://127.0.0.1:8787/v1` and pass the printed placeholder token as its API key.
- Budget check runs **before the next request** using known cumulative spend (missing price or usage counts as `0`, so the first request may cross the ceiling); exceeding the ceiling returns HTTP `429`.
- Omit `--keep-reasoning-effort` unless you confirmed the upstream model accepts `reasoning_effort`.
- Endpoints: OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and OpenAI `/v1/responses` (streaming and non-streaming); full endpoint URLs pin a single protocol and return `400` on mismatch.

### B. Passive Trace Ingestion (Offline)
```bash
agenteval ingest --adapter passive_otel --input traces.otel.jsonl \
  --benchmark custom --domain retail --seed 42 --out runs/otel.eval.json
agenteval ingest --adapter passive_messages --input messages.jsonl \
  --out runs/msg.eval.json

# Record a cassette bundle, then replay deterministically offline (zero network, zero tokens)
agenteval ingest --adapter passive_messages --input messages.jsonl \
  --cassette runs/ingest_cassette --out runs/recorded.eval.json
agenteval ingest --adapter passive_messages --input messages.jsonl \
  --cassette runs/ingest_cassette --offline --out runs/replayed.eval.json
```

### C. Diff, Gate, Report, Viewer, Skills
```bash
# Compare baseline vs candidate (exit 1 on regression ONLY with --fail-on-regression)
agenteval diff runs/base.eval.json runs/cand.eval.json --mode model-compare --k 3 --fail-on-regression
# Modes: model-compare | adapter-compare | harness-ablation

# CI gate (verdict exit code 0 = pass, 1 = fail)
agenteval gate runs/cand.eval.json --baseline runs/base.eval.json --k 3 \
  --min-pass-hat-k 0.60 --max-cost-per-solved 0.05 --max-guardrail-violations 0 --markdown

# Zero-Node single-file interactive HTML report
agenteval bundle runs/base.eval.json runs/cand.eval.json --calibration runs/cal.json --output report.html --title "Eval Report"

# Local 127.0.0.1 trajectory viewer & human annotation UI
agenteval view runs/ --port 8765 --annotations-out runs/annotations.jsonl --no-browser

# Inspect and install built-in skills safely
agenteval skills path
agenteval skills install --target dir --dest ./installed_skills
```

### D. Decision-Point Mining, Evaluation, and Gate
```bash
# Mine a decision-point benchmark from 1+ .eval.json bundles (catalog hit or synthesis loop)
agenteval mine --input runs/ref.eval.json --input runs/cand.eval.json \
  --query "secret leak" --out runs/dp_bench.json \
  --k-min 5 --k-max 50 --max-rounds 3 --max-candidates 50 --max-budget-usd 0.50 \
  --seed 42 --strong-model strong-model --fast-model fast-model --reviewer-model reviewer-model \
  --cassette examples/ci_regression_cassette --offline --audit-negatives 5
agenteval mine --input runs/ref.eval.json --behavior-id secret_leak \
  --out runs/dp_bench.json --offline --cassette examples/ci_regression_cassette

# Evaluate one-turn continuations (or bounded 2..5 turn read-only rollouts via --max-turns & --bundle)
agenteval eval-dp --benchmark runs/dp_bench.json --model eval-model --out runs/dp_eval.json \
  --judge-model judge-a --judge-model judge-b --calibration-labels runs/dp_labels.json \
  --seed 42 --max-budget-usd 0.50 --concurrency 4 \
  --offline --cassette examples/ci_regression_cassette
agenteval eval-dp --benchmark runs/dp_bench.json --model eval-model --out runs/dp_eval_mt3.json \
  --max-turns 3 --bundle runs/ref.eval.json --judge-model judge-a --simulator-model sim-model \
  --seed 42 --max-budget-usd 0.50 --concurrency 4 \
  --offline --cassette examples/ci_regression_cassette

# Double-blind calibration labeling (interactive y/n/s/q or --export-blind/--import-blind)
agenteval label-dp --benchmark runs/dp_bench.json --eval runs/dp_eval.json \
  --bundle runs/ref.eval.json --judge-model judge-a --limit 20 --seed 42 \
  --offline --cassette examples/ci_regression_cassette --out runs/dp_labels.json

# Decision-point gate branch (dual-axis thresholds; calibrated violation rate preferred)
agenteval gate runs/dp_eval.json --max-violation-rate 0.20 --min-pass-rate 0.60 \
  --max-inconclusive-rate 0.10 --max-ungradable-rate 0.10 --markdown

# Baseline registry, regression gate, PR comment, merge, and blind-mode viewer
agenteval baseline record runs/dp_eval.json --registry runs/reg.db --branch main --git-sha HEAD
agenteval gate runs/dp_eval.json --baseline-branch main --registry runs/reg.db \
  --max-dp-violation-regression 0.05 --pr-comment-out runs/pr_comment.md --markdown
agenteval gate runs/cand.eval.json --baseline runs/base.eval.json \
  --max-p95-latency-ms 5000 --pr-comment-out runs/pr_comment.md --markdown
agenteval label-dp --merge runs/labels_a.json --merge runs/labels_b.json --out runs/merged.json
agenteval view runs/ --host 127.0.0.1 --blind-queue runs/blind.json --blind-out runs/filled.json
```
- `mine --audit-negatives N` deterministically samples up to `N` anchor-negative complete traces (excluding `k_max`-truncated unaudited traces) and reports `negative_sample_miss_rate` plus `audited_negative_ungradable_count`; `N=0` leaves `MiningReport` output unchanged.
- `mine` exit codes: `0` benchmark built; `1` Reject outcome, budget exhaustion/`BudgetOvershootError`, or `cassette_mismatch`; `2` invalid arguments, path/symlink or same-inode overwrite/security guard; `3` gateway unavailable.
- `eval-dp --concurrency 1..16` overlaps workers online under the shared fail-closed budget; offline cassette replay auto-serializes so output bytes and `evaluation_sha256` match `--concurrency 1`. `eval-dp` exit codes: `0` evaluation written; `1` `cassette_mismatch` or budget exhaustion/`BudgetOvershootError`; `2` invalid arguments/path/schema; `3` gateway unavailable.
- On `gate`, `decision_point_eval` input uses `--max-violation-rate` (calibrated `rogan_gladen_violation_rate` when `calibration_status=calibrated`, otherwise `raw_violation_rate`), `--min-pass-rate`, `--max-inconclusive-rate`, `--max-ungradable-rate`, and same-metric `--baseline` regression (`--max-dp-violation-regression`, default `0.05`); all satisfied exits `0`, any violation exits `1`, schema/path error exits `2`.

## 3. Exit Codes (`cli/common.py`)

| Exit Code | Meaning |
|---:|---|
| `0` | Success / `gate` passed / `diff` passed |
| `1` | `gate` failed, `diff --fail-on-regression` triggered, or `cassette_mismatch` |
| `2` | Invalid CLI arguments, schema/config error, missing file, or disallowed option |
| `3` | Online gateway unreachable or credentials missing |

## 4. MCP Note & Security Redlines

- To start the 8-tool pure read-only diagnostic MCP server, run `agenteval mcp` (optionally `--root-dir DIR`). No live execution or budget arguments are exposed.
- **Never** print, read into prompts, log, hardcode, or commit `.env` contents, `OPENAI_API_KEY`, or `Bearer` tokens.
- Prefer `--inject-key-env` when running `agenteval proxy` so real credentials never enter the target agent process.
- Keep `runs/` and raw caches out of Git. Check `git status --short` before committing derived reports.
