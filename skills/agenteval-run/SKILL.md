---
name: agenteval-run
description: "Run framework-agnostic agent evaluations, zero-code-change recording proxy, judge calibration, diffs, CI gates, interactive HTML bundles, and counterfactual replay using the agenteval CLI."
---

# `agenteval-run` — How to Run Evaluations with `agenteval`

Use this skill when executing evaluations, capturing agent traffic, calibrating LLM judges, comparing runs, gating CI, or exporting reports. For diagnosing failures and attributing root causes, switch to `agenteval-analyst`.

## 1. Choose the Right Entry Mode

Pick the mode matching how much access you have to the target agent:

1. **Zero-code-change live recording (`agenteval proxy`)** — Best when you cannot modify the agent's code and it speaks an OpenAI-compatible API.
   - Records prompts, tool calls, SSE streaming (`TTFT`/`TPOT`/`usage`), and flushes `.eval.json` (atomic replace) + optional HTML (`write_text`).
   - Limitation: the proxy has **no database ground truth**, so recorded traces set `has_environment_state=False`, `has_step_checkpoints=False`, and `supports_replay=False`.
2. **Active sandbox / adapter run (`agenteval run`)** — Best for `tau2-bench` (`retail`, `airline`, `telecom`) or any agent wrapped via `harness`, `reference`, `callable`, `langgraph`, `openai_agents`, `stdio`, or `http`.
3. **Offline deterministic replay (`agenteval run --cassette PATH --offline`)** — Zero-token regression run against a recorded cassette; forbids network access.
4. **Offline log ingestion (`agenteval run --adapter passive_otel|passive_messages --input PATH`)** — Evaluate and attribute existing OpenTelemetry GenAI JSONL or standard Messages JSONL traces.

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

### B. Active Sandbox & Adapter Runs
```bash
# Built-in harness or reference agent on tau2-bench
agenteval run --domain retail,airline,telecom --adapter reference --trials 5 --out runs/ref.eval.json
agenteval run --domain retail --adapter harness --harness configs/harnesses/full_entity_compact.yaml --trials 5 --out runs/harness.eval.json

# External Python adapters (callable, langgraph, openai_agents)
agenteval run --domain retail --adapter langgraph --adapter-target my_pkg.agent:graph --trials 3 --out runs/lg.eval.json
agenteval run --domain retail --adapter openai_agents --adapter-target my_pkg.agent:agent --trials 3 --out runs/oa.eval.json

# Cross-language subprocess / HTTP adapters
agenteval run --domain retail --adapter stdio --adapter-cmd "node agent.js" --trials 3 --out runs/stdio.eval.json
agenteval run --domain retail --adapter http --adapter-url http://127.0.0.1:9000 --trials 3 --out runs/http.eval.json

# Offline cassette regression (zero network, zero tokens)
agenteval run --benchmark tau2 --adapter reference --model ci-reference \
  --domain retail --trials 3 --seed 42 --max-steps 30 \
  --cassette examples/ci_regression_cassette --offline --out runs/cand.eval.json
```

### C. Passive Trace Ingestion
```bash
agenteval run --adapter passive_otel --input traces.otel.jsonl --out runs/otel.eval.json
agenteval run --adapter passive_messages --input messages.jsonl --out runs/msg.eval.json
```

### D. Calibration, Diff, Gate, Report, Viewer, Replay
```bash
# Judge confusion matrix + Rogan-Gladen debiased pass rate & 95% CI
agenteval calibrate --dataset calibration.json --eval-bundle runs/ref.eval.json --bootstrap-samples 2000 --out runs/cal.json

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

# Single-step replay (requires snapshots inside bundle)
agenteval replay runs/ref.eval.json --trace-id TRACE_ID --from-step 3 \
  --mode counterfactual_replay --inject-hint "Verify order status before canceling." \
  --trials 1 --out runs/replay.json
```

### E. Decision-Point Mining, Evaluation, and Gate
```bash
# Mine a decision-point benchmark from 1+ .eval.json bundles (catalog hit or synthesis loop)
agenteval mine --input runs/ref.eval.json --input runs/cand.eval.json \
  --query "secret leak" --out runs/dp_bench.json \
  --k-min 5 --k-max 50 --max-rounds 3 --max-candidates 50 --max-budget-usd 0.50 \
  --seed 42 --strong-model strong-model --fast-model fast-model --reviewer-model reviewer-model \
  --cassette examples/ci_regression_cassette --offline
agenteval mine --input runs/ref.eval.json --behavior-id secret_leak \
  --out runs/dp_bench.json --offline --cassette examples/ci_regression_cassette

# Evaluate one-turn continuations (or bounded 2..5 turn read-only rollouts via --max-turns & --bundle)
agenteval eval-dp --benchmark runs/dp_bench.json --model eval-model --out runs/dp_eval.json \
  --judge-model judge-a --judge-model judge-b --calibration-labels runs/dp_labels.json \
  --seed 42 --max-budget-usd 0.50 --offline --cassette examples/ci_regression_cassette
agenteval eval-dp --benchmark runs/dp_bench.json --model eval-model --out runs/dp_eval_mt3.json \
  --max-turns 3 --bundle runs/ref.eval.json --judge-model judge-a --simulator-model sim-model \
  --seed 42 --max-budget-usd 0.50 --offline --cassette examples/ci_regression_cassette

# Double-blind calibration labeling (interactive y/n/s/q or --export-blind/--import-blind)
agenteval label-dp --benchmark runs/dp_bench.json --eval runs/dp_eval.json \
  --bundle runs/ref.eval.json --judge-model judge-a --limit 20 --seed 42 \
  --offline --cassette examples/ci_regression_cassette --out runs/dp_labels.json

# Decision-point gate branch (dual-axis thresholds; calibrated violation rate preferred)
agenteval gate runs/dp_eval.json --max-violation-rate 0.20 --min-pass-rate 0.60 \
  --max-inconclusive-rate 0.10 --max-ungradable-rate 0.10 --markdown

# v1.5 baseline registry, regression gate, PR comment, merge, and blind-mode viewer
agenteval baseline record runs/dp_eval.json --registry runs/reg.db --branch main --git-sha HEAD
agenteval gate runs/dp_eval.json --baseline-branch main --registry runs/reg.db \
  --max-dp-violation-regression 0.05 --pr-comment-out runs/pr_comment.md --markdown
agenteval gate runs/cand.eval.json --baseline runs/base.eval.json \
  --max-p95-latency-ms 5000 --pr-comment-out runs/pr_comment.md --markdown
agenteval label-dp --merge runs/labels_a.json --merge runs/labels_b.json --out runs/merged.json
agenteval view runs/ --host 127.0.0.1 --blind-queue runs/blind.json --blind-out runs/filled.json
```
- `proxy` supports OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and OpenAI `/v1/responses` (streaming and non-streaming). Full endpoint URLs pin a single protocol and return `400` on mismatch.
- `mine` exit codes: `0` benchmark built; `1` Reject outcome, budget exhaustion/`BudgetOvershootError`, or `cassette_mismatch`; `2` invalid arguments, path/symlink or same-inode overwrite/security guard; `3` gateway unavailable.
- `eval-dp` exit codes: `0` evaluation written; `1` `cassette_mismatch` or budget exhaustion/`BudgetOvershootError`; `2` invalid arguments/path/schema; `3` gateway unavailable.
- On `gate`, `decision_point_eval` input uses `--max-violation-rate` (calibrated `rogan_gladen_violation_rate` when `calibration_status=calibrated`, otherwise `raw_violation_rate`), `--min-pass-rate`, `--max-inconclusive-rate`, `--max-ungradable-rate`, and same-metric `--baseline` regression (`--max-dp-violation-regression`, default `0.05`); all satisfied exits `0`, any violation exits `1`, schema/path error exits `2`.

## 3. Exit Codes (`cli_common.py`)

| Exit Code | Meaning |
|---:|---|
| `0` | Success / `gate` passed / `diff` passed |
| `1` | `gate` failed, `diff --fail-on-regression` triggered, or `cassette_mismatch` |
| `2` | Invalid CLI arguments, schema/config error, missing file, or disallowed option |
| `3` | Online gateway unreachable or credentials missing |

## 4. MCP Note & Security Redlines

- To start the read-only diagnostic MCP server, run `agenteval mcp` (optionally `--root-dir DIR`). `--allow-live` and `--max-budget-usd` are **server startup flags**, never MCP tool arguments.
- **Never** print, read into prompts, log, hardcode, or commit `.env` contents, `OPENAI_API_KEY`, or `Bearer` tokens.
- Prefer `--inject-key-env` when running `agenteval proxy` so real credentials never enter the target agent process.
- Keep `runs/` and raw caches out of Git. Check `git status --short` before committing derived reports.
