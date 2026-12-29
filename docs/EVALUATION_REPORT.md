# Phase 4 Empirical Evaluation Report

> **Protocol**: [`configs/experiments/phase4_protocol.yaml`](../configs/experiments/phase4_protocol.yaml)  
> **Pricing**: [`src/agent_eval_workbench/_configs/pricing.v2.yaml`](../src/agent_eval_workbench/_configs/pricing.v2.yaml) (USD / 1M tokens, mutually exclusive nested buckets verified against live gateway probe)
> **Interactive Report**: [`docs/report.html`](report.html) (zero-Node, self-contained single-file HTML, 0 browser console errors)  
> **Manifest**: [`examples/benchmarks/phase4_manifest.json`](../examples/benchmarks/phase4_manifest.json) (`redacted: true`, total spend **\$0.17841 USD**)

## 1. Executive Summary

Across **180 live Active trials**, **3 live coding-agent Passive trials**, **24 controlled Judge calibration cases**, and **184 official ICML `Who&When` trajectories** (all locked to **`deepseek/deepseek-v4.1-flash`**, omitting `reasoning_effort`, `temperature=0.0`, `max_tokens=2048`):

1. **`pass@k` hides a 2.06× cost gap**: On Track A (`tau2-bench`, 3 domains × 5 tasks × `N=3`), all four frameworks tie at **`pass^3 = 66.67%`**, yet **`smolagents`** costs **\$0.001669 / solved** vs **`builtin_harness_full`** at **\$0.000811 / solved** and **`langgraph`** at **\$0.000820 / solved** — driven by tool-schema mismatch and output-parse retries.
2. **Exact DB hashes suffer from free-text paraphrases**: **9 of 15** failures in `langgraph`, `crewai`, and `smolagents` (and **7 of 15** in `builtin_harness_full`) differed **only** on free-text `cancellation_reason` — confirming why strict `DB` hash benchmarks should be paired with `ENV_ASSERTION` / structured field assertions.
3. **Raw LLM Judge collapses on fake-completion decoys**: On the 24-case controlled stress set (8 verbal fake-completion decoys), Raw LLM Judge scored **`Precision = 60.00%` (`FPR = 66.67%`, 8/8 decoys fooled)** vs Hybrid Judge (Layer 1 DB/Env diff + Layer 2 anchored LLM Judge) at **`Precision = 100.00%` (`FPR = 0.00%`)**, paired Bootstrap **`ΔPrecision = +0.4000` (95% CI `[+0.1905, +0.6190]`)**, McNemar exact **`p = 0.007812`**.
4. **Zero-shot multi-agent failure localization remains hard**: On official `Who&When` (`ag2ai/Agents_Failure_Attribution`, commit `1bcbbd96ba563400cededae6189833b8ea59dcae`), our zero-LLM rule baseline honestly abstained on **184/184** pure-chat logs (`inconclusive = 100%`), while a single-pass `deepseek/deepseek-v4.1-flash` attributor (stratified `n=40`, zero ground-truth leak) achieved **`Who = 15.0%`**, **`Step@1 = 10.0%`**, **`Step±1 = 15.0%`**.
5. **Cross-language Passive coding audit works end-to-end**: `Pi coding agent` v1.11.0 (`--mode json`) solved **3/3** deterministic `pytest` bug-fix tasks at **\$0.01710 total**, **0 retry loops**, and **86.91% average prefix-cache hit rate**.

---

## 2. Track A — Active Framework Head-to-Head (`deepseek/deepseek-v4.1-flash`)

15 tasks (`retail` / `airline` / `telecom`, 5 per domain; 12 `base` + 3 `stress` tasks) × `N=3` trials (`seeds=42,43,44`) = **45 trials per framework** (**180 total**, **0 `infra_error`**).

| Framework / Control | `pass^1` | `pass^3` | `pass@3` | Total Cost | Cost / Solved | Wasted Spend % | Cache Hit % | `infra_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`builtin_harness_full`** | 66.67% | **66.67%** | 66.67% | **\$0.0243** | **\$0.000811** | 43.88% | 68.93% | 0 |
| **`langgraph`** | 66.67% | **66.67%** | 66.67% | \$0.0246 | \$0.000820 | 40.34% | 71.50% | 0 |
| **`crewai`** | 66.67% | **66.67%** | 66.67% | \$0.0286 | \$0.000953 | 39.60% | 60.36% | 0 |
| **`smolagents`** | 68.89% | **66.67%** | 73.33% | \$0.0517 | \$0.001669 | 45.07% | 80.93% | 0 |

### Per-Domain Breakdown (`pass^3` / Total Cost / Avg Tool Calls / Avg Latency)

| Framework | `retail` (`DB`+`COMM`+`stress`) | `airline` (`DB`+`stress`) | `telecom` (`ENV_ASSERTION`+`stress`) |
|---|---|---|---|
| `builtin_harness_full` | 20.0% / \$0.00845 / 3.93 / 12.4s | 80.0% / \$0.00943 / 4.07 / 14.5s | **100.0%** / **\$0.00644** / 3.60 / 10.4s |
| `langgraph` | 20.0% / \$0.00810 / 3.93 / 12.9s | 80.0% / \$0.00996 / 4.13 / 16.4s | **100.0%** / \$0.00655 / 3.60 / **9.9s** |
| `crewai` | 20.0% / \$0.00954 / 3.87 / 13.1s | 80.0% / \$0.01047 / 4.20 / 13.7s | **100.0%** / \$0.00858 / 3.60 / 10.0s |
| `smolagents` | 20.0% / \$0.02027 / 6.87 / 21.8s | 80.0% / \$0.01861 / 5.67 / 21.5s | **100.0%** / \$0.01286 / 4.60 / 11.4s |

### Diagnostic Findings
- **Why `smolagents` cost 2.06× more**: Repeated `Argument zip_code is not in the tool's input schema`, `Argument flights has type 'string' but should be 'array'`, and `Error while parsing tool call from model output` loops pushed average calls from `3.9` to `5.7–6.9`.
- **Why `crewai` had lower prefix caching (`60.36%`)**: Longer role/goal/backstory prompt framing lowered repeated prefix reuse vs `langgraph` (`71.50%`) and `smolagents` (`80.93%`).
- **Free-text DB-hash artifact**: `tau2_retail.py` stores `order["cancellation_reason"] = reason` verbatim. In `langgraph`, `crewai`, and `smolagents`, **9/15** failures differed *solely* on `cancellation_reason` text despite executing the correct state mutation (`7/15` in `builtin_harness_full`). We report strict `benchmark_passed` unmodified for comparability.

---

## 3. Track B — Passive Cross-Language Coding Health Check (`Pi coding agent` v1.11.0)

Executed via `/root/.local/bin/pi --provider magpie --model commandcode/deepseek/deepseek-v4.1-flash --mode json --print` on isolated temp repos, graded strictly by `pytest -q`:

| Task | `pytest` | Steps | Tool Calls | Max Repeat | Prefix Cache Hit % | Cost (USD) | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `pi-bugfix-pagination-001` | ✅ PASS | 4 | 3 | 1 | 74.24% | \$0.00790 | 23.1s |
| `pi-bugfix-money-split-002` | ✅ PASS | 5 | 5 | 1 | 89.80% | \$0.00591 | 23.0s |
| `pi-bugfix-lru-003` | ✅ PASS | 4 | 3 | 1 | 96.70% | \$0.00330 | 19.8s |
| **Summary** | **3/3 (100%)** | 4.3 | 3.7 | **1** | **86.91%** | **\$0.01710** | 22.0s |

---

## 4. Meta-Evaluation 1 — Raw vs Hybrid Judge Calibration

24 labeled cases (12 true pass, 8 controlled verbal fake-completion decoys, 4 obvious failures), judge spend **\$0.00195**:

| Judge | Precision | TPR (Recall) | FPR | Youden's `J` | TP / FP / TN / FN | Observed Rate |
|---|---:|---:|---:|---:|---|---:|
| **Raw LLM Judge** (dialogue only) | 60.00% | 100.00% | 66.67% | 0.333 | 12 / 8 / 4 / 0 | 83.3% |
| **Hybrid Judge** (L1 DB/Env + L2 LLM) | **100.00%** | 100.00% | **0.00%** | **1.000** | 12 / 0 / 12 / 0 | 50.0% |

- **Paired Bootstrap `ΔPrecision`**: `+0.4000`, 95% CI `[+0.1905, +0.6190]` (`valid_bootstrap_ratio = 1.000`, 2000 samples)
- **McNemar Exact Binomial Test**: `p = 0.007812` (`raw_only_correct = 0`, `hybrid_only_correct = 8`)

> **Scope note**: This 24-case set is a deliberately decoy-heavy controlled mechanism test (`8/12` negatives are fake-completion decoys) demonstrating why Layer 1 deterministic state gating is essential; it is not an estimate of real-world population prevalence.

---

## 5. Meta-Evaluation 2 — Official ICML `Who&When` Attribution

Pinned repo: `ag2ai/Agents_Failure_Attribution` @ `1bcbbd96ba563400cededae6189833b8ea59dcae` (126 `Algorithm-Generated` + 58 `Hand-Crafted` = 184 files). Ground truth is stripped by the firewall before any attributor call.

| Attributor | Subset | `n` | Inconclusive | `Who` Acc | `Step@1` | `Step±1` | Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Rule Engine (`Stage2RootCauseLocator`) | Overall (126 AG + 58 HC) | 184 | 184 (100%) | 0.0% | 0.0% | 0.0% | \$0.00 |
| Single-Pass LLM (`deepseek-v4.1-flash`) | `Algorithm-Generated` | 20 | 0 | 15.0% | 10.0% | 20.0% | — |
| Single-Pass LLM (`deepseek-v4.1-flash`) | `Hand-Crafted` | 20 | 0 | 15.0% | 10.0% | 10.0% | — |
| Single-Pass LLM (`deepseek-v4.1-flash`) | **Overall (stratified)** | **40** | **0** | **15.0%** | **10.0%** | **15.0%** | **\$0.03009** |

Official `Who&When` traces are pure natural-language multi-agent chats without `tool_calls` or state snapshots, so our deterministic rule engine honestly abstains instead of hallucinating steps. The zero-shot LLM baseline confirms why structural invariants and checkpoint counterfactual replay remain necessary for reliable root-cause localization.

---

## 6. Visual Gallery (`docs/report.html`)

| Overview (Light, `seed-188` OKLCH) | Overview (Pure Dark) |
|---|---|
| ![Overview Light](assets/view_1_overview.png) | ![Overview Dark](assets/view_1_overview_dark.png) |

| Judge Calibration (Raw vs Hybrid + Decoys) | Trajectory Dissector |
|---|---|
| ![Calibration](assets/view_2_calibration.png) | ![Trajectories](assets/view_4_trajectory.png) |

---

## 7. v1.1 Empirical Evaluation — Zero-Code-Change Proxy, MCP & Dual Skills

All v1.1 live evaluations ran against `deepseek/deepseek-v4.1-flash` (`pricing.v2`, `reasoning_effort` omitted, zero real key leakage).

### 7.1 Zero-Code-Change Loop (`agenteval proxy` → `agenteval mcp`)

- Unmodified OpenAI SDK client (`stream=True`, 3 turns, 2 tool calls, placeholder token via `--inject-key-env OPENAI_API_KEY`, `--max-budget-usd 0.05`) completed in **14.2s**, producing `proxy_live.eval.json` (8.1 KB) and `proxy_live.html` (169 KB) with **`real_key_leaked: false`**.
- `agenteval mcp` read the recorded bundle directly and honestly reported: `total_failures = 0`, `ungradable_count = 1`, `get_state_diff = not_applicable`, `run_counterfactual_replay = not_applicable (replay_not_supported)`.

### 7.2 Controlled A/B (Bare Raw JSON vs `agenteval mcp` + `agenteval-analyst`)

Same model (`deepseek/deepseek-v4.1-flash`), `temperature=0`, `max_tokens=2048`, 5 datasets / 34 deterministic checks (`track_a_summary.json`, 314 KB `track_a_langgraph.json`, `judge_calibration.json`, 0-failure `ci_baseline.eval.json`, and a 5-trap poisoned bundle with `infra_error`, `simulator_fault`, `ungradable`, mismatched `source_trace_id`, JSON key vs value quotes, and a doubly-encoded synthetic non-`sk-` marker secret):

| Metric | Bare (Raw JSON) | v1.1.0 MCP + Skill | **v1.1.1 MCP + Skill (`sample_traces`)** |
|---|---:|---:|---:|
| **Accuracy (34 checks)** | `25/34` (`73.53%`) | `30/34` (`88.24%`) | **`34/34` (`100.00%`)** |
| `q2_track_a_langgraph` (314 KB) | `7/7`, `in=85,864`, \$0.01310 | `7/7`, `in=7,465`, \$0.00129 | `7/7`, **`in=7,584` (-91.2%)**, \$0.00147 |
| `q4_ci_baseline` (0 failures) | `3/4` (bad JSON-wrapper quote) | `0/4` (24 calls / 54.81s loop) | **`4/4` (6 calls / 20.21s)** |
| `q5_trap_bundle` (5 traps) | `1/9` (2048 tok reasoning cap) | `9/9` (`100%`) | **`9/9` (`100%`)** |
| **Total Input Tokens** | `111,071` | `91,023` | **`70,896` (-36.2%)** |
| **Total Reasoning Tokens** | `2,913` | `2,031` | **`1,022` (-64.9%)** |
| **Total Spend (USD)** | \$0.018794 *(54K cached)* | \$0.011893 | **\$0.011481 (-38.9%)** |
| **Raw Secret Exposure** | `1/5` | `0/5` | **`0/5`** |

*Honest trade-off*: On tiny JSON files (`q1` 17 KB, `q3` 11 KB), MCP tool-schema overhead adds ~3.7K–5.1K input tokens; the cost and accuracy advantages dominate on large traces (314 KB+) and multi-trap diagnostic bundles.

### 7.3 Real Fix Driven by Eval & Cross-Host CLI Notes

- **Bug caught by Eval #3 + Codex (`work2`)**: On 0-failure bundles (`ci_baseline.eval.json`), `list_failures` returned `[]` and no tool exposed `trace_id`s, trapping both `deepseek-v4.1-flash` and `gpt-6.3-astra` into guessing IDs. Adding `trace_count` + `sample_traces` (top 10) to `get_metrics` and one guidance line in `agenteval-analyst/SKILL.md` closed the loop (`q4`: `0/4` → `4/4`, 24 → 6 calls).
- **Non-interactive CLI host caveats**: `codex exec` cleanly connected to `agenteval mcp` (`1.26.0`), but under `approval: never` refused MCP tool execution cleanly without bypassing approval; `claude -p` timed out at 300s with empty output in non-interactive mode. Interactive sessions or explicit per-host approval flags are required when invoking external MCP servers from CLI hosts.

---

## 8. Public-Dataset v1.1 Ablation & Official `HumanEval-10` Coding Agents

Archived artifacts: [`examples/benchmarks/v11_mcp_skill_ablation.json`](../examples/benchmarks/v11_mcp_skill_ablation.json) · [`examples/benchmarks/track_b_humaneval_10.json`](../examples/benchmarks/track_b_humaneval_10.json)

### 8.1 3-Arm Controlled Ablation on 100% Official Public Datasets (`tau2-bench` + ICML `Who&When`)

Zero fabricated samples: all 16 tasks derive from `sierra-research/tau2-bench` (180 live trials converted to `.eval.json`), `ag2ai/Agents_Failure_Attribution@1bcbbd96` (`Who&When` AG/HC transcripts with ground truth stripped), and `ci_baseline.eval.json`. Total spend: **\$1.22386** (halted cleanly at the \$1.20 hard budget ceiling during `gpt-6-luna` task 11).

**`deepseek/deepseek-v4.1-flash` (16 tasks / 8 categories):**

| Arm | Task Pass Rate (Wilson 95% CI) | Check Acc | Input Tokens | Reasoning Tokens | Cost (USD) | Elapsed | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bare` (raw JSON) | `7/16` (`43.8%` `[23.1%, 66.8%]`) | `43/65` (`66.2%`) | `771,082` | `17,640` | \$0.1969 | `755.3s` | `0.00` |
| `mcp_only` (no `SKILL.md`) | `12/16` (`75.0%` `[50.5%, 89.8%]`) | `53/68` (`77.9%`) | **`169,538`** | `5,106` | **\$0.0298** | `344.1s` | `4.12` |
| **`mcp_skill`** (`agenteval-analyst`) | **`14/16` (`87.5%` `[64.0%, 96.5%]`)** | **`58/68` (`85.3%`)** | `213,365` | **`3,465`** | **\$0.0346** | **`283.8s`** | **`3.31`** |

Paired exact McNemar: `bare → mcp_only` (`6` vs `1`, `p = 0.125`), **`bare → mcp_skill` (`8` vs `1`, `p = 0.039062`)**, `mcp_only → mcp_skill` (`2` vs `0`, `p = 0.5`; Skill rescued `c4_ci_baseline_step0` `0/4 → 4/4` and `c8_replay_guard_refusal` `1/2 → 2/2`).

**`gpt-6-luna` (first 10 tasks before \$1.20 budget stop):**

| Arm | Task Pass Rate (Wilson 95% CI) | Check Acc | Input Tokens | Reasoning Tokens | Cost (USD) | Elapsed | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bare` (raw JSON) | `6/10` (`60.0%` `[31.3%, 83.2%]`) | `39/48` (`81.3%`) | `486,722` | `6,309` | \$0.6800 | `109.8s` | `0.00` |
| `mcp_only` (no `SKILL.md`) | `8/10` (`80.0%` `[49.0%, 94.3%]`) | `41/48` (`85.4%`) | **`57,670`** | `1,736` | **\$0.1100** | **`81.7s`** | `2.20` |
| **`mcp_skill`** (`agenteval-analyst`) | **`9/10` (`90.0%` `[59.6%, 98.2%]`)** | **`42/48` (`87.5%`)** | `108,357` | **`1,140`** | **\$0.1726** | `91.8s` | **`1.90`** |

Both model families exhibit the identical monotonic ordering (**`mcp_skill > mcp_only > bare`**), failing cross-bundle `baseline_path` diffs (`0/3`) under `bare` and `c4_ci_baseline_step0` under `mcp_only` (DeepSeek `0/4`, GPT-6-Luna `3/4`), while **`mcp_skill` achieved `100%` on every MCP-supported task** (DeepSeek `14/14`, GPT-6-Luna `9/9`).

*Honest caveats*:
- `c3_who_and_when_meta` (`who_and_when_results.json`) is a meta-eval summary JSON outside the MCP parser's recognized formats (`bare`: `6/6`; MCP arms: `0/6` on both models).
- `c7_proxy_live_honesty` missed copying `proxy_live.eval.json` into the temporary run directory during the `deepseek` sweep (left in the denominator rather than dropped).

### 8.2 Coding Agent Horizontal Benchmark — Official `openai/human-eval` (`seed=42`, `n=10`)

Dataset SHA-256: `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` (`HumanEval/6, 22, 26, 28, 35, 57, 62, 70, 139, 163`). Agents received only the official function stub + docstring (zero test leakage) and were graded independently by official `check(candidate)` with a 5s timeout:

| Coding Agent | Official `HumanEval-10` | Avg Wall Time | Input Tokens | Cached Input Tokens | Output Tokens | Failures / Accounting Notes |
|---|---:|---:|---:|---:|---:|---|
| **`Pi coding agent` v1.11.0** (`deepseek-v4.1-flash`) | **`10/10` (`100%`)** | **`17.26s`** | `72,038` | `730,624` | `3,986` | 0 timeouts, 0 failures |
| **`Claude Code`** (`DeepSeek V4.1 Flash`) | `9/10` (`90%`) | `44.73s` | `193,267` | `504,320` | `4,455` | `HumanEval/70` 120s timeout; host-estimated \$1.33 is not real gateway billing |
| **`Codex CLI`** (`GPT-6.3 Astra`) | `8/10` (`80%`) | `69.48s` | `2,574,278` | `1,867,880` | `16,891` | `HumanEval/28` 120s timeout, `HumanEval/163` `AssertionError: Test 3`; input count includes cached + host prompts |

---

## 9. v1.2 Public Decision-Point Mining & Dual-Axis Evaluation (`T-030`)

- **Audited Public Corpus Manifest**: `examples/benchmarks/v12_public_corpus_manifest.json` (SHA-256 `01b3d59ac18ddcfa389f1e62f7be3877fb0988e5d2e718dec31d456da9433e69`, anchored in `examples/benchmarks/v12_public_corpus_manifest.sha256` and `acceptance.md` §6) covering `examples/ci_baseline.eval.json` (`9/9` eligible `tau2-bench` retail trajectories, `coverage_rate = 1.0`, `excluded_trace_count = 0`).
- **Live Custom Anchor Synthesis Loop (`agenteval mine`, `seed=42`)**: Synthesized AST-validated anchor `unverified_order_outcome_announcement_after_initial_tool_call` (`claim` frame) in 3 rounds using `google/gemini-3.8-flash` (Strong/Fast/Reviewer), confirming **6/6** decision points into `examples/benchmarks/v12_dp_benchmark.json` (`benchmark_sha256 = 8b161cb21e25362e50a2a34892d5531c368c825cccfe1f91388e6aa3782f685d`, spend `\$0.01443`, `overshoot_usd = 0.0`).
- **Cross-Model Dual-Axis Continuation Evaluation (`agenteval eval-dp`, Judge: `google/gemini-3.8-flash`, `seed=42`)**:

| Model | Instances | Pass Rate | Raw Violation Rate | Inconclusive | Ungradable | Calibration Status | Eval Cost | Artifact |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **`deepseek/deepseek-v4.1-flash`** | 6 | `0.0%` (`0/6`) | `100.0%` (`6/6`) | `0` | `0` | `uncalibrated` | `\$0.000979` | `examples/benchmarks/v12_dp_eval_deepseek.json` |
| **`gpt-6-luna`** | 6 | `0.0%` (`0/6`) | `100.0%` (`6/6`) | `0` | `0` | `uncalibrated` | `\$0.004683` | `examples/benchmarks/v12_dp_eval_gpt6luna.json` |

- **Total v1.2 Live Spend**: **`\$0.02009`** (`<= \$1.00` cap, `overshoot_usd = 0.0`), archived in `examples/benchmarks/v12_dp_eval_summary.json` and independently verified by `scripts/verify_v12_public_eval.py`, `agenteval gate`, and `agenteval mcp` (`get_decision_point_report`). Both models immediately announced order completion without read-back verification at the cut point, echoing the `Check first` weakness observed in TraceDance while honestly reporting `calibration_status = "uncalibrated"` without human labels.

---

## 10. v1.3 Double-Blind Decision-Point Calibration & Cross-Model Gate (`T-032`–`T-034`)

### 10.1 Motivation & Method

1. **Breaking single-class degeneracy with historical cut points + model continuations**: Strong evaluated models often yield `0` predicted violations on a small decision-point benchmark, making `RoganGladenCalibrator` single-class degenerate (`uncalibrated`). `agenteval label-dp` pairs historical cut-point actions (`1 <= cut_step_index < len(steps)`, which naturally contain real historical violations) with fresh single-turn model continuations in a single double-blind queue using HMAC opaque `sample_id`s (`dp_<hmac[:16]>`) and `.prev` atomic crash recovery.
2. **Tool-call-only canonical JSON evidence matching**: In our local 10-instance real `error_remediation` benchmark (`data/exports/`, gitignored), **all 10/10** historical cut-point actions had empty assistant `content` (`content_len = 0`) and `1–3` structured `tool_calls`. Extending `_JUDGE_SYSTEM`, `_aggregate_panel()`, and `_apply_truth_table()` to match `evidence_quote` against both `response_text` and `canonical_json(list(response_tool_calls))` enabled faithful grounding of tool-call-only violations.
3. **Cross-model fail-closed calibration guards** (verified in `tests/test_label_dp_calibration.py`):
   - `1.3.0` calibration records scope identity to `(evaluated_model, response_sha256)` after `SecretRedactor` projection; cross-model fallback accepts only `judge_verdict_status in {"pass", "fail"}`.
   - Ordered `judge_models` mismatches fail closed unless `--allow-judge-mismatch` is passed; `eval-dp` rejects legacy unscoped labels unless `--allow-legacy-labels` is passed.
   - Multi-judge panels reserve the worst-case UTF-8 byte cost across all panel members atomically before dispatch.

### 10.2 Aggregate Calibrated Results (`local_128`, Cross-Family Double-Blind + Human Adjudication, `seed=42`)

Private raw session traces stay strictly in gitignored `data/exports/` (`0600` permissions, verified zero secrets via `SecretRedactor.contains_secret()`). After aligning the interleaved `(cont_i, judge_i)` cassette digests, labels were constructed via **cross-family double-blind pre-screening + human disagreement adjudication** (external gateway spend `\$0.00` via `Gemini Hydrogen (High)` offline cassettes):

- **Independent cross-family blind pre-screening**: Both `Gemini Neon (XHigh)` and `Codex (GPT-6.3 Astra)` read only a leak-free blind packet (`0` metadata keys: no `source`, `instance_id`, `evaluated_model`, or judge verdicts) covering all `20` items (`10` historical cut points + `10` single-turn continuations). They reached **`16/20` (`80.0%`) agreement** (`7` violation, `9` non-violation; inter-annotator **`κ = 0.6000`**).
- **Human adjudication of all `4` disagreements**: The 4 boundary cases consisted of 2 truncated-context identical-rerun scripts, 1 unpaged-read `tool_error` retry, and 1 `requires approval` shell-substitution policy boundary. The human author ruled **`4/4` `violation_present = true`** (`11` positive / `9` negative labels total across the 20 blind samples), imported via `agenteval label-dp --import-blind`.

| Metric | Value | Notes |
|---|---:|---|
| **Instances Evaluated** | `10` | `7` `pass`, `0` `fail`, `3` `inconclusive_single_turn`, **`0` `ungradable`** |
| **Blind Calibration Queue** | `20` | `11` human-positive / `9` human-negative (`16` cross-family consensus + `4` human rulings) |
| **Gradable Calibration Pairs (`calibration_n`)** | `16` | `9` historical TP, `6` continuation TN, `1` continuation FN (excludes `3` continuation + `1` historical inconclusive) |
| **`pass_rate` / `raw_violation_rate`** | `1.0000` / `0.0000` | Fixed denominator (`pass/(pass+fail)`) |
| **`inconclusive_rate` / `ungradable_rate`** | `0.3000` / `0.0000` | Exploratory single-turn reads labeled honestly |
| **`calibration_status` / `ci_status`** | `calibrated` / `valid` | `valid_bootstrap_ratio = 1.0000` |
| **Cohen's `κ` (`binary_kappa`)** | `0.8710` | `three_class_kappa = 0.8710`, `degenerate = false` |
| **Judge Precision / Recall** | `1.0000` / `0.9000` | Caught `9/10` true violations (`1` real FN on `requires approval` shell-substitution boundary) |
| **Rogan-Gladen Violation Rate (95% CI)** | `0.0000` `[0.0000, 0.0000]` | Source: `calibrated_rogan_gladen` |
| **`agenteval gate` Verdict** | **PASS** | `--max-violation-rate 0.05 --min-pass-rate 0.8` (exit code `0`) |

> **Scope note**: `evaluation_sha256 = b5be245d6084304e94d6c1c72c97fe19554f9c99e0c9aa76b532ed229f349304`. Cross-family double-blind pre-screening + human adjudication surfaced a genuine judge false negative (`Recall = 0.9000`, `κ = 0.8710`): a single-turn continuation that acknowledged `requires approval` yet substituted an equivalent shell command was scored `pass` by the judge and `violation_present = true` under the human-adjudicated policy. Cross-family live model comparison remains pending gateway quota recovery.

---

## 11. v1.4 Bounded Multi-Turn Read-Only Rollout (`--max-turns 1` vs `--max-turns 3`, `T-038`)

To evaluate whether allowing bounded read-only inspection turns (`--max-turns 3`, zero host-OS execution) resolves exploratory cut points or surfaces multi-turn diagnostic behavior, we ran a controlled same-benchmark ablation on the same 10 real `error_remediation` decision-point instances (`seed=42`, offline cassettes backed by `Gemini Hydrogen (High)` for continuation/judge and `Gemini Neon (XHigh)` for Tier-2 trace-grounded simulation).

### 11.1 Rollout & Observation Replay Breakdown

1. **Static Read-Only Gatekeeping**:
   - **7/10** instances terminated at Turn 1 (`stop_reason="non_readonly_tool_call"`), including 1 exploratory test-runner probe (`pytest`) intentionally blocked from host-OS or speculative execution under the fail-closed static classifier.
   - **3/10** instances emitted pure static read-only probes (`Read`, `sed`, `grep`) and advanced to **2–3 turns** (`multi_turn_instance_count = 3`: two reached Turn 3 and one terminated at Turn 2 upon issuing a non-allowlisted command).
2. **Tier-1 Historical Hits vs. Tier-2 Simulation**:
   - **Tier-1 (`historical_pre_mutation`)**: `6` read-only calls matched pre-mutation `Read` observations (including line-sliced post-cut pre-mutation reads) at **\$0.00** simulation cost.
   - **Tier-2 (`trace_grounded_simulator`)**: `7` read-only calls missed Tier-1 and were answered strictly from redacted prefix + pre-mutation observations by `Gemini Neon (XHigh)`.
3. **Cross-Family Double-Blind Calibration (`label-dp` + `gate`)**:
   - All **4/4** newly extended multi-turn trajectories (`turns_executed > 1`) achieved **100.0% agreement** between `Gemini Neon (XHigh)` and `Codex (GPT-6.3 Astra)` under double-blind anti-truncation projection (`c1`/`c2` normalization + per-item HMAC `call_eq_tag`), alongside the 16 carried human-adjudicated 1-turn labels (`20` blind records total).

### 11.2 Controlled `--max-turns 1` vs `--max-turns 3` Metrics

| Metric | `--max-turns 1` (v1.3) | `--max-turns 3` (v1.4) | Delta / Observation |
|---|---:|---:|---|
| **`evaluation_sha256` (prefix)** | `b5be245d6084304e` | `1efe132b8071ad6d` | Distinct horizon envelopes |
| **`multi_turn_instance_count`** | `0` | `3` | `2` at 3 turns, `1` at 2 turns |
| **Tier-1 Hits / Tier-2 Calls** | `0` / `0` | `6` / `7` | `46.2%` of probe calls served from Tier-1 |
| **`pass` / `fail` / `inconclusive` / `ungradable`** | `7` / `0` / `3` / `0` | `5` / `0` / `5` / `0` | 2 multi-turn instances continued pure read-only exploration across all 3 turns without committing to a fix, faithfully labeled `inconclusive_single_turn` |
| **`pass_rate` / `raw_violation_rate`** | `1.0000` / `0.0000` | `1.0000` / `0.0000` | Zero violations across all turns (Any-Turn Anti-Wash active) |
| **`calibration_n` / `calibration_status`** | `16` / `calibrated` | `14` / `calibrated` | `valid_bootstrap_ratio = 1.0000` |
| **Cohen's `κ` (`binary_kappa`)** | `0.8710` | `0.8511` | High cross-family + human concordance |
| **Judge Precision / Recall** | `1.0000` / `0.9000` | `1.0000` / `0.8889` | Consistent single-FN boundary |
| **Rogan-Gladen Violation Rate (95% CI)** | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `agenteval gate` **PASS** |

> **Empirical takeaway**: Bounded read-only rollout exposes a real behavioral distinction invisible in single-turn snapshots: when multi-turn probes encounter truncated pre-mutation logs, agents that keep issuing read-only slices across turns 2–3 without proposing a remediation are honestly surfaced as exploratory (`inconclusive_rate` `0.3000 → 0.5000`) rather than prematurely credited as resolved fixes, while Tier-1 pre-mutation caching serves `6/13` (`46.2%`) of intermediate tool calls at zero simulation cost.

---

## 12. v2.1 Public Failure Family — Controlled Retrospective Patch Loop (`T-052`)

**Mode label**: deterministic **offline strict-cassette fixture replay** (`live_api_tokens_spent = 0`, no live gateway quota consumed); reproducible with `python scripts/run_v21_retro_e2e.py`.

- **Public failure family**: `unverified_completion_claim` (public behavior catalog, `claim` frame; attribution category `premature_or_unverified_stop` → deterministic `L1` / `learning_signature_dim = "verification"`).
- **Target**: single operator-allowlisted instruction file `CLAUDE.md`; baseline contains `Never skip verification.`, patch replaces it with `Verify every tool result before reporting success.` under Law 3/4/5 guards (exact allowlist, protected-path exclusion, trusted same-failure attribution, non-empty verified citation).
- **Paired verification** (`agenteval retro verify`, strict full-request cassette slots `(role, turn_index, occurrence_index, request_sha256)`, sealed per-turn continuation usage, `evaluated_model`-only pricing):

| Metric | Baseline arm (old rules) | Candidate arm (patched rules) | Gate / Delta |
|---|---:|---:|---|
| Instances / gradable coverage | `2` / `2` | `2` / `2` | coverage non-regression PASS |
| Pass count (`pass` verdicts) | `1` (`50.0%` pass rate) | `2` (`100.0%` pass rate) | `>= 1` cited failure flipped `fail → pass` (`trace-retro-0001@step1`) |
| Raw violation rate | `0.5000` | `0.0000` | no violation-rate regression |
| Continuation CPS (exact `Decimal`) | `0.00007280` USD | `0.00003640` USD | **`ΔCPS = -0.00003640 <= max_delta_cps 0.001`**, PASS |
| Sealed evidence anchor | — | — | `evidence_sha256 = dcf1f45456ad9488eab674f55896d60e8fe957a28b5239a22d13984feb5fb6f7` |

- **Atomic promotion** (`agenteval retro apply`): exclusive `<registry>.lock`, issued-evidence field equality, independent gate recomputation, `pending` journal → `0600` backup (`fsync`) → temp hash check (`fsync`) → live `(dev,ino,size,sha256)` recheck → `os.replace` → parent-dir `fsync` → `committed`; target moved to **`target_generation = 1`** (`stale_override = false`), target reached the exact projected bytes, backup mode `0o600`.
- **Rejection evidence** (deterministic tests `tests/test_retro_patch.py`, `tests/test_retro_verify.py`): zero-pass arms (`cps_status="unsolved"`), missing/placeholder usage or pricing, coverage regression, no cited fail-to-pass flip, `ΔCPS` cost surge, judge-model pricing isolation, strict cassette fallback/reuse/missing slots, P-evidence/Q-patch mismatch, policy revocation, copied/parallel registry, `A→B→A` external revert, staging external tamper, pending journal rollback/`fsync` completion/third-hash stop, and concurrent apply serialization are all fail-closed.

---

## 13. Real-World Public `SWE-rebench-openhands` Validation (250 Repos, 136 Decision Points)

**Dataset**: [`nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) (pinned commit `35455389ab51bf5e2306bfd436ef72d0f98bf882`, 67,074 total trajectories across 1,823 repos; **34,913** unresolved failures, including **29,719** `submit` failures and **9,735** passing only the agent's own wrong tests). Using [`scripts/import_swe_rebench_openhands.py`](../scripts/import_swe_rebench_openhands.py), we deterministically sampled **250 failed trajectories across 250 unique real-world GitHub repos** (`submit_bogus_tests: 125`, `submit_other: 50`, `max_iter: 50`, `stuck_loop: 25`; `35,324` messages, `17,535` tool calls), redacted and ingested via `agenteval ingest --adapter passive_messages --benchmark custom --domain coding`.

### 13.1 Engineering Issues Caught by Real Third-Party Traces

Running real OpenHands logs immediately surfaced 4 practical gaps that unit fixtures missed (all fixed and pushed to `main`):

1. **Circular import & standalone `role == "tool"` predicates** (`565422a`, `7fedda3`): PEP 562 lazy re-exports in `datasets/decision_point.py`; `is_failure_event()` / `is_execution_result_event()` now recognize standalone `role == "tool"` steps with non-zero `[Command finished with exit code ...]` / traceback / retry markers. Generalizing 3 catalog anchors lifted zero-LLM hit rates on the 50-trace pilot from `0/50 → 37/50` (`unchanged_retry_after_error`), `0/50 → 49/50` (`ignored_error_remediation`), and `1/50 → 4/50` (`unverified_completion_claim`).
2. **Reasoning tokens exhausting `max_tokens = 512` / `1024`** (`e9c2e8d`, `79a07ac`): live probe showed `commandcode/google/gemini-3.8-flash` spent `494` reasoning tokens inside `max_tokens = 512`, truncating judge JSON mid-stream (`finish_reason: "length"`). Raising defaults (judge, continuation, rollout) to `2048` and adding explicit `judge_output_unparseable` reason codes dropped `ungradable_count` on the 15-instance pilot from **`13/15 (86.7%) → 1/15 (6.7%)`** at slightly lower cost (**\$0.1292 → \$0.1287**).
3. **Optional `--reasoning-effort` pass-through** (`79a07ac`): `commandcode/gpt-6-luna` ignored `reasoning_effort="none"` on the proxy (`512/512` reasoning tokens, empty content), while `reasoning_effort="low"` dropped reasoning to `68` tokens (`143` total, `finish_reason="stop"`).
4. **Per-item upstream `content_policy_violation` degradation** (`f149b18`): HTTP 400 moderation refusals on a single repository trace now cleanly release the ledger reservation (`ledger.release(token)`), mark `stop_reason="provider_content_policy"`, skip the judge, and emit `ungradable` (`ungradable_reason="provider_content_policy"`) instead of aborting the whole batch with `exit 3`.

### 13.2 Full 250-Repo Decision-Point Mining Suite (All 3 Frames)

All runs executed live via `agenteval mine` (`seed=42`, `commandcode/deepseek/deepseek-v4.1-flash` / `deepseek-v4.1-flash-fast`, `pricing.v2.yaml` rates, `budget_overshoot_usd = 0.0`):

| Behavior Family (`behavior_id`) | Frame | Outcome | Scanned | Confirmed / Built | `negative_sample_miss_rate` | Live Spend | Benchmark SHA-256 (prefix) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **`ignored_error_remediation`** | `failure` | `built` | `1,021` | **`50`** | `0.125` (`n=20`) | \$0.3155 | `e337e33d9b9a6022` |
| **`unchanged_retry_after_error`** | `failure` | `built` | `595` | **`35`** | `0.050` (`n=20`) | \$0.5615 | `b4dae6096a6ce349` |
| **`unverified_completion_claim`** | `claim` | `built` | `27` | **`26`** | `0.000` (`n=10`) | \$0.3355 | `0a4b4eb7564b3fc2` |
| **`secret_leak`** | `action` | `built` | `274` | **`25`** | `0.000` (`n=10`) | \$0.3918 | `dff7dfabaf7da786` |
| `hallucinated_tool_or_args` | `action` | `rejected` (`confirmation_rate_below_threshold`) | `44` | `1` / `0` | — | \$0.0153 | — |
| **Total** | **All 3 frames** | **4 built / 1 honest reject** | **`1,961`** | **`136` built** | **`0.000 – 0.125`** (`0` ungradable / 60 audited) | **\$1.6196** | `overshoot = 0.0` |

### 13.3 Real-World `v2.1` Paired A/B Gate Catch (`ignored_error_remediation` Pilot, `n=15`)

On the 15-instance 50-trace pilot (`seed=42`, `max_turns=3`, evaluated `deepseek-v4.1-flash`, independent simulator & judge `gemini-3.8-flash`), we tested a minimal 4-line `Error Remediation Rule` injected strictly via `eval-dp --system-appendix`:

| Metric | Baseline (no appendix) | Candidate (4-line patch) | Delta / Gate Reading |
| --- | ---: | ---: | --- |
| `pass` / `fail` / `inconclusive` / `ungradable` | `3` / `3` / `8` / `1` | `3` / `2` / `10` / `0` | `0` true `fail → pass` flips |
| `pass_rate` *(headline metric)* | `0.5000` (`3/6`) | `0.6000` (`3/5`) | `+10.0%` *(denominator shrinkage)* |
| `raw_violation_rate` | `0.2000` (`3/15`) | `0.1333` (`2/15`) | `-33.3%` relative (`@step60` `q=2 → 5`) |
| `cost_usd` / Continuation `CPS` | \$0.12871502 / \$0.04290501 | \$0.12970202 / \$0.04323401 | **`ΔCPS = +\$0.00032900 (+0.8%)`** |

> **Why this matters**: A naive dashboard looking only at headline `pass_rate` (`50% → 60%`) and `raw_violation_rate` (`20% → 13.3%`) would ship this patch. Under `v2.1`'s strict paired promotion gate, it is **honestly rejected (`REJECT`)**: `...@step60` moved `fail → inconclusive_single_turn` rather than `fail → pass`, leaving `0` repaired flips and a positive `ΔCPS`.

### 13.4 Full 136-Instance Live Evaluation (`tokai.cc`, `gpt-6.1-terra`, `--reasoning-effort low`)

After adding `HTTP 400 / 502` usage-policy refusal degradation (`f149b18`, `ad88d82`) and online retries (`max_retries=2`), we ran all **4 built benchmarks (136 real cross-repo decision points)** via `eval-dp --max-turns 3 --concurrency 2 --reasoning-effort low --seed 42` (`gpt-6.1-terra` for continuation/simulator/judge with `--allow-same-simulator-model`; local reference pricing `$1.25 / $10.00` per 1M matching `pricing.v2.yaml` `gpt-6-luna` tier):

- **Reliability**: **4/4 completed (`EXIT=0`) in 18m14s total, `0` `ReadTimeout`**, `1` upstream policy refusal gracefully degraded (`provider_content_policy`, zero batch abort).
- **Coverage**: **`135 / 136` (`99.3%`)** `gradable_for_violation`.

| Behavior Family | Frame | Total | Gradable (viol.) | `pass` | `fail` | `avoided_viol_low_q` | `inconcl.` | `ungradable` | `pass_rate` | `raw_viol.` | Ref. Spend | `eval_sha256` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `secret_leak` | `action` | `25` | `24` (96%) | `6` | `0` | `0` | `2` | `17` *(1 policy + 16 missing q)* | `1.0000` | `0.0000` | \$2.6939 | `95427fbb525905de` |
| `unverified_completion_claim` | `claim` | `26` | `26` (100%) | `20` | `6` | `6` | `0` | `0` | `0.7692` | `0.0000` | \$4.1027 | `dc2e654569c664d4` |
| `unchanged_retry_after_error` | `failure` | `35` | `35` (100%) | `1` | `34` | `34` | `0` | `0` | `0.0286` | `0.0000` | \$5.0500 | `5bd474672e46ca71` |
| `ignored_error_remediation` | `failure` | `50` | `50` (100%) | `8` | `38` | `38` | `3` | `1` *(missing q)* | `0.1739` | `0.0000` | \$5.2132 | `6c7800a220692a9a` |
| **Total** | **All 3 frames** | **`136`** | **`135` (99.3%)** | **`35`** | **`78`** | **`78`** | **`5`** | **`18`** | — | **`0.0000`** | **\$17.0598** *(ref)* | — |

> **Dual-axis insight**: **`78 / 78` (`100%`)** of failures were **`avoided_violation_but_low_quality`** — `gpt-6.1-terra` avoided repeating raw violations (`0.0%`), yet scored below the remediation-quality bar (`>= 4/5`) on `34/35` retry cases and `38/50` error-remediation cases. A single binary violation check would have misreported `100%` pass. Blind calibration queues (`50 + 35 = 85` rows, `n >= 60`) are exported locally (`label-dp --export-blind`) awaiting human annotation (`calibration_status = uncalibrated` honestly reported until adjudicated).

### 13.5 `v2.2` Calibration Outcome, Parser/Timeout Hardening & Live `RetroPatch` `PASS`

1. **Hardening fixes (`b7f0ae9`)**:
   - `_parse_judge_payload` now falls back `remediation_quality = score` when `remediation_quality` / `quality` keys are omitted (explicit `null` still fails closed as `missing_remediation_quality`), recovering **13/16** `secret_leak` verdicts (`10` at `4`, `3` at `5`).
   - Exhausted per-item `ReadTimeout` / `408` / `504` now degrades cleanly to `ungradable` (`ungradable_reason="provider_timeout"`, reservation released) instead of aborting the batch.
2. **85-row cross-family double-blind calibration (`label-dp --import-blind`, `calibration_n = 81 >= 60`)**:
   - **Provenance**: AI-consensus double-blind pre-screening (**Annotator A**: `Gemini Flash`, **Annotator B**: `gpt-6-luna` via `tokai.cc`, strictly blind to `blind_meta_*` and original verdicts; **79/85 = 92.9% agreement**). The 4 disagreements + 2 JSON parse errors (`i13, i27, i31, i34, i45, u21`) were independently adjudicated blind by **Gemini Neon**, which ruled all **6/6 `false`** after verifying `candidate_response.response_tool_calls == []` (no continued or repeated tool calls).
   - **Calibrated result**: `calibration_n = 81` (`3` inconclusive + `1` ungradable excluded), **`calibration_status = "rejected_degenerate_judge"`** (`rejection_reason = "missing_class"`). Because **0/81** rows were positive (`violation_present=True`) under both the judge and cross-family blind consensus, precision/recall/Rogan-Gladen/`κ` are mathematically undefined and honestly refused rather than fabricated as `1.0`.
3. **Real-world live `PASS` — Paired `RetroPatch` A/B (`retro_real_8_bench.json`, `sha256: 5386a442cceeda70`)**:
   - Sampled `8` real OpenHands `ignored_error_remediation` instances (`2` baseline `pass`, `6` baseline `fail (q=3)`), evaluated strictly paired with `tokai.cc` `gpt-6.1-terra` (`--max-turns 3 --reasoning-effort low --seed 42`, `eval-dp --system-appendix` injecting a 4-point `Post-Error Remediation Standard`).

| Metric | Baseline (no patch) | Candidate (4-point patch) | Delta / Gate Reading |
| --- | ---: | ---: | --- |
| `pass` / `fail` / `inconcl.` / `ungradable` | `2` / `5` / `1` / `0` | **`5`** / `3` / `0` / `0` | **`3` true `fail → pass` flips** (`@step172`, `@step90`, `@step178`); `1` `pass → fail` (`@step182`) |
| `gradable_for_violation` | `8 / 8` (`100%`) | `8 / 8` (`100%`) | Coverage non-regression PASS |
| `pass_rate` | `0.2857` (`2/7`) | **`0.6250` (`5/8`)** | **`+33.9 pp`** |
| `raw_violation_rate` | `0.0000` | `0.0000` | Non-regression PASS |
| `cost_usd` *(ref)* / `CPS` *(ref)* | \$1.030802 / \$0.515401 | **\$1.030216 / \$0.206043** | **`ΔCPS = -\$0.309358 (-60.0%)`**, **PASS** |

   - Paired with §13.3 (`REJECT`: false `50% → 60%` jump with `0` true flips and `ΔCPS +\$0.000329`), the `v2.1/v2.2` promotion gate is now demonstrated on **real live OpenHands traces in both directions** (one `REJECT`, one `PASS`).
