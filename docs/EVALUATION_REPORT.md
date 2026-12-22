# Phase 4 Empirical Evaluation Report

> **Protocol**: [`configs/experiments/phase4_protocol.yaml`](../configs/experiments/phase4_protocol.yaml)  
> **Pricing**: [`configs/pricing.v2.yaml`](../configs/pricing.v2.yaml) (USD / 1M tokens, mutually exclusive nested buckets verified against live gateway probe)  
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
