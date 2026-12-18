# Agent Eval & Attribution Workbench (`agent-eval-workbench`)

Framework-agnostic evaluation, calibrated adjudication, root-cause failure attribution, counterfactual single-step replay, and FinOps cost accounting for multi-turn tool-calling agents.

## Status (Phase 0 — SDD Specification & Package Skeleton)

This repository follows Spec-Driven Development (SDD). Authoritative specifications live in `docs/specs/agent-eval-workbench/`:

- `docs/specs/agent-eval-workbench/proposal.md` — Problem statement, open-source ecosystem positioning, scope, security redlines, and verifiable BDD acceptance criteria.
- `docs/specs/agent-eval-workbench/design.md` — Canonical Trajectory IR v1.0 JSON Schema, hook-based chaos injection, Milestone Subgoal DAG formulas, 3-layer hybrid adjudication + Rogan-Gladen statistical calibration, `pass@k` / `pass^k` & `Cost-per-Success` FinOps equations, guard-checked failure attribution (`AgentRx` $\leftrightarrow$ `MAST` 3×14 crosswalk), CLI contracts, and OKLCH high-density single-file report design system.
- `docs/specs/agent-eval-workbench/tasks.md` — Phased atomic engineering backlog (`T-001` through `T-016`).
- `docs/specs/agent-eval-workbench/acceptance.md` — Deterministic vs. empirical verification ledger.

## Open-Source Lineage & Methodological Foundations

`agent-eval-workbench` unifies and extends proven patterns from seven open-source benchmarks and evaluation frameworks:

- **[`sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench) & `tau2-bench`**: Unbiased combinatorial reliability estimator `pass^k = math.comb(c, k) / math.comb(n, k)` and outcome-based world-state verification via reference action replay (`get_data_hash()`), extended here with structured row/field `terminal_state_diff`, physical `simulator_cost` ledger isolation, and per-step snapshot counterfactual replay.
- **[`langchain-ai/agentevals`](https://github.com/langchain-ai/agentevals)**: Deterministic trajectory matching modes (`strict`, `unordered`, `subset`, `superset`) and `tool_args_match_mode`, algebraically generalized via **Milestone Subgoal DAGs** (`MilestoneDAG.from_reference_trajectory()`) to express partial-order business prerequisites, continuous `[0, 1]` progress scores, and decoupled efficiency scores.
- **[`strands-agents/evals`](https://github.com/strands-agents/evals)**: Non-invasive lifecycle chaos hooks (`BeforeToolCall` / `AfterToolCall` fault injection for timeouts, HTTP 503, 429 rate limits, and payload corruption) seeded via `HMAC-SHA256`, paired with `fault_recovery_rate` and honest failure disclosure scoring.
- **[`microsoft/AgentRx`](https://github.com/microsoft/AgentRx) & [`multi-agent-systems-failure-taxonomy/MAST`](https://github.com/multi-agent-systems-failure-taxonomy/MAST)**: Guard-checked step-by-step constraint evaluation ($C_G$ global constraints + $C_{D_k}$ dynamic prefix constraints $\to$ auditable `ValidationLog`) that filters out self-recovered hiccups to pinpoint the earliest unrecoverable **Critical / First Faulty Step**, with a bidirectional crosswalk between AgentRx's 9 categories and UC Berkeley MAST's 3 categories × 14 failure modes (`1.1`–`3.3`).
- **[`ag2ai/Agents_Failure_Attribution`](https://github.com/ag2ai/Agents_Failure_Attribution) (ICML 2025 `Who&When`)**: Ground-truth step-level (`mistake_step`) and agent-level (`mistake_agent`) attribution benchmarking across both `Algorithm-Generated` (126 traces) and `Hand-Crafted` (58 traces) multi-agent subsets (`Step@1`, `Step@3`, `Step±1`, and `Who` accuracy).
- **[`aws-samples/sample-agent-cost-bench`](https://github.com/aws-samples/sample-agent-cost-bench)**: Production FinOps focus on **`Cost-per-Success`** (`Amortized Cost-per-Solved-Task`), `Cost-per-Run`, `Wasted Spend %`, and P50/P95 latency across both `model-compare` and `adapter-compare` Pareto frontiers, enhanced with Rogan-Gladen prevalence debiasing and 4-tier token pricing (`input`, `cached_input`, `output`, `reasoning`).

## Development Quickstart

```bash
python -m pip install --no-build-isolation --no-deps -e .
ruff check .
pytest -q
agenteval --version
```
