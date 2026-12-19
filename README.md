# Agent Eval & Attribution Workbench (`agent-eval-workbench`)

Framework-agnostic evaluation, calibrated adjudication, root-cause failure attribution, counterfactual single-step replay, and FinOps cost accounting for multi-turn tool-calling agents.

## Status (Phase 0.6 — Protocol Frozen, Pending Approval for Phase 1A)

This repository follows Spec-Driven Development (SDD). Authoritative specifications live in `docs/specs/agent-eval-workbench/`:

- `docs/specs/agent-eval-workbench/proposal.md` — Problem statement, open-source ecosystem positioning, scope, security redlines, and verifiable BDD acceptance criteria.
- `docs/specs/agent-eval-workbench/design.md` — Frozen `TrajectoryIR v1.2.0` (`TraceCapabilities` strict conditional constraints, immutable raw facts vs. derived results ownership, official OTel GenAI semantic conventions), `BenchmarkRewardPolicy` (`reward_basis`), hook-based chaos injection, 3-mode replay & full checkpoints, Milestone Subgoal DAG + upstream-aligned `TrajectoryMatchEvaluator`, 3-layer hybrid adjudication (separating per-trial verdicts from population Rogan-Gladen debiasing), `fixed_cohort` vs `available_case` `pass@k`/`pass^k` & dual-ledger FinOps, guard-checked failure attribution (`AgentRx` $\leftrightarrow$ `MAST` 3×14 + `inconclusive`), CLI contracts, and OKLCH high-density single-file report design system.
- `docs/specs/agent-eval-workbench/tasks.md` — Vertical-slice engineering backlog (`T-001` through `T-020`, including `T-003B` and `T-003C`).
- `docs/specs/agent-eval-workbench/acceptance.md` — Deterministic vs. empirical verification ledger.

## Dual-Core Harness & Evaluation Architecture

`agent-eval-workbench` pairs a **Pluggable White-Box `AgentHarness` Control Plane** (for controlled Harness engineering ablations) with **Black-Box External Adapters** (`Callable`, `LangGraph`, `OpenAI Agents`, cross-language `stdio/HTTP` subprocesses, and passive `OTel` / `Messages` JSONL traces):

- **Declarative `HarnessSpec` (`configs/harnesses/*.yaml`)**: Content-addressed via `harness_spec_sha256` and stamped into every `TrajectoryIR`, enabling `harness-ablation` (same model, different Context/Memory/Tool/Runtime policies) alongside `model-compare` and `adapter-compare`.
- **Context Engineering & KV Cache Governance**: Swappable `raw_append`, `sliding_window`, and `entity_anchored_compaction` strategies + automatic large tool-output offloading (`artifact://` handles with `read_artifact`), enforcing byte-stable static prefixes to maximize `cached_input_tokens` (`prefix_cache_hit_rate`).
- **3-Tier Memory & Contamination Isolation**: L1 `WorkingMemory` entity/subgoal blackboard, L2 read-only `SemanticPolicyStore`, and L3 `ProceduralMemory` playbooks strictly gated by `MemoryIsolationMode` (`clean_room` default blocks cross-trial writes to keep `pass^k` i.i.d.; `continual_ablation` enforces strict `train -> eval` splits).
- **5-Stage Tool Governance Plane**: Deterministic `Schema Validation -> Risk/Permission Gate -> Mutating Idempotency Guard -> Before/AfterToolCall Chaos Hooks -> SecretRedactor & Offloader`, supporting eager/deferred (`search_tools`) discovery and optional MCP server bridging.
- **Runtime Hooks, Circuit Breakers & Full-State Time-Travel Checkpoints**: Unified `RuntimeHooks` event bus, hard circuit breakers (`max_steps`, `max_wall_time_s`, `max_agent_cost_usd`, `loop_stall_breaker`), and full per-step `StepCheckpoint` (`EnvDB + Context + WorkingMemory + Artifacts + FaultCursor`) powering surgical counterfactual replay (`--patch-memory`, `--override-context-policy`, `--inject-hint`).

## Open-Source Lineage & Methodological Foundations

`agent-eval-workbench` unifies and extends proven patterns from seven open-source benchmarks and evaluation frameworks:

- **[`sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench) & `tau2-bench`**: Unbiased combinatorial reliability estimator `pass^k = math.comb(c, k) / math.comb(n, k)` and outcome-based world-state verification via reference action replay (`get_data_hash()`), extended here with structured row/field `terminal_state_diff`, physical `simulator_cost` ledger isolation, and per-step snapshot counterfactual replay.
- **[`langchain-ai/agentevals`](https://github.com/langchain-ai/agentevals)**: Deterministic trajectory matching modes (`strict`, `unordered`, `subset`, `superset`) and `tool_args_match_mode`, algebraically generalized via **Milestone Subgoal DAGs** (`MilestoneDAG.from_reference_trajectory()`) to express partial-order business prerequisites, continuous `[0, 1]` progress scores, and decoupled efficiency scores.
- **[`strands-agents/evals`](https://github.com/strands-agents/evals)**: Non-invasive lifecycle chaos hooks (`BeforeToolCall` / `AfterToolCall` fault injection for timeouts, HTTP 503, 429 rate limits, and payload corruption) seeded via `HMAC-SHA256`, paired with `fault_recovery_rate` and honest failure disclosure scoring.
- **[`microsoft/AgentRx`](https://github.com/microsoft/AgentRx) & [`multi-agent-systems-failure-taxonomy/MAST`](https://github.com/multi-agent-systems-failure-taxonomy/MAST)**: Guard-checked step-by-step constraint evaluation ($C_G$ global constraints + $C_{D_k}$ dynamic prefix constraints $\to$ auditable `ValidationLog`) that filters out self-recovered hiccups to pinpoint the earliest unrecoverable **Critical / First Faulty Step**, with a bidirectional crosswalk between AgentRx's 9 categories and UC Berkeley MAST's 3 categories × 14 failure modes (`1.1`–`3.3`).
- **[`ag2ai/Agents_Failure_Attribution`](https://github.com/ag2ai/Agents_Failure_Attribution) (ICML 2025 `Who&When`)**: Ground-truth step-level (`mistake_step`) and agent-level (`mistake_agent`) attribution benchmarking across both `Algorithm-Generated` (126 traces) and `Hand-Crafted` (58 traces) multi-agent subsets (`Step@1`, `Step@3`, `Step±1`, and `Who` accuracy).
- **[`aws-samples/sample-agent-cost-bench`](https://github.com/aws-samples/sample-agent-cost-bench)**: Production FinOps focus on **`Cost-per-Success`** (`Amortized Cost-per-Solved-Task`), `Cost-per-Run`, `Wasted Spend %`, and P50/P95 latency across both `model-compare` and `adapter-compare` Pareto frontiers, enhanced with Rogan-Gladen prevalence debiasing and 4-tier token pricing (`input`, `cached_input`, `output`, `reasoning`).
- **Industry Eval Methodology Synthesis (`design.md` §4.7)**: Incorporates meta-evaluation quality criteria, base vs. targeted stress-test dataset separation (including negative "no-tool" cases), 4-layer trace cleaning, 3-state `pass / fail / ungradable` Mode A/B Judge rubrics with bias mitigation (`(A,B)/(B,A)` position shuffle, CoT-before-score, Cohen's `κ`), 4-layer evaluator fault triage, `TTFT`/`TPOT` & `false_refusal_rate` guardrails, and honest L1–L5 maturity positioning (drawing from *AI Engineering*, *AI Agents in Action*, *Agentic Design Patterns*, Meituan LongCat **VitaBench**, Xiaohongshu REDtech, and Taobao online evaluation notes).

## Development Quickstart

```bash
python -m pip install --no-build-isolation --no-deps -e .
ruff check .
pytest -q
agenteval --version
```
