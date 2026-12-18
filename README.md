# Agent Eval & Attribution Workbench (`agent-eval-workbench`)

Framework-agnostic evaluation, calibrated adjudication, root-cause failure attribution, counterfactual single-step replay, and FinOps cost accounting for multi-turn tool-calling agents.

## Status (Phase 0 — SDD Specification & Package Skeleton)

This repository follows Spec-Driven Development (SDD). Authoritative specifications live in `docs/specs/agent-eval-workbench/`:

- `docs/specs/agent-eval-workbench/proposal.md` — Problem statement, scope, security redlines, and verifiable acceptance criteria.
- `docs/specs/agent-eval-workbench/design.md` — Canonical Trajectory IR JSON Schema, Milestone Subgoal DAG formulas, 3-layer hybrid adjudication + Rogan-Gladen statistical calibration, `pass@k` / `pass^k` & FinOps equations, two-stage failure attribution, CLI contracts, and OKLCH high-density single-file report design system.
- `docs/specs/agent-eval-workbench/tasks.md` — Phased atomic engineering backlog (`T-001` through `T-016`).
- `docs/specs/agent-eval-workbench/acceptance.md` — Deterministic vs. empirical verification ledger.

## Development Quickstart

```bash
python -m pip install --no-build-isolation --no-deps -e .
ruff check .
pytest -q
agenteval --version
```
