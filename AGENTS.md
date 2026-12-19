# AGENTS.md — Repository Engineering Guardrails

Conventions for all coding and review agents working in `/home/work/agent-eval-workbench`.

## 1. File Size & Modularity Guardrails
- **Source files**: target **≤ 400 lines** (hard ceiling **500 lines**). Split by clear responsibility when a module grows past the ceiling while preserving public exports in `__init__.py`.
- **Test files**: target **≤ 450 lines**. Organize one test file per module/concern (e.g., `test_trajectory_ir.py`, `test_otel_bridge.py`, `test_cassette_store.py`).
- **Keep top-level packages stable**: `src/agent_eval_workbench/{schemas,otel,sandbox,harness,datasets,adapters,replay,evaluation,metrics,attribution,bundle,server}/`.

## 2. Simplicity & Anti-Bloat Rules
- Implement only what the active SDD task requires. Do **not** add speculative compatibility shims, duplicate helpers, unused branches, or silent fallback downgrades.
- Unknown observations stay `None`; never synthesize fake zeros or empty strings to satisfy schemas.
- Keep raw immutable execution facts (`TrajectoryIR`, `EvalBundle`) strictly separate from derived results (`EvaluationResult`, `CostResult`, `AttributionResult`, `CalibrationResult`, `MetricsResult`, `ReplayRun`).

## 3. Environment & Verification Commands
- Python interpreter: `/root/anaconda3/envs/agent-learning/bin/python` (Python 3.12).
- Required checks before every commit:
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m ruff check .
  /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check .
  /root/anaconda3/envs/agent-learning/bin/python -m pytest -q
  ```

## 4. Security Redline & Git Workflow
- Never print, log, test-hardcode, or commit real API keys, tokens, or `.env` contents.
- Redact structured objects (`SecretRedactor.redact_obj`) **before** serializing embedded JSON strings or writing to disk/OTel/HTML.
- Check `git status --short` before every atomic commit. Authoritative specs live in `docs/specs/agent-eval-workbench/`.
