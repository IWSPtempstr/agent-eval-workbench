# AGENTS.md — Repository Engineering Guardrails

Conventions for all coding and review agents working in `/home/work/agent-eval-workbench`.

## 1. File Size & Modularity Guardrails
- **Source files**: target **≤ 800 lines** (split by clear responsibility only when a module grows past the ceiling, preserving public exports in `__init__.py`).
- **Test files**: target **≤ 800 lines**. Organize one test file per module/concern (e.g., `test_trajectory_ir.py`, `test_otel_bridge.py`, `test_cassette_store.py`).
- **Keep top-level packages stable**: `src/agent_eval_workbench/{schemas,otel,storage,gateway,datasets,evaluation,metrics,attribution,bundle,server,analysis,cli,utils}/` (plus top-level `security.py` and `mcp_server.py`, and packaged resources under `_skills/`, `_web_assets/`, `_configs/`). The v2.0 single-trunk product keeps only passive/decision-point B-track functionality: no root `cli_*.py` files, `cli/` commands are thin (≤ 250 lines each), shared primitives live in `utils/`, and cassette/anchor storage (including `anchor_runner_worker.py`) lives in `storage/`.

## 2. Simplicity & Anti-Bloat Rules
- Implement only what the active SDD task requires. Do **not** add speculative compatibility shims, duplicate helpers, unused branches, or silent fallback downgrades.
- Unknown observations stay `None`; never synthesize fake zeros or empty strings to satisfy schemas.
- Keep raw immutable execution facts (`TrajectoryIR`, `EvalBundle`) strictly separate from derived results (`EvaluationResult`, `CostResult`, `AttributionResult`, `CalibrationResult`, `MetricsResult`, `ReplayRun`).
- Use shared `utils/` primitives for atomic writes (`0600`, `.prev` recovery), file-byte vs canonical-object hashing, path containment, and deep redaction instead of duplicating helpers.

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
