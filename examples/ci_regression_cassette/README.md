# Offline CI Regression Cassette

This directory is a checked-in, secret-free offline fixture used by the GitHub
Actions `eval-regression-gate` job. It contains:

- `tasks.json` — a tau2 retail dataset with three tasks (`retail-ci-001`,
  `retail-ci-002`, `retail-ci-003`), run for three trials each.
- `responses.json` — recorded offline LLM responses keyed strictly by
  `(task_id, trial_index, step_index)`, with recorded model/seed/domain
  metadata. Each recorded response drives real sandbox tool calls and a fresh
  `BenchmarkRewardPolicy` / `HybridJudgeEvaluator` evaluation.

## How CI produces `candidate.eval.json`

CI executes the candidate entirely offline with zero network calls:

```bash
agenteval run \
  --benchmark tau2 \
  --adapter reference \
  --model ci-reference \
  --domain retail \
  --trials 3 \
  --seed 42 \
  --max-steps 30 \
  --cassette examples/ci_regression_cassette \
  --offline \
  --out runs/ci_candidate.eval.json
```

The runner loads `tasks.json`, replays `responses.json` step by step, executes
the retail domain sandbox tools, and freshly computes `EvaluationResult`,
`CostResult`, and `MetricsResult` records under
`execution_metadata.derived`. A wrong model, seed, domain, or unrecorded step
fails with `cassette_mismatch` (exit 1). No pre-baked EvalBundle snapshot is
emitted.

## How CI diffs and gates the candidate

CI compares the fresh candidate against the checked-in baseline
`examples/ci_baseline.eval.json` (regenerated from the same offline command) and
appends the GFM summary to the workflow step summary:

```bash
agenteval gate runs/ci_candidate.eval.json \
  --baseline examples/ci_baseline.eval.json \
  --cassette examples/ci_regression_cassette \
  --offline \
  --k 3 \
  --min-pass-hat-k 0.60 \
  --min-coverage 0.90 \
  --min-gradable-coverage 0.90 \
  --max-regression-pp 5.0 \
  --max-cost-per-solved 0.05 \
  --max-guardrail-violations 0 \
  --markdown | tee -a "$GITHUB_STEP_SUMMARY"
```

The gate verifies request/task/cassette compatibility (not byte equality of
derived verdicts), pass^3 (`pass_hat_k`), task coverage, gradable coverage, cost
per solved task, guardrail violations, and baseline regression in percentage
points. CI also exports a zero-Node.js HTML report from the candidate with
`agenteval bundle` for artifact upload.
