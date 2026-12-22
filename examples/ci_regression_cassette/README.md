# Offline CI Regression Cassette

This directory is a checked-in, secret-free cassette recording used by the
GitHub Actions `eval-regression-gate` job. It contains one immutable
`EvalBundle` snapshot (`<bundle_id>.eval.json`) with three tasks
(`retail-ci-001`, `airline-ci-001`, `telecom-ci-001`) and three trials per task,
whose derived evaluation/cost records live under
`execution_metadata.derived`.

## How CI produces `candidate.eval.json`

CI regenerates a fresh candidate bundle entirely offline from this cassette:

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

Because the recording includes complete `execution_metadata.cli` metadata
matching those flags, offline replay emits the recorded `EvalBundle` without
any network access.

## How CI diffs and gates the candidate

CI then runs the regression and threshold gate against the checked-in baseline
`examples/ci_baseline.eval.json` (identical content subset) and appends the GFM
summary to the workflow step summary:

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

The gate verifies cassette equivalence, pass^3 (`pass_hat_k`), task coverage,
gradable coverage, cost per solved task, guardrail violations, and baseline
regression in percentage points. CI also exports a zero-Node.js HTML report
from the candidate with `agenteval bundle` for artifact upload.

## Updating the fixtures

Regenerate both the baseline and this cassette together using the
`CassetteStore.json_store` content-addressed writer so the recording keeps a
valid `bundle_id` and canonical JSON. Never place credentials or live provider
responses in this directory.
