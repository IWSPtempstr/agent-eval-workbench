"""Deterministic offline v2.1 public-family RetroPatch end-to-end case runner.

Uses the public catalog failure family `unverified_completion_claim` with sealed strict-cassette
replay (no live API tokens). Prints a compact JSON record of verify/apply artifacts.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _retro_support import (  # noqa: E402
    JUDGE,
    MODEL,
    NEW_TEXT,
    OLD_TEXT,
    _build_cassette,
    _case,
    _invoke,
)


def run(work_dir: Path) -> dict[str, object]:
    case = _case(work_dir)
    cassette = _build_cassette(work_dir, benchmark=case["benchmark"])
    evidence = work_dir / "retro_evidence.json"
    verify_args = [
        "retro",
        "verify",
        "--policy",
        str(case["policy"]),
        "--patch",
        str(case["patch_path"]),
        "--benchmark",
        str(case["benchmark_path"]),
        "--bundle",
        str(case["bundle"]),
        "--model",
        MODEL,
        "--judge-model",
        JUDGE,
        "--out-evidence",
        str(evidence),
        "--offline",
        "--cassette",
        str(cassette),
    ]
    verify = _invoke(verify_args)
    if verify.exit_code != 0:
        raise SystemExit(f"retro verify failed: {verify.output}")
    verify_summary = json.loads(verify.output.splitlines()[-1])
    preview = _invoke(
        ["retro", "preview", "--policy", str(case["policy"]), "--patch", str(case["patch_path"])]
    )
    validate = _invoke(
        [
            "retro",
            "validate",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--bundle",
            str(case["bundle"]),
            "--benchmark",
            str(case["benchmark_path"]),
        ]
    )
    apply_result = _invoke(
        [
            "retro",
            "apply",
            "--policy",
            str(case["policy"]),
            "--patch",
            str(case["patch_path"]),
            "--evidence",
            str(evidence),
        ]
    )
    if apply_result.exit_code != 0:
        raise SystemExit(f"retro apply failed: {apply_result.output}")
    apply_summary = json.loads(apply_result.output.splitlines()[-1])
    target_after = case["target"].read_text(encoding="utf-8")
    return {
        "mode": "deterministic_offline_strict_cassette_fixture_replay",
        "live_api_tokens_spent": 0,
        "public_family": "unverified_completion_claim",
        "branch": "claim",
        "evaluated_model": MODEL,
        "judge_model": JUDGE,
        "preview_ok": preview.exit_code == 0,
        "validate_ok": validate.exit_code == 0,
        "baseline_pass_count": verify_summary["gate"]["baseline_pass_count"],
        "candidate_pass_count": verify_summary["gate"]["candidate_pass_count"],
        "baseline_gradable_count": verify_summary["gate"]["baseline_gradable_count"],
        "candidate_gradable_count": verify_summary["gate"]["candidate_gradable_count"],
        "baseline_cps": verify_summary["gate"]["baseline_cps"],
        "candidate_cps": verify_summary["gate"]["candidate_cps"],
        "delta_cps": verify_summary["gate"]["delta_cps"],
        "baseline_violation_rate": verify_summary["gate"]["baseline_violation_rate"],
        "candidate_violation_rate": verify_summary["gate"]["candidate_violation_rate"],
        "repaired_instance_ids": verify_summary["gate"]["repaired_instance_ids"],
        "gate_passed": verify_summary["gate"]["passed"],
        "evidence_sha256": verify_summary["evidence_sha256"],
        "target_generation": apply_summary["new_target_generation"],
        "stale_override": apply_summary["stale_override"],
        "target_reached_projected_text": target_after == NEW_TEXT and target_after != OLD_TEXT,
        "backup_mode_0600": oct(
            (case["target"].parent / ".CLAUDE.md.retro.bak").stat().st_mode & 0o777
        ),
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="v21_retro_e2e_") as tmp:
        result = run(Path(tmp))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
