"""Binomial estimators and confidence intervals for stability metrics."""

from __future__ import annotations

import math
from statistics import NormalDist


def wilson_score_interval(
    successes: int, n: int, confidence: float = 0.95
) -> tuple[float, float] | None:
    """Wilson score confidence interval for a binomial proportion."""

    if n <= 0:
        return None
    if successes < 0 or successes > n:
        raise ValueError("successes must satisfy 0 <= successes <= n")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def pass_at_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k)."""

    if k < 1 or n < k or not 0 <= c <= n:
        raise ValueError("require k >= 1, n >= k, and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased pass^k estimator: C(c, k) / C(n, k)."""

    if k < 1 or n < k or not 0 <= c <= n:
        raise ValueError("require k >= 1, n >= k, and 0 <= c <= n")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


unbiased_pass_at_k = pass_at_k_estimate
unbiased_pass_pow_k = pass_pow_k_estimate

__all__ = [
    "pass_at_k_estimate",
    "pass_pow_k_estimate",
    "unbiased_pass_at_k",
    "unbiased_pass_pow_k",
    "wilson_score_interval",
]
