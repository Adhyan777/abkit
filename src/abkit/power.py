"""Power analysis: how many users an experiment needs, or what it can detect.

All functions assume a two-sided test, two equal-sized groups, and the
normal approximation (accurate for the sample sizes typical of online
experiments).

Pass `cuped_rho` (the correlation between the metric and its pre-experiment
covariate) to see how much CUPED shrinks the required sample.
"""

from __future__ import annotations

import math

from scipy import stats


def _z(alpha: float, power: float) -> tuple[float, float]:
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha and power must be between 0 and 1.")
    return stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)


def sample_size_proportion(
    baseline: float,
    mde_rel: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Users needed *per group* to detect a relative lift `mde_rel` on a rate.

    Example: baseline=0.10, mde_rel=0.05 means detecting 10.0% -> 10.5%.
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be a rate between 0 and 1.")
    p1 = baseline
    p2 = baseline * (1 + mde_rel)
    if not 0 < p2 < 1:
        raise ValueError("baseline * (1 + mde_rel) must be between 0 and 1.")
    z_a, z_b = _z(alpha, power)
    p_bar = (p1 + p2) / 2
    num = (
        z_a * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(num / (p2 - p1) ** 2)


def sample_size_mean(
    std: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.8,
    cuped_rho: float = 0.0,
) -> int:
    """Users needed *per group* to detect an absolute change `mde_abs` in a mean."""
    if std <= 0 or mde_abs == 0:
        raise ValueError("std must be positive and mde_abs non-zero.")
    if not 0 <= abs(cuped_rho) < 1:
        raise ValueError("cuped_rho must be in (-1, 1).")
    z_a, z_b = _z(alpha, power)
    var = std**2 * (1 - cuped_rho**2)
    return math.ceil(2 * (z_a + z_b) ** 2 * var / mde_abs**2)


def mde_proportion(
    baseline: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest relative lift detectable on a rate with `n_per_group` users.

    Solved numerically by bisection on sample_size_proportion.
    """
    lo, hi = 1e-6, (1 / baseline - 1) * 0.999
    if sample_size_proportion(baseline, hi, alpha, power) > n_per_group:
        raise ValueError("Sample too small to detect any feasible lift.")
    for _ in range(100):
        mid = (lo + hi) / 2
        if sample_size_proportion(baseline, mid, alpha, power) > n_per_group:
            lo = mid
        else:
            hi = mid
    return hi


def mde_mean(
    std: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.8,
    cuped_rho: float = 0.0,
) -> float:
    """Smallest absolute change in a mean detectable with `n_per_group` users."""
    z_a, z_b = _z(alpha, power)
    var = std**2 * (1 - cuped_rho**2)
    return (z_a + z_b) * math.sqrt(2 * var / n_per_group)
