"""Core frequentist tests for two-arm A/B experiments.

- proportion_test: binary metrics (conversion, click-through).
- mean_test: continuous metrics (revenue, time spent) via Welch's t-test.

Both report the absolute difference and the relative lift, each with a
confidence interval. The relative-lift interval uses the delta method,
because lift = treatment_mean / control_mean - 1 is a ratio of two noisy
estimates and its variance is not simply the variance of the difference.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    method: str
    n_control: int
    n_treatment: int
    control_mean: float
    treatment_mean: float
    abs_diff: float
    abs_ci: tuple[float, float]
    rel_lift: float
    rel_ci: tuple[float, float]
    p_value: float
    alpha: float

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict:
        d = asdict(self)
        d["significant"] = self.significant
        return d

    def summary(self) -> str:
        verdict = "SIGNIFICANT" if self.significant else "not significant"
        lo, hi = self.rel_ci
        return (
            f"[{self.method}] control={self.control_mean:.4f} "
            f"treatment={self.treatment_mean:.4f} | lift={self.rel_lift:+.2%} "
            f"({1 - self.alpha:.0%} CI {lo:+.2%} to {hi:+.2%}) | "
            f"p={self.p_value:.4g} -> {verdict}"
        )


def _relative_ci(
    mean_c: float, var_mean_c: float, mean_t: float, var_mean_t: float, z: float
) -> tuple[float, float, float]:
    """Delta-method CI for lift = mean_t / mean_c - 1 (independent groups)."""
    if mean_c == 0:
        return float("nan"), float("nan"), float("nan")
    ratio = mean_t / mean_c
    var_ratio = var_mean_t / mean_c**2 + (mean_t**2) * var_mean_c / mean_c**4
    se = np.sqrt(var_ratio)
    return ratio - 1, ratio - 1 - z * se, ratio - 1 + z * se


def proportion_test(
    conversions_c: int,
    n_c: int,
    conversions_t: int,
    n_t: int,
    alpha: float = 0.05,
) -> TestResult:
    """Two-sided two-proportion z-test.

    The p-value uses the pooled standard error (correct under H0: p_c == p_t);
    the confidence interval uses the unpooled standard error (correct for
    estimating the true difference).
    """
    if n_c <= 0 or n_t <= 0:
        raise ValueError("Group sizes must be positive.")
    if not (0 <= conversions_c <= n_c and 0 <= conversions_t <= n_t):
        raise ValueError("Conversions must be between 0 and the group size.")

    p_c, p_t = conversions_c / n_c, conversions_t / n_t
    diff = p_t - p_c

    p_pool = (conversions_c + conversions_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    if se_pool == 0:
        p_value = 1.0
    else:
        z_stat = diff / se_pool
        p_value = float(2 * stats.norm.sf(abs(z_stat)))

    var_c, var_t = p_c * (1 - p_c) / n_c, p_t * (1 - p_t) / n_t
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(var_c + var_t)
    rel, rel_lo, rel_hi = _relative_ci(p_c, var_c, p_t, var_t, z)

    return TestResult(
        method="two-proportion z-test",
        n_control=n_c,
        n_treatment=n_t,
        control_mean=p_c,
        treatment_mean=p_t,
        abs_diff=diff,
        abs_ci=(diff - z * se, diff + z * se),
        rel_lift=rel,
        rel_ci=(rel_lo, rel_hi),
        p_value=p_value,
        alpha=alpha,
    )


def mean_test(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    method: str = "Welch t-test",
) -> TestResult:
    """Two-sided Welch's t-test (does not assume equal variances)."""
    x_c = np.asarray(control, dtype=float)
    x_t = np.asarray(treatment, dtype=float)
    if x_c.size < 2 or x_t.size < 2:
        raise ValueError("Each group needs at least 2 observations.")

    m_c, m_t = x_c.mean(), x_t.mean()
    var_c = x_c.var(ddof=1) / x_c.size
    var_t = x_t.var(ddof=1) / x_t.size
    se = np.sqrt(var_c + var_t)
    diff = m_t - m_c

    # Welch–Satterthwaite degrees of freedom
    df = (var_c + var_t) ** 2 / (
        var_c**2 / (x_c.size - 1) + var_t**2 / (x_t.size - 1)
    )
    if se == 0:
        p_value = 1.0
    else:
        t_stat = diff / se
        p_value = float(2 * stats.t.sf(abs(t_stat), df))

    t_crit = stats.t.ppf(1 - alpha / 2, df)
    rel, rel_lo, rel_hi = _relative_ci(m_c, var_c, m_t, var_t, t_crit)

    return TestResult(
        method=method,
        n_control=int(x_c.size),
        n_treatment=int(x_t.size),
        control_mean=float(m_c),
        treatment_mean=float(m_t),
        abs_diff=float(diff),
        abs_ci=(float(diff - t_crit * se), float(diff + t_crit * se)),
        rel_lift=float(rel),
        rel_ci=(float(rel_lo), float(rel_hi)),
        p_value=p_value,
        alpha=alpha,
    )
