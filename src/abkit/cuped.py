"""CUPED: Controlled-experiment Using Pre-Experiment Data (Deng et al., 2013).

Much of the noise in a metric like revenue per user comes from users simply
being different (heavy vs. light spenders), not from the treatment. If we
know each user's value of a related metric from *before* the experiment
started, we can subtract out the part of the noise it predicts:

    y_adj = y - theta * (x - mean(x)),   theta = cov(y, x) / var(x)

Because x was measured before assignment, it is independent of the treatment,
so the adjustment removes variance without biasing the treatment effect.
Variance falls by a factor of roughly (1 - rho^2), where rho is corr(x, y),
and so does the sample size needed for the same power.
"""

from __future__ import annotations

import numpy as np

from .stats import TestResult, mean_test


def cuped_adjust(
    y_c: np.ndarray,
    x_c: np.ndarray,
    y_t: np.ndarray,
    x_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (y_c_adj, y_t_adj, theta, variance_reduction).

    theta is estimated on the pooled data from both groups, and the covariate
    is centred on its pooled mean, so the adjusted metric keeps the original
    scale and the estimate of the treatment effect stays unbiased.
    """
    y_c, x_c = np.asarray(y_c, float), np.asarray(x_c, float)
    y_t, x_t = np.asarray(y_t, float), np.asarray(x_t, float)
    if y_c.shape != x_c.shape or y_t.shape != x_t.shape:
        raise ValueError("Each metric array must match its covariate array.")

    y = np.concatenate([y_c, y_t])
    x = np.concatenate([x_c, x_t])
    var_x = x.var(ddof=1)
    if var_x == 0:
        raise ValueError("Pre-experiment covariate has zero variance.")

    theta = np.cov(y, x, ddof=1)[0, 1] / var_x
    x_mean = x.mean()
    y_c_adj = y_c - theta * (x_c - x_mean)
    y_t_adj = y_t - theta * (x_t - x_mean)

    var_before = y_c.var(ddof=1) + y_t.var(ddof=1)
    var_after = y_c_adj.var(ddof=1) + y_t_adj.var(ddof=1)
    variance_reduction = 1 - var_after / var_before
    return y_c_adj, y_t_adj, float(theta), float(variance_reduction)


def cuped_test(
    y_c: np.ndarray,
    x_c: np.ndarray,
    y_t: np.ndarray,
    x_t: np.ndarray,
    alpha: float = 0.05,
) -> tuple[TestResult, float]:
    """Welch t-test on CUPED-adjusted metrics. Returns (result, variance_reduction)."""
    y_c_adj, y_t_adj, _, vr = cuped_adjust(y_c, x_c, y_t, x_t)
    return mean_test(y_c_adj, y_t_adj, alpha=alpha, method="CUPED + Welch t-test"), vr
