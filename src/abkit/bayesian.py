"""Bayesian A/B analysis.

Instead of "is p < 0.05?", a Bayesian analysis answers the questions managers
actually ask:

- Probability B beats A: "How sure are we the new version is better?"
- Expected loss: "If we ship B and we're wrong, how much do we lose on
  average?" A common decision rule is to ship when the expected loss of
  shipping drops below a small threshold you can tolerate.
- Credible interval for the lift: "The lift is between X% and Y% with 95%
  probability" (the statement people wrongly read into a confidence interval).

Conversion metrics use the Beta-Binomial model (exact posterior, sampled by
Monte Carlo). Continuous metrics use a normal approximation to the posterior
of the difference in means, which is accurate at typical A/B sample sizes.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class BayesResult:
    method: str
    prob_b_better: float
    expected_loss_ship_b: float
    expected_loss_keep_a: float
    lift_mean: float
    lift_ci: tuple[float, float]

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lo, hi = self.lift_ci
        return (
            f"[{self.method}] P(B > A) = {self.prob_b_better:.1%} | "
            f"lift {self.lift_mean:+.2%} (95% credible {lo:+.2%} to {hi:+.2%}) | "
            f"expected loss if ship B = {self.expected_loss_ship_b:.5f}, "
            f"if keep A = {self.expected_loss_keep_a:.5f}"
        )


def beta_binomial_test(
    conversions_c: int,
    n_c: int,
    conversions_t: int,
    n_t: int,
    prior: tuple[float, float] = (1.0, 1.0),
    draws: int = 200_000,
    seed: int | None = 0,
) -> BayesResult:
    """Beta-Binomial analysis of a conversion metric.

    prior=(1, 1) is a flat prior. Expected losses are in conversion-rate units
    (0.001 = 0.1 percentage points).
    """
    if n_c <= 0 or n_t <= 0:
        raise ValueError("Group sizes must be positive.")
    a, b = prior
    rng = np.random.default_rng(seed)
    pa = rng.beta(a + conversions_c, b + n_c - conversions_c, draws)
    pb = rng.beta(a + conversions_t, b + n_t - conversions_t, draws)
    lift = pb / pa - 1
    return BayesResult(
        method="Beta-Binomial",
        prob_b_better=float((pb > pa).mean()),
        expected_loss_ship_b=float(np.maximum(pa - pb, 0).mean()),
        expected_loss_keep_a=float(np.maximum(pb - pa, 0).mean()),
        lift_mean=float(lift.mean()),
        lift_ci=(float(np.quantile(lift, 0.025)), float(np.quantile(lift, 0.975))),
    )


def normal_mean_test(
    control: np.ndarray, treatment: np.ndarray, draws: int = 200_000, seed: int | None = 0
) -> BayesResult:
    """Bayesian comparison of means with a flat prior (normal approximation).

    Expected losses are in the metric's own units (e.g. rupees per user).
    """
    x_c = np.asarray(control, float)
    x_t = np.asarray(treatment, float)
    if x_c.size < 2 or x_t.size < 2:
        raise ValueError("Each group needs at least 2 observations.")
    m_c, m_t = x_c.mean(), x_t.mean()
    se_c = x_c.std(ddof=1) / np.sqrt(x_c.size)
    se_t = x_t.std(ddof=1) / np.sqrt(x_t.size)

    d, s = m_t - m_c, np.hypot(se_c, se_t)
    # E[max(-D, 0)] and E[max(D, 0)] for D ~ N(d, s^2)
    loss_b = s * stats.norm.pdf(d / s) - d * stats.norm.cdf(-d / s)
    loss_a = s * stats.norm.pdf(d / s) + d * stats.norm.cdf(d / s)

    rng = np.random.default_rng(seed)
    mu_c = rng.normal(m_c, se_c, draws)
    mu_t = rng.normal(m_t, se_t, draws)
    lift = mu_t / mu_c - 1
    return BayesResult(
        method="Normal approximation",
        prob_b_better=float(stats.norm.cdf(d / s)),
        expected_loss_ship_b=float(loss_b),
        expected_loss_keep_a=float(loss_a),
        lift_mean=float(lift.mean()),
        lift_ci=(float(np.quantile(lift, 0.025)), float(np.quantile(lift, 0.975))),
    )
