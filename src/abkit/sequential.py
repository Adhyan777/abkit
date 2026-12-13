"""The peeking problem and group-sequential testing.

Peeking: a fixed-sample test promises a 5% false positive rate only if you
look at the result ONCE, at the planned end. If you check every day and stop
the first time p < 0.05, each look is another chance for noise to cross the
line, and the false positive rate climbs far above 5%.

Fix: decide in advance how many times you will look, and use a stricter
threshold at early looks. O'Brien-Fleming boundaries are very strict early
(when data is scarce) and close to the usual 1.96 at the final look, so the
overall false positive rate stays at alpha while still letting a clearly
winning (or broken) experiment stop early.

Boundary for look k out of K, at information fraction t_k = n_k / n_K:
    reject if |Z_k| >= c / sqrt(t_k)
where c is chosen so that P(any |Z_k| >= c / sqrt(t_k) | H0) = alpha.
Under H0 the Z_k are jointly normal with corr(Z_i, Z_j) = sqrt(t_i / t_j).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import optimize, stats


def _info_fractions(n_looks: int) -> np.ndarray:
    return np.arange(1, n_looks + 1) / n_looks


def _crossing_prob(c: float, t: np.ndarray) -> float:
    """P(any |Z_k| >= c/sqrt(t_k)) under H0, via the multivariate normal CDF."""
    k = t.size
    b = c / np.sqrt(t)
    if k == 1:
        return float(2 * stats.norm.sf(b[0]))
    cov = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    mvn = stats.multivariate_normal(mean=np.zeros(k), cov=cov)
    inside = mvn.cdf(b, lower_limit=-b, rng=np.random.default_rng(0))
    return float(1 - inside)


_EXACT_MAX_LOOKS = 6
_MC_PATHS = 2_000_000


@lru_cache(maxsize=64)
def _obf_constant(n_looks: int, alpha: float) -> float:
    """Constant c such that P(any |Z_k| >= c / sqrt(t_k) | H0) = alpha.

    Up to 6 looks: solved exactly with the multivariate normal CDF.
    Beyond that the CDF gets slow, so we use an equivalent form: with equal
    spacing, |Z_k| * sqrt(t_k) = |S_k| / sqrt(K), where S_k is a sum of k
    independent N(0, 1) steps. So c is the (1 - alpha) quantile of
    max_k |S_k| / sqrt(K), estimated from 2 million simulated random walks
    (fixed seed, so results are reproducible; error about +-0.003).
    """
    if n_looks <= _EXACT_MAX_LOOKS:
        t = _info_fractions(n_looks)
        return float(
            optimize.brentq(lambda c: _crossing_prob(c, t) - alpha, 1.0, 8.0, xtol=1e-5)
        )
    rng = np.random.default_rng(12345)
    chunk = 200_000
    maxima = np.empty(_MC_PATHS)
    for start in range(0, _MC_PATHS, chunk):
        steps = rng.standard_normal((chunk, n_looks))
        maxima[start : start + chunk] = np.abs(steps.cumsum(axis=1)).max(axis=1)
    return float(np.quantile(maxima, 1 - alpha) / np.sqrt(n_looks))


def obf_boundaries(n_looks: int, alpha: float = 0.05) -> np.ndarray:
    """Two-sided O'Brien-Fleming z boundaries for `n_looks` equally spaced looks."""
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    c = _obf_constant(n_looks, alpha)
    return c / np.sqrt(_info_fractions(n_looks))


@dataclass
class SequentialResult:
    z_values: list[float]
    boundaries: list[float]
    stopped: bool
    stop_look: int | None  # 1-based look at which the boundary was crossed

    def summary(self) -> str:
        if self.stopped:
            return (
                f"Boundary crossed at look {self.stop_look} of {len(self.boundaries)} "
                f"(|z| = {abs(self.z_values[self.stop_look - 1]):.2f} >= "
                f"{self.boundaries[self.stop_look - 1]:.2f}): stop, result is significant."
            )
        nxt = len(self.z_values) + 1
        if nxt <= len(self.boundaries):
            return f"No boundary crossed yet: keep running (next look {nxt} needs |z| >= {self.boundaries[nxt - 1]:.2f})."
        return "Final look reached without crossing: not significant."


def sequential_decision(
    z_values: list[float], n_looks: int, alpha: float = 0.05
) -> SequentialResult:
    """Check z-statistics observed so far against O'Brien-Fleming boundaries."""
    if len(z_values) > n_looks:
        raise ValueError("More z-values than planned looks.")
    b = obf_boundaries(n_looks, alpha)
    for i, z in enumerate(z_values):
        if abs(z) >= b[i]:
            return SequentialResult(list(map(float, z_values)), b.tolist(), True, i + 1)
    return SequentialResult(list(map(float, z_values)), b.tolist(), False, None)


def simulate_peeking(
    n_per_group: int,
    n_looks: int,
    baseline: float,
    rel_lift: float = 0.0,
    sims: int = 5000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Rejection rates for: one look at the end, naive peeking, and O'Brien-Fleming.

    With rel_lift = 0 these are false positive rates; otherwise they are power.
    Also returns the average fraction of the planned sample used by O'Brien-Fleming.
    """
    rng = rng or np.random.default_rng()
    step = n_per_group // n_looks
    n_cum = step * np.arange(1, n_looks + 1)
    p_t = baseline * (1 + rel_lift)

    conv_c = rng.binomial(step, baseline, size=(sims, n_looks)).cumsum(axis=1)
    conv_t = rng.binomial(step, p_t, size=(sims, n_looks)).cumsum(axis=1)
    pc, pt = conv_c / n_cum, conv_t / n_cum
    pool = (conv_c + conv_t) / (2 * n_cum)
    se = np.sqrt(pool * (1 - pool) * 2 / n_cum)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pt - pc) / se, 0.0)

    z_crit = stats.norm.ppf(1 - alpha / 2)
    final_only = np.abs(z[:, -1]) >= z_crit
    naive = (np.abs(z) >= z_crit).any(axis=1)

    b = obf_boundaries(n_looks, alpha)
    crossed = np.abs(z) >= b
    obf = crossed.any(axis=1)
    first = np.where(obf, crossed.argmax(axis=1) + 1, n_looks)
    return {
        "final_look_only": float(final_only.mean()),
        "naive_peeking": float(naive.mean()),
        "obrien_fleming": float(obf.mean()),
        "obf_avg_sample_fraction": float((first / n_looks).mean()),
    }
