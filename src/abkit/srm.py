"""Sample Ratio Mismatch (SRM) detection.

If an experiment was meant to split traffic 50/50 but the observed counts
are, say, 50,600 vs 49,400, something in assignment or logging is broken
(bots filtered from one arm, a redirect that drops users, a crash in the new
variant...). Results from such an experiment cannot be trusted, no matter how
good the p-value looks. SRM is checked with a chi-square goodness-of-fit test.

A strict threshold (default 0.001) is standard practice, because this check
runs on every experiment and false alarms are costly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass
class SRMResult:
    observed: list[int]
    expected: list[float]
    chi2: float
    p_value: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        return self.p_value < self.threshold

    def summary(self) -> str:
        status = "SRM DETECTED - do not trust results" if self.mismatch else "OK"
        return (
            f"SRM check: observed={self.observed}, "
            f"expected={[round(e) for e in self.expected]}, "
            f"p={self.p_value:.4g} -> {status}"
        )


def srm_check(
    counts: Sequence[int],
    expected_ratios: Sequence[float] | None = None,
    threshold: float = 0.001,
) -> SRMResult:
    """Chi-square test of observed group sizes against the planned split."""
    observed = np.asarray(counts, dtype=float)
    if observed.ndim != 1 or observed.size < 2:
        raise ValueError("Provide counts for at least two groups.")
    if np.any(observed < 0):
        raise ValueError("Counts must be non-negative.")

    if expected_ratios is None:
        ratios = np.full(observed.size, 1 / observed.size)
    else:
        ratios = np.asarray(expected_ratios, dtype=float)
        if ratios.size != observed.size:
            raise ValueError("expected_ratios must match the number of groups.")
        ratios = ratios / ratios.sum()

    expected = ratios * observed.sum()
    chi2, p_value = stats.chisquare(observed, expected)
    return SRMResult(
        observed=[int(c) for c in observed],
        expected=[float(e) for e in expected],
        chi2=float(chi2),
        p_value=float(p_value),
        threshold=threshold,
    )
