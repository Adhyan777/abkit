"""Multiple testing corrections.

Real experiments track many metrics (conversion, revenue, retention, clicks,
crashes...). Test 20 metrics at alpha = 0.05 when nothing changed and you
expect one "significant" result by pure chance; the probability of at least
one false positive is 1 - 0.95^20 = 64%.

- Bonferroni: compare each p-value to alpha / m. Controls the family-wise
  error rate (FWER: chance of ANY false positive). Simple but conservative.
- Holm: step-down version of Bonferroni. Same FWER guarantee, always at least
  as powerful, so there's no reason to prefer plain Bonferroni.
- Benjamini-Hochberg (BH): controls the false discovery rate (FDR: the
  expected share of "significant" results that are false). Much more powerful
  when you can accept a few false discoveries, e.g. screening many metrics.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

METHODS = ("bonferroni", "holm", "bh")


def adjust_pvalues(p_values: Sequence[float], method: str = "holm") -> np.ndarray:
    """Return adjusted p-values; reject where adjusted p < alpha."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("Provide a non-empty 1-D sequence of p-values.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be between 0 and 1.")
    m = p.size
    order = np.argsort(p)
    ranked = p[order]

    if method == "bonferroni":
        adj_sorted = np.minimum(ranked * m, 1.0)
    elif method == "holm":
        adj_sorted = np.maximum.accumulate(ranked * (m - np.arange(m)))
        adj_sorted = np.minimum(adj_sorted, 1.0)
    elif method == "bh":
        adj_sorted = ranked * m / np.arange(1, m + 1)
        adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
        adj_sorted = np.minimum(adj_sorted, 1.0)
    else:
        raise ValueError(f"method must be one of {METHODS}")

    adjusted = np.empty(m)
    adjusted[order] = adj_sorted
    return adjusted


def reject(p_values: Sequence[float], alpha: float = 0.05, method: str = "holm") -> np.ndarray:
    """Boolean array: which hypotheses are rejected after correction."""
    return adjust_pvalues(p_values, method) < alpha
