"""Synthetic experiment generators with a *known* true effect.

Real experiment data never tells you the true effect, so the only way to
prove a method is correct is to simulate experiments where you set the truth
yourself and check the method recovers it at the promised error rates.
"""

from __future__ import annotations

import numpy as np


def conversion_experiment(
    n_per_group: int,
    baseline: float,
    rel_lift: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[int, int, int, int]:
    """Return (conversions_c, n_c, conversions_t, n_t)."""
    rng = rng or np.random.default_rng()
    conv_c = int(rng.binomial(n_per_group, baseline))
    conv_t = int(rng.binomial(n_per_group, baseline * (1 + rel_lift)))
    return conv_c, n_per_group, conv_t, n_per_group


def revenue_experiment(
    n_per_group: int,
    mean_pre: float = 500.0,
    rho: float = 0.7,
    abs_effect: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Revenue-per-user experiment with a correlated pre-period covariate.

    Pre-period spend x is right-skewed (gamma), like real spend data.
    In-experiment spend y = x + noise, scaled so corr(x, y) ~= rho.
    The treatment adds `abs_effect` to every treated user's y.
    """
    rng = rng or np.random.default_rng()
    shape = 2.0
    scale = mean_pre / shape
    sd_x = np.sqrt(shape) * scale
    # Noise sd chosen so that corr(x, x + e) = rho
    sd_e = sd_x * np.sqrt(1 / rho**2 - 1)

    def arm(effect: float) -> tuple[np.ndarray, np.ndarray]:
        x = rng.gamma(shape, scale, n_per_group)
        y = x + rng.normal(0, sd_e, n_per_group) + effect
        return x, y

    x_c, y_c = arm(0.0)
    x_t, y_t = arm(abs_effect)
    return {"x_c": x_c, "y_c": y_c, "x_t": x_t, "y_t": y_t}
