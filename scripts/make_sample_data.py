"""Generate data/sample_experiment.csv: a SIMULATED checkout-redesign experiment.

One row per user: user_id, group (control/treatment), converted (0/1),
revenue (Rs, 0 if no purchase), pre_revenue (Rs spent in the 4 weeks before
the experiment, usable for CUPED), sessions, support_tickets.

True effects built in: conversion +6% relative, sessions +3%, no effect on
support tickets. The split is a fair 50/50.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
N = 40_000

group = np.where(rng.random(N) < 0.5, "control", "treatment")
is_t = group == "treatment"

pre = rng.gamma(1.2, 400, N) * (rng.random(N) < 0.55)        # many past non-buyers
propensity = 0.05 + 0.45 * pre / (pre + 500)                 # heavy past buyers convert more
converted = rng.random(N) < propensity * np.where(is_t, 1.06, 1.0)
basket = np.maximum(80, 0.9 * pre + rng.gamma(2.0, 100, N))  # and spend more
revenue = np.round(np.where(converted, basket, 0.0), 2)
sessions = rng.poisson(np.where(is_t, 4.12, 4.0))
tickets = rng.binomial(1, 0.02, N)

df = pd.DataFrame(
    {
        "user_id": np.arange(1, N + 1),
        "group": group,
        "converted": converted.astype(int),
        "revenue": revenue,
        "pre_revenue": np.round(pre, 2),
        "sessions": sessions,
        "support_tickets": tickets,
    }
)
out = Path(__file__).resolve().parents[1] / "data" / "sample_experiment.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df):,} rows to {out}")
