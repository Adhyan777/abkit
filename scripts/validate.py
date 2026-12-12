"""Monte Carlo validation of abkit.

Runs thousands of simulated experiments where the true effect is known and
checks that every method behaves as statistics promises:

1. A/A tests (no true effect): false positive rate ~= alpha (5%).
2. A/B tests sized by the power calculator: detection rate ~= 80%.
3. CUPED: same false positive rate, lower variance, higher power.
4. SRM: ~0.1% false alarms on a fair split, catches a 1% imbalance.

Usage:  python scripts/validate.py [--sims 2000] [--seed 7]
Writes the results to results/validation.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abkit import (  # noqa: E402
    cuped_test,
    mean_test,
    proportion_test,
    sample_size_mean,
    sample_size_proportion,
    srm_check,
)
from abkit.simulate import conversion_experiment, revenue_experiment  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a simulated rate, so we report Monte Carlo error."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def fmt(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k / n:.1%} (95% MC interval {lo:.1%}-{hi:.1%})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    S = args.sims
    rng = np.random.default_rng(args.seed)
    lines: list[str] = [f"# abkit validation ({S:,} simulations per check, seed {args.seed})\n"]

    # ---------- 1 & 2: conversion metric ----------
    baseline, mde = 0.10, 0.05
    n_conv = sample_size_proportion(baseline, mde)
    fp = sum(
        proportion_test(*conversion_experiment(n_conv, baseline, 0.0, rng)).significant
        for _ in range(S)
    )
    tp = sum(
        proportion_test(*conversion_experiment(n_conv, baseline, mde, rng)).significant
        for _ in range(S)
    )
    lines += [
        "## Conversion metric (two-proportion z-test)",
        f"Design: baseline 10%, detect +5% relative lift, alpha 5%, power 80% "
        f"-> **{n_conv:,} users per group** from the power calculator.\n",
        f"- A/A false positive rate (target 5%): {fmt(fp, S)}",
        f"- A/B power at the planned size (target 80%): {fmt(tp, S)}\n",
    ]

    # ---------- 3: revenue metric, plain vs CUPED ----------
    rho, effect = 0.7, 10.0
    probe = revenue_experiment(200_000, rho=rho, rng=rng)
    sd_y = probe["y_c"].std(ddof=1)
    n_plain = sample_size_mean(sd_y, effect)
    n_cuped = sample_size_mean(sd_y, effect, cuped_rho=rho)

    fp_plain = fp_cuped = tp_plain = tp_cuped = cov_plain = cov_cuped = 0
    vr_total = 0.0
    for _ in range(S):
        aa = revenue_experiment(n_plain, rho=rho, abs_effect=0.0, rng=rng)
        fp_plain += mean_test(aa["y_c"], aa["y_t"]).significant
        fp_cuped += cuped_test(aa["y_c"], aa["x_c"], aa["y_t"], aa["x_t"])[0].significant

        ab = revenue_experiment(n_plain, rho=rho, abs_effect=effect, rng=rng)
        plain = mean_test(ab["y_c"], ab["y_t"])
        tp_plain += plain.significant
        cov_plain += plain.abs_ci[0] < effect < plain.abs_ci[1]
        res, vr = cuped_test(ab["y_c"], ab["x_c"], ab["y_t"], ab["x_t"])
        tp_cuped += res.significant
        cov_cuped += res.abs_ci[0] < effect < res.abs_ci[1]
        vr_total += vr

    lines += [
        "## Revenue per user: Welch t-test vs CUPED",
        f"Design: mean spend ~Rs 500, detect +Rs {effect:.0f}, pre-period correlation "
        f"rho = {rho}. Power calculator: **{n_plain:,} users/group without CUPED, "
        f"{n_cuped:,} with CUPED ({1 - n_cuped / n_plain:.0%} fewer).**\n",
        f"- A/A false positive rate, Welch: {fmt(fp_plain, S)}",
        f"- A/A false positive rate, CUPED: {fmt(fp_cuped, S)}",
        f"- Power at {n_plain:,}/group, Welch: {fmt(tp_plain, S)}",
        f"- Power at {n_plain:,}/group, CUPED: {fmt(tp_cuped, S)}",
        f"- 95% CI covers the true effect, Welch: {fmt(cov_plain, S)}",
        f"- 95% CI covers the true effect, CUPED: {fmt(cov_cuped, S)}",
        f"- Average variance reduction from CUPED: {vr_total / S:.1%} "
        f"(theory: rho^2 = {rho**2:.0%})\n",
    ]

    # ---------- 4: SRM ----------
    n_total = 100_000
    srm_fair = sum(
        srm_check(np.bincount(rng.binomial(1, 0.5, n_total), minlength=2)).mismatch
        for _ in range(S)
    )
    srm_bad = sum(
        srm_check(np.bincount(rng.binomial(1, 0.51, n_total), minlength=2)).mismatch
        for _ in range(S)
    )
    lines += [
        "## Sample Ratio Mismatch check (threshold p < 0.001)",
        f"- False alarms on a fair 50/50 split of {n_total:,} users (target 0.1%): "
        f"{fmt(srm_fair, S)}",
        f"- Detection of a broken 49/51 split: {fmt(srm_bad, S)}\n",
    ]

    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    text = "\n".join(lines)
    (out / "validation.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
