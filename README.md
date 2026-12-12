# abkit: a simulation-validated A/B testing toolkit

`abkit` is a Python toolkit for analysing online controlled experiments (A/B tests) **correctly**. It covers the parts most analyses get wrong: broken traffic splits, misleading lift intervals, under-powered tests, and noisy revenue metrics.

Every method is checked by **Monte Carlo simulation**: thousands of fake experiments where the true effect is known, so we can measure whether each method's false positive rate, power and confidence-interval coverage match what statistics promises.

## Features (v0.1)

| Module | What it does |
|---|---|
| `stats.proportion_test` | Two-proportion z-test for conversion-type metrics; absolute difference CI and **delta-method CI for relative lift** |
| `stats.mean_test` | Welch's t-test for continuous metrics (revenue, time spent); no equal-variance assumption |
| `srm.srm_check` | **Sample Ratio Mismatch** detection (chi-square), so you don't trust a broken experiment |
| `cuped.cuped_test` | **CUPED** variance reduction using pre-experiment data (Deng et al., 2013) |
| `power.*` | Sample size and minimum detectable effect for rates and means, including the sample saved by CUPED |
| `simulate.*` | Experiment generators with a known true effect, used for validation |

## Validation results

From `python scripts/validate.py --sims 5000` (full output in [`results/validation.md`](results/validation.md)):

| Check | Target | Result |
|---|---|---|
| A/A false positive rate, conversion z-test | 5% | 4.6% |
| Power at calculator's sample size (57,763/group) | 80% | 79.4% |
| A/A false positive rate, CUPED | 5% | 5.1% |
| 95% CI coverage, CUPED | 95% | 94.7% |
| Variance reduction from CUPED at ρ = 0.7 | ρ² = 49% | 49.0% |
| **Sample size needed, CUPED vs plain t-test** | | **49% fewer users (20,434 vs 40,066)** |
| **Power at same sample size, CUPED vs plain** | | **97.4% vs 79.9%** |
| SRM detection of a 49/51 split (100k users) | high | 99.8% |
| SRM false alarms on a fair split | 0.1% | 0.0% |

Each result also has a Monte Carlo interval in the full report, because 5,000 simulations still carry sampling error. (One run showed a 4.1% A/A rate for the plain Welch test; re-running with another seed gave 5.2%, confirming it was simulation noise.)

## Quick start

```bash
pip install -e ".[dev]"
pytest                          # 18 unit tests
python scripts/validate.py      # Monte Carlo validation (~1 min)
```

```python
from abkit import srm_check, proportion_test, cuped_test, sample_size_proportion

# 1. Plan: how many users do I need?
sample_size_proportion(baseline=0.10, mde_rel=0.05)        # -> 57,763 per group

# 2. Check the split before looking at results
print(srm_check([50_210, 49_790]).summary())

# 3. Analyse
print(proportion_test(5_120, 50_210, 5_390, 49_790).summary())

# 4. Revenue metric with pre-experiment spend as covariate
result, variance_reduction = cuped_test(y_control, x_control, y_treatment, x_treatment)
```

## Project structure

```
abkit/
├── src/abkit/
│   ├── stats.py      # z-test, Welch t-test, delta-method lift CI
│   ├── srm.py        # sample ratio mismatch
│   ├── cuped.py      # variance reduction
│   ├── power.py      # sample size & MDE
│   └── simulate.py   # synthetic experiments with known truth
├── tests/            # pytest unit tests
├── scripts/validate.py
└── results/validation.md
```

## Roadmap

- [x] **v0.1:** core tests, SRM, CUPED, power analysis, simulation validation
- [ ] **v0.2:** the "peeking problem": show by simulation how checking results daily inflates false positives, then fix it with sequential testing (always-valid p-values / O'Brien-Fleming boundaries)
- [ ] **v0.3:** many metrics at once: Bonferroni and Benjamini-Hochberg corrections, guardrail metrics
- [ ] **v0.4:** Bayesian A/B analysis (probability to beat control, expected loss)
- [ ] **v0.5:** Streamlit app: upload a CSV, get a full experiment report
- [ ] **Case study:** end-to-end analysis of a public experiment dataset, written as a decision memo for a product manager

## References

- Deng, Xu, Kohavi & Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* (CUPED).
- Kohavi, Tang & Xu (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press.
- Fabijan et al. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*. KDD.
