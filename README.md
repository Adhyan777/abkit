# abkit: a simulation-validated A/B testing toolkit

`abkit` is a Python toolkit and Streamlit app for analysing online controlled experiments (A/B tests) **correctly**. It covers the parts most analyses get wrong: broken traffic splits, peeking at results early, testing many metrics at once, noisy revenue metrics, and under-powered tests.

Every method is checked by **Monte Carlo simulation**: thousands of synthetic experiments where the true effect is known, to verify that false positive rates, power and confidence-interval coverage match what statistics promises.

**Live app:** _https://adhyan777-abkit-appstreamlit-app-igm3sw.streamlit.app/_

## Features

| Module | What it does |
|---|---|
| `stats` | Two-proportion z-test and Welch's t-test, with a **delta-method CI for relative lift** |
| `srm` | **Sample Ratio Mismatch** detection (chi-square), so you don't trust a broken experiment |
| `cuped` | **CUPED** variance reduction using pre-experiment data (Deng et al., 2013) |
| `power` | Sample size and minimum detectable effect, including the sample saved by CUPED |
| `sequential` | **The peeking problem** simulated, and fixed with O'Brien-Fleming group-sequential boundaries |
| `multiple` | Bonferroni, Holm and Benjamini-Hochberg corrections for many metrics |
| `bayesian` | Probability treatment is better, expected loss, credible intervals (Beta-Binomial and normal models) |
| `simulate` | Experiment generators with a known true effect, used for validation |
| `app/` | Streamlit app: upload a CSV for a full report, plan sample sizes, run the peeking simulator |

## Validation results

From `python scripts/validate.py --sims 5000` (full report in [`results/validation.md`](results/validation.md)):

**Core tests and CUPED**

| Check | Target | Result |
|---|---|---|
| A/A false positive rate, conversion z-test | 5% | 4.6% |
| Power at the calculator's sample size (57,763/group) | 80% | 79.4% |
| 95% CI coverage of the true effect, CUPED | 95% | 94.7% |
| Variance reduction from CUPED at ρ = 0.7 | ρ² = 49% | 49.0% |
| **Users needed, CUPED vs plain t-test** | | **49% fewer** (20,434 vs 40,066) |
| SRM detection of a broken 49/51 split | high | 99.8% |

**The peeking problem** (10 interim looks)

| Analysis | False positive rate | Power |
|---|---|---|
| One look at the end | 5.2% | 80.7% |
| Naive peeking (stop at first p < 0.05) | **19.1%** | 87.7% |
| O'Brien-Fleming boundaries | 5.1% | 79.0% |

O'Brien-Fleming keeps the 5% guarantee and, with a real effect, used on average only 77% of the planned sample.

**Testing 20 metrics at once** (5 with a real effect)

| Method | P(any false positive) | False discovery rate | Power |
|---|---|---|---|
| No correction | 52.7% | 12.8% | 85.3% |
| Holm | 4.5% | 1.5% | 50.3% |
| Benjamini-Hochberg | 14.9% | 3.7% | 65.2% |

The O'Brien-Fleming boundaries match the published tables (Jennison & Turnbull, 2000) to 3 decimals.

## Case study

[`CASE_STUDY.md`](CASE_STUDY.md) analyses a simulated checkout-redesign experiment end to end and writes the result up as a decision memo for a product manager. It shows CUPED turning an inconclusive revenue result into a significant one.

## Quick start

```bash
pip install -e ".[dev,app]"
pytest                               # 35 unit tests
python scripts/validate.py           # Monte Carlo validation (~1 min)
streamlit run app/streamlit_app.py   # the app
```

```python
from abkit import (srm_check, proportion_test, cuped_test, sample_size_proportion,
                   sequential_decision, adjust_pvalues, beta_binomial_test)

sample_size_proportion(baseline=0.10, mde_rel=0.05)          # -> 57,763 users per group
print(srm_check([50_210, 49_790]).summary())                  # is the split healthy?
print(proportion_test(5_120, 50_210, 5_390, 49_790).summary())
print(sequential_decision([1.2, 2.9], n_looks=5).summary())  # safe early stopping
adjust_pvalues([0.01, 0.04, 0.30], method="holm")             # many metrics
print(beta_binomial_test(5_120, 50_210, 5_390, 49_790).summary())
```

## Project structure

```
abkit/
├── src/abkit/          # the library
├── app/                # Streamlit app
├── tests/              # 35 pytest unit tests
├── scripts/            # validation & sample-data generators
├── data/               # simulated sample experiment
├── results/            # validation report
└── CASE_STUDY.md
```

## Deploying the app

Push to GitHub, then on [share.streamlit.io](https://share.streamlit.io) choose this repo, branch `main`, main file `app/streamlit_app.py`. Dependencies come from `requirements.txt`.

## References

- Kohavi, Tang & Xu (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press.
- Deng, Xu, Kohavi & Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*. WSDM.
- Fabijan et al. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*. KDD.
- O'Brien & Fleming (1979). *A Multiple Testing Procedure for Clinical Trials*. Biometrics.
- Jennison & Turnbull (2000). *Group Sequential Methods with Applications to Clinical Trials*.
- Benjamini & Hochberg (1995). *Controlling the False Discovery Rate*. JRSS-B.
