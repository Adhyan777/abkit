# Case study: checkout redesign experiment

> **Note:** the data is **simulated** (`data/sample_experiment.csv`, made by `scripts/make_sample_data.py`), with true effects built in so the analysis can be checked against the truth: conversion +6% relative, sessions +3%, no effect on support tickets.

## Decision memo

**To:** Product Manager, Checkout · **Re:** Redesigned checkout page

**Recommendation: ship the new checkout.** It raised purchase conversion by about **7%** and revenue per user by about **6%**, with no sign of more support tickets.

| Metric | Control | New checkout | Lift (95% CI) | Holm-adjusted p |
|---|---|---|---|---|
| Purchase conversion | 15.24% | 16.34% | **+7.2%** (+2.4% to +12.1%) | 0.008 |
| Revenue per user (with CUPED) | ₹104.27 | ₹110.57 | **+6.0%** (+0.9% to +11.2%) | 0.035 |
| Sessions per user | 3.99 | 4.11 | +2.9% (+1.9% to +3.9%) | < 0.001 |
| Support tickets per user (guardrail) | 2.06% | 1.97% | −4.4% (−17.5% to +8.7%) | 0.52 |

## How we got there

**1. Was the experiment healthy?** 20,148 users saw the control and 19,852 the new checkout. A chi-square sample ratio check gives p = 0.14, consistent with the planned 50/50 split, so assignment and logging look sound.

**2. Four metrics, one correction.** Testing four metrics raises the chance of a false win, so all p-values were Holm-corrected together. Conversion and sessions stay significant after correction.

**3. Revenue needed CUPED.** Revenue per user is very noisy because a few customers spend a lot. Without adjustment its p-value is 0.036, which becomes **0.072 after correction: not significant**. Using each user's spend in the 4 weeks *before* the experiment as a CUPED covariate removed **26% of the variance**. The lift estimate barely moved (+6.2% → +6.0%), but its interval narrowed and the corrected p-value fell to **0.035**. Equivalently, CUPED means a revenue test like this needs about 27,400 users per group instead of 37,200 to detect a 6% lift.

**4. Bayesian view (for stakeholders).** There's a **99.9%** probability the new checkout converts better and a **98.2%** probability it earns more per user. The expected loss from shipping it if we're wrong is ₹0.02 per user, compared with ₹6.50 per user of expected upside we'd give up by keeping the old one.

**5. Guardrail.** Support tickets showed no significant change. The interval is wide (−17% to +9%), so we recommend monitoring ticket volume for two weeks after launch.

## Caveats

- **Novelty effect:** users sometimes click more on anything new. Re-check conversion 4–6 weeks after launch.
- **Single test period:** the result reflects the weeks the test ran; seasonal behaviour (festive sales) may differ.
- **The +6.0% revenue lift has a wide interval** (+0.9% to +11.2%), so forecasts should use the lower end.

## Validation against the truth

Because the data is simulated, we can check the analysis: the true conversion lift was +6% (our 95% CI, +2.4% to +12.1%, contains it), and the true effect on support tickets was zero (correctly not significant).
