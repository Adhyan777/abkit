# abkit validation (5,000 simulations per check, seed 7)

## Conversion metric (two-proportion z-test)
Design: baseline 10%, detect +5% relative lift, alpha 5%, power 80% -> **57,763 users per group** from the power calculator.

- A/A false positive rate (target 5%): 4.6% (95% MC interval 4.1%-5.2%)
- A/B power at the planned size (target 80%): 79.4% (95% MC interval 78.3%-80.5%)

## Revenue per user: Welch t-test vs CUPED
Design: mean spend ~Rs 500, detect +Rs 10, pre-period correlation rho = 0.7. Power calculator: **40,066 users/group without CUPED, 20,434 with CUPED (49% fewer).**

- A/A false positive rate, Welch: 4.1% (95% MC interval 3.6%-4.7%)
- A/A false positive rate, CUPED: 5.1% (95% MC interval 4.6%-5.8%)
- Power at 40,066/group, Welch: 79.9% (95% MC interval 78.7%-81.0%)
- Power at 40,066/group, CUPED: 97.4% (95% MC interval 96.9%-97.8%)
- 95% CI covers the true effect, Welch: 95.0% (95% MC interval 94.4%-95.6%)
- 95% CI covers the true effect, CUPED: 94.7% (95% MC interval 94.1%-95.3%)
- Average variance reduction from CUPED: 49.0% (theory: rho^2 = 49%)

## Sample Ratio Mismatch check (threshold p < 0.001)
- False alarms on a fair 50/50 split of 100,000 users (target 0.1%): 0.0% (95% MC interval 0.0%-0.1%)
- Detection of a broken 49/51 split: 99.8% (95% MC interval 99.6%-99.9%)
