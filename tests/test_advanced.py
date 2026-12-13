import numpy as np
import pytest
from scipy import stats

from abkit import (
    adjust_pvalues,
    beta_binomial_test,
    normal_mean_test,
    obf_boundaries,
    reject,
    sequential_decision,
    simulate_peeking,
)


# ---------- sequential ----------

@pytest.mark.parametrize(
    "k, expected",
    [
        (1, [1.960]),
        (2, [2.797, 1.977]),
        (3, [3.471, 2.454, 2.004]),
        (5, [4.562, 3.226, 2.634, 2.281, 2.040]),
    ],
)
def test_obf_matches_published_tables(k, expected):
    # Jennison & Turnbull (2000), Table 2.3, alpha = 0.05 two-sided
    assert np.allclose(obf_boundaries(k), expected, atol=0.005)


def test_sequential_decision_stops_on_crossing():
    r = sequential_decision([1.0, 3.0], n_looks=3)
    assert r.stopped and r.stop_look == 2


def test_sequential_decision_continues():
    r = sequential_decision([2.5], n_looks=3)  # needs 3.47 at look 1
    assert not r.stopped
    assert "keep running" in r.summary()


def test_sequential_too_many_looks():
    with pytest.raises(ValueError):
        sequential_decision([1, 1, 1], n_looks=2)


def test_peeking_inflates_and_obf_fixes():
    res = simulate_peeking(20_000, 10, 0.1, 0.0, sims=3000, rng=np.random.default_rng(3))
    assert res["naive_peeking"] > 0.12
    assert abs(res["obrien_fleming"] - 0.05) < 0.015


# ---------- multiple testing ----------

P = [0.01, 0.04, 0.03, 0.005, 0.2]


def test_bonferroni():
    assert np.allclose(adjust_pvalues(P, "bonferroni"), [0.05, 0.2, 0.15, 0.025, 1.0])


def test_holm():
    assert np.allclose(adjust_pvalues(P, "holm"), [0.04, 0.09, 0.09, 0.025, 0.2])


def test_bh():
    assert np.allclose(adjust_pvalues(P, "bh"), [0.025, 0.05, 0.05, 0.025, 0.2])


def test_holm_at_least_as_powerful_as_bonferroni():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.uniform(0, 0.1, 8)
        assert (reject(p, method="holm") >= reject(p, method="bonferroni")).all()


def test_multiple_bad_method():
    with pytest.raises(ValueError):
        adjust_pvalues(P, "magic")


# ---------- Bayesian ----------

def test_beta_binomial_symmetric_when_equal():
    r = beta_binomial_test(500, 5000, 500, 5000)
    assert r.prob_b_better == pytest.approx(0.5, abs=0.01)
    assert r.expected_loss_ship_b == pytest.approx(r.expected_loss_keep_a, rel=0.05)


def test_beta_binomial_clear_winner():
    r = beta_binomial_test(5000, 50_000, 5400, 50_000)
    assert r.prob_b_better > 0.99
    assert r.lift_ci[0] > 0


def test_normal_mean_matches_closed_form():
    rng = np.random.default_rng(1)
    a, b = rng.normal(100, 20, 5000), rng.normal(101, 20, 5000)
    r = normal_mean_test(a, b)
    se = np.hypot(a.std(ddof=1) / np.sqrt(a.size), b.std(ddof=1) / np.sqrt(b.size))
    assert r.prob_b_better == pytest.approx(stats.norm.cdf((b.mean() - a.mean()) / se))
    # Loss identity: E[max(D,0)] - E[max(-D,0)] = E[D]
    assert r.expected_loss_keep_a - r.expected_loss_ship_b == pytest.approx(b.mean() - a.mean())


def test_obf_fast_path_matches_exact_values():
    # Values from the exact multivariate-normal solution (slow to compute)
    b10 = obf_boundaries(10)
    assert b10[-1] == pytest.approx(2.087, abs=0.006)
    assert b10[0] == pytest.approx(2.087 * np.sqrt(10), abs=0.02)
