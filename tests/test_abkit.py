import math

import numpy as np
import pytest
from scipy import stats

from abkit import (
    cuped_adjust,
    cuped_test,
    mde_mean,
    mde_proportion,
    mean_test,
    proportion_test,
    sample_size_mean,
    sample_size_proportion,
    srm_check,
)
from abkit.simulate import revenue_experiment


# ---------- proportion_test ----------

def test_proportion_test_known_values():
    # 1000/10000 vs 1100/10000: pooled z = 0.01 / sqrt(.105*.895*2/10000)
    r = proportion_test(1000, 10_000, 1100, 10_000)
    z = 0.01 / math.sqrt(0.105 * 0.895 * 2 / 10_000)
    assert r.p_value == pytest.approx(2 * stats.norm.sf(z), rel=1e-9)
    assert r.abs_diff == pytest.approx(0.01)
    assert r.rel_lift == pytest.approx(0.10)
    assert r.abs_ci[0] < 0.01 < r.abs_ci[1]
    assert r.significant


def test_proportion_test_identical_groups():
    r = proportion_test(500, 5000, 500, 5000)
    assert r.p_value == pytest.approx(1.0)
    assert not r.significant


def test_proportion_test_zero_conversions():
    r = proportion_test(0, 100, 0, 100)
    assert r.p_value == 1.0


@pytest.mark.parametrize("args", [(5, 0, 5, 10), (11, 10, 5, 10), (-1, 10, 5, 10)])
def test_proportion_test_rejects_bad_input(args):
    with pytest.raises(ValueError):
        proportion_test(*args)


# ---------- mean_test ----------

def test_mean_test_matches_scipy_welch():
    rng = np.random.default_rng(0)
    a = rng.normal(10, 2, 400)
    b = rng.normal(10.5, 3, 500)
    r = mean_test(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-9)
    assert r.abs_diff == pytest.approx(b.mean() - a.mean())


def test_mean_test_needs_two_obs():
    with pytest.raises(ValueError):
        mean_test([1.0], [1.0, 2.0])


# ---------- SRM ----------

def test_srm_flags_imbalance():
    assert srm_check([50_600, 49_400]).mismatch


def test_srm_accepts_fair_split():
    assert not srm_check([50_050, 49_950]).mismatch


def test_srm_custom_ratio():
    # Planned 90/10 split observed correctly
    assert not srm_check([90_100, 9_900], expected_ratios=[0.9, 0.1]).mismatch
    # Same counts, but the plan was 50/50
    assert srm_check([90_100, 9_900]).mismatch


# ---------- CUPED ----------

def test_cuped_reduces_variance_by_rho_squared():
    d = revenue_experiment(100_000, rho=0.6, rng=np.random.default_rng(1))
    _, _, _, vr = cuped_adjust(d["y_c"], d["x_c"], d["y_t"], d["x_t"])
    assert vr == pytest.approx(0.36, abs=0.02)


def test_cuped_preserves_effect_estimate():
    d = revenue_experiment(50_000, rho=0.8, abs_effect=20, rng=np.random.default_rng(2))
    r, _ = cuped_test(d["y_c"], d["x_c"], d["y_t"], d["x_t"])
    # A single 95% CI misses the truth 5% of the time by design, so check the
    # estimate is within 4 standard errors instead (fails ~0.006% by chance).
    se = (r.abs_ci[1] - r.abs_ci[0]) / (2 * 1.96)
    assert abs(r.abs_diff - 20) < 4 * se
    plain = mean_test(d["y_c"], d["y_t"])
    width = lambda res: res.abs_ci[1] - res.abs_ci[0]
    assert width(r) < width(plain)


def test_cuped_shape_mismatch():
    with pytest.raises(ValueError):
        cuped_adjust([1, 2, 3], [1, 2], [1, 2], [1, 2])


# ---------- power ----------

def test_sample_size_proportion_reference():
    # Standard reference: baseline 10%, +10% relative (10% -> 11%), 80% power
    # is about 14,750 per group.
    n = sample_size_proportion(0.10, 0.10)
    assert 14_600 <= n <= 14_900


def test_sample_size_mean_formula():
    n = sample_size_mean(std=10, mde_abs=1)
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    assert n == math.ceil(2 * z**2 * 100)


def test_cuped_rho_shrinks_sample():
    assert sample_size_mean(10, 1, cuped_rho=0.7) == pytest.approx(
        sample_size_mean(10, 1) * 0.51, rel=0.01
    )


def test_mde_round_trips():
    n = sample_size_proportion(0.05, 0.08)
    assert mde_proportion(0.05, n) == pytest.approx(0.08, rel=0.01)
    n_m = sample_size_mean(25, 2)
    assert mde_mean(25, n_m) == pytest.approx(2, rel=0.01)
