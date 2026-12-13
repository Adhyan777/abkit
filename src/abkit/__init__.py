"""abkit: a simulation-validated A/B testing toolkit."""

from .stats import TestResult, proportion_test, mean_test
from .srm import SRMResult, srm_check
from .cuped import cuped_adjust, cuped_test
from .power import (
    sample_size_proportion,
    sample_size_mean,
    mde_proportion,
    mde_mean,
)
from .sequential import obf_boundaries, sequential_decision, simulate_peeking
from .multiple import adjust_pvalues, reject
from .bayesian import BayesResult, beta_binomial_test, normal_mean_test

__all__ = [
    "TestResult",
    "proportion_test",
    "mean_test",
    "SRMResult",
    "srm_check",
    "cuped_adjust",
    "cuped_test",
    "sample_size_proportion",
    "sample_size_mean",
    "mde_proportion",
    "mde_mean",
    "obf_boundaries",
    "sequential_decision",
    "simulate_peeking",
    "adjust_pvalues",
    "reject",
    "BayesResult",
    "beta_binomial_test",
    "normal_mean_test",
]

__version__ = "1.0.0"
