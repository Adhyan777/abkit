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
]

__version__ = "0.1.0"
