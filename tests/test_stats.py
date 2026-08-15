import numpy as np
import pytest

from candle.stats import bootstrap_ci


def test_bootstrap_ci_basic():
    rng = np.random.default_rng(0)
    vals = rng.normal(loc=0.5, scale=0.1, size=40)
    mean, lo, hi = bootstrap_ci(vals, n_boot=2000, seed=1)
    assert lo <= mean <= hi
    assert mean == pytest.approx(vals.mean())
    assert hi - lo < 0.15


def test_bootstrap_ci_single_value():
    mean, lo, hi = bootstrap_ci([0.3])
    assert mean == lo == hi == 0.3


def test_bootstrap_ci_empty_and_nan():
    assert all(np.isnan(bootstrap_ci([])))
    mean, lo, hi = bootstrap_ci([np.nan, 1.0, 1.0])
    assert mean == 1.0


def test_bootstrap_ci_deterministic_seed():
    vals = [0.1, 0.5, 0.9, 0.3]
    assert bootstrap_ci(vals, seed=7) == bootstrap_ci(vals, seed=7)
