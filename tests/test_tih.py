"""TIH head tests: numpy/scipy-only (no torch needed)."""

import numpy as np
import pytest

from candle.tih import (
    bootstrap_curve_stat,
    exp_decay,
    fit_decay,
    kl_divergence,
    lam_stat,
    normalized_distance,
    tih50,
    tih50_stat,
)

TAU = np.arange(1, 64, dtype=np.float64)  # fits exclude tau=0 (direct effect)


# --------------------------------------------------------------------- #
# fit_decay
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("lam", [2.0, 8.0, 30.0])
def test_fit_recovers_known_lambda_exact(lam):
    d = exp_decay(TAU, 2.0, lam, 0.1)
    fit = fit_decay(TAU, d)
    assert not fit["flat"]
    assert abs(fit["lam"] - lam) / lam < 0.01
    assert abs(fit["A"] - 2.0) < 0.05
    assert abs(fit["c"] - 0.1) < 0.02
    assert fit["delta_aic"] > 0


def test_fit_recovers_known_lambda_noisy():
    rng = np.random.default_rng(0)
    d = exp_decay(TAU, 2.0, 8.0, 0.1) + rng.normal(0.0, 0.02, TAU.size)
    fit = fit_decay(TAU, d)
    assert not fit["flat"]
    assert 6.5 < fit["lam"] < 9.5
    assert fit["delta_aic"] > 0
    assert fit["r2"] > 0.95


def test_fit_flat_curve_flagged():
    rng = np.random.default_rng(1)
    d = 0.5 + rng.normal(0.0, 0.005, TAU.size)
    fit = fit_decay(TAU, d)
    assert fit["flat"]
    assert np.isnan(lam_stat(TAU, d))


def test_fit_zero_curve_flagged():
    fit = fit_decay(TAU, np.zeros_like(TAU))
    assert fit["flat"]


def test_fit_unresolvable_slow_decay_censored():
    d = exp_decay(TAU, 1.0, 500.0, 0.0)
    fit = fit_decay(TAU, d)
    assert fit["flat"] or fit["censored"]


def test_fit_too_few_points():
    fit = fit_decay([1, 2, 3], [1.0, 0.5, 0.3])
    assert fit["flat"] and np.isnan(fit["lam"])


# --------------------------------------------------------------------- #
# tih50
# --------------------------------------------------------------------- #


def test_tih50_known_half_life():
    tau = np.arange(64, dtype=np.float64)
    lam = 10.0
    y = np.exp(-tau / lam)
    r = tih50(tau, y)
    # analytic: y falls to 0.5*y(1) at tau = 1 + lam*ln2 ~= 7.931
    assert abs(r["tih50"] - (1.0 + lam * np.log(2.0))) < 0.05
    assert not r["censored"]
    assert abs(r["ref_value"] - np.exp(-0.1)) < 1e-12


def test_tih50_immediate_collapse():
    tau = np.arange(8, dtype=np.float64)
    y = np.array([5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    r = tih50(tau, y)
    assert 1.0 < r["tih50"] <= 2.0
    assert not r["censored"]


def test_tih50_censored_when_flat():
    tau = np.arange(16, dtype=np.float64)
    r = tih50(tau, np.full(16, 0.3))
    assert r["censored"]
    assert r["tih50"] == 15.0


def test_tih50_nan_when_no_response():
    tau = np.arange(16, dtype=np.float64)
    r = tih50(tau, np.zeros(16))
    assert np.isnan(r["tih50"])
    assert np.isnan(tih50_stat(tau, np.zeros(16)))


def test_tih50_requires_ref_on_grid():
    with pytest.raises(ValueError):
        tih50(np.arange(4.0) + 10.0, np.ones(4))


# --------------------------------------------------------------------- #
# kl_divergence / normalized_distance
# --------------------------------------------------------------------- #


def test_kl_zero_for_identical():
    logp = np.log(np.array([0.2, 0.3, 0.5]))
    assert abs(kl_divergence(logp, logp)) < 1e-12


def test_kl_known_value():
    logp = np.log(np.array([0.5, 0.5]))
    logq = np.log(np.array([0.9, 0.1]))
    expected = 0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1)
    assert abs(kl_divergence(logp, logq) - expected) < 1e-12
    assert kl_divergence(logp, logq) > 0


def test_normalized_distance_zero_and_scale():
    rng = np.random.default_rng(2)
    h = rng.normal(size=(16, 8))
    assert np.allclose(normalized_distance(h, h), 0.0)
    d = normalized_distance(h, h + 1.0, baseline=1.0)
    assert np.allclose(d, np.sqrt(8.0), atol=1e-5)
    # default baseline is the scalar median clean norm
    med = np.median(np.linalg.norm(h, axis=-1))
    assert np.allclose(normalized_distance(h, h + 1.0), np.sqrt(8.0) / med, atol=1e-5)


def test_normalized_distance_shape_mismatch():
    with pytest.raises(ValueError):
        normalized_distance(np.zeros((4, 3)), np.zeros((5, 3)))


# --------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------- #


def test_bootstrap_lam_ci_covers_truth():
    rng = np.random.default_rng(3)
    curves = np.stack([
        exp_decay(TAU, 2.0, 8.0, 0.1) + rng.normal(0.0, 0.03, TAU.size)
        for _ in range(8)
    ])
    out = bootstrap_curve_stat(curves, TAU, lam_stat, n_boot=200, seed=0)
    point, lo, hi = out["value"]
    assert 6.0 < point < 10.0
    assert lo <= point <= hi
    assert out["n_boot_ok"] > 150


def test_bootstrap_drops_nonfinite_rows():
    curves = np.stack([exp_decay(TAU, 2.0, 8.0, 0.1) for _ in range(4)])
    curves[1, 5] = np.nan
    out = bootstrap_curve_stat(curves, TAU, lam_stat, n_boot=50, seed=0)
    assert out["n_prompts"] == 3
