import numpy as np
import pytest

from candle.isi import (
    behavioral_extent,
    bootstrap_isi,
    broadcast_extent,
    default_k_grid,
    distal_layer_min,
    fit_linear,
    fit_logistic,
    ignition_latency,
    isi_from_curve,
    late_distal_mask,
    logistic4,
)

# ------------------------------------------------------------------ #
# Region geometry / extents
# ------------------------------------------------------------------ #


def test_distal_layer_min_deep_model():
    lm, fb = distal_layer_min(n_layers=24, pulse_layer=9)
    assert lm == 13 and fb is False


def test_distal_layer_min_shallow_fallback():
    # pythia-70m-like: 6 layers, pulse at 2 -> 2+4=6 >= 6 -> fallback 2+1=3
    lm, fb = distal_layer_min(n_layers=6, pulse_layer=2)
    assert lm == 3 and fb is True


def test_distal_layer_min_never_past_last_layer():
    lm, _ = distal_layer_min(n_layers=4, pulse_layer=3)
    assert lm <= 3


def test_late_distal_mask_geometry():
    mask, lm, fb = late_distal_mask(n_layers=16, T=32, pulse_layer=6, tau_min=8)
    assert mask.shape == (16, 32)
    assert lm == 10 and fb is False
    assert not mask[:10].any()  # proximal layers excluded
    assert not mask[:, :9].any()  # tau <= 8 excluded (strict tau > 8)
    assert mask[10:, 9:].all()


def test_broadcast_extent_counts_only_region():
    mask, lm, _ = late_distal_mask(8, 16, pulse_layer=2, tau_min=8)
    B = np.zeros((8, 16), dtype=np.uint8)
    B[0, 0] = 1  # outside region -> ignored
    assert broadcast_extent(B, mask) == 0.0
    B[lm:, 9:] = 1  # entire region
    assert broadcast_extent(B, mask) == 1.0


def test_broadcast_extent_shape_mismatch():
    with pytest.raises(ValueError):
        broadcast_extent(np.zeros((2, 2)), np.zeros((3, 3), dtype=bool))


def test_behavioral_extent():
    clean = np.array([5, 1, 2, 3, 4])
    same = clean.copy()
    assert behavioral_extent(clean, same) == 0.0
    alldiff = np.array([5, 9, 9, 9, 9])  # tau=0 pulse token excluded
    assert behavioral_extent(clean, alldiff) == 1.0
    half = np.array([5, 1, 2, 9, 9])
    assert behavioral_extent(clean, half) == pytest.approx(0.5)


def test_ignition_latency():
    B = np.zeros((12, 32), dtype=np.uint8)
    assert ignition_latency(B, layer_min=8) == -1
    B[3, 1] = 1  # proximal only -> still no distal ignition
    assert ignition_latency(B, layer_min=8) == -1
    B[9, 12] = 1
    B[10, 20] = 1
    assert ignition_latency(B, layer_min=8) == 12


# ------------------------------------------------------------------ #
# Fitting
# ------------------------------------------------------------------ #


def test_default_k_grid():
    k = default_k_grid()
    assert len(k) == 16
    assert k[0] == pytest.approx(0.05)
    assert k[-1] == pytest.approx(8.0)
    ratios = k[1:] / k[:-1]
    assert np.allclose(ratios, ratios[0])  # log-spaced


def test_fit_logistic_recovers_params():
    k = default_k_grid()
    x = np.log(k)
    true = (0.02, 0.9, 0.0, 0.15)
    y = logistic4(x, *true)
    (base, amp, x0, s), sse = fit_logistic(x, y)
    assert sse < 1e-6
    assert base == pytest.approx(0.02, abs=0.01)
    assert amp == pytest.approx(0.9, abs=0.02)
    assert x0 == pytest.approx(0.0, abs=0.05)
    assert s == pytest.approx(0.15, abs=0.02)


def test_fit_linear_exact():
    x = np.linspace(-3, 2, 16)
    (a, b), sse = fit_linear(x, 0.3 + 0.1 * x)
    assert a == pytest.approx(0.3)
    assert b == pytest.approx(0.1)
    assert sse < 1e-12


def test_sharp_sigmoid_high_isi_positive_delta_aic():
    """Synthetic ignition: sharp sigmoid must recover high ISI and
    strongly positive delta_aic (logistic favored)."""
    rng = np.random.default_rng(0)
    k = default_k_grid()
    x = np.log(k)
    E = logistic4(x, 0.02, 0.85, 0.2, 0.12) + rng.normal(0, 0.01, size=k.size)
    E = np.clip(E, 0.0, 1.0)
    out = isi_from_curve(k, E)
    assert out["delta_aic"] > 10.0
    assert out["isi"] > 4.0  # 1/s with s ~ 0.12 -> ~8
    assert out["k_mid"] == pytest.approx(np.exp(0.2), rel=0.5)
    assert out["amp"] > 0.5


def test_linear_curve_nonpositive_delta_aic():
    """Graded response: linear-in-ln(k) data must give delta_aic <= 0."""
    rng = np.random.default_rng(1)
    k = default_k_grid()
    x = np.log(k)
    E = 0.30 + 0.05 * x + rng.normal(0, 0.005, size=k.size)
    out = isi_from_curve(k, E)
    assert out["delta_aic"] <= 0.0


def test_flat_floor_curve_no_ignition():
    """Never leaves the floor (random-init prediction): tiny amp, linear
    model wins on parsimony."""
    rng = np.random.default_rng(2)
    k = default_k_grid()
    E = np.full(k.size, 0.01) + rng.normal(0, 0.002, size=k.size)
    out = isi_from_curve(k, np.clip(E, 0, 1))
    assert out["delta_aic"] <= 2.0  # no meaningful logistic advantage
    assert out["amp"] < 0.1 or not np.isfinite(out["amp"])


def test_isi_from_curve_replicated_points():
    """Per-trial replicated k values are handled."""
    rng = np.random.default_rng(3)
    k = np.repeat(default_k_grid(), 5)
    x = np.log(k)
    E = logistic4(x, 0.05, 0.8, 0.0, 0.2) + rng.normal(0, 0.02, size=k.size)
    out = isi_from_curve(k, np.clip(E, 0, 1))
    assert out["n_points"] == 80
    assert out["delta_aic"] > 0
    assert out["isi"] > 2.0


def test_isi_from_curve_too_few_points():
    out = isi_from_curve([0.1, 1.0], [0.0, 1.0])
    assert np.isnan(out["isi"]) and np.isnan(out["delta_aic"])


def test_bootstrap_isi_ci_brackets_point():
    rng = np.random.default_rng(4)
    k = default_k_grid()
    x = np.log(k)
    base = logistic4(x, 0.02, 0.85, 0.0, 0.15)
    curves = np.clip(
        base[None, :] + rng.normal(0, 0.02, size=(10, k.size)), 0, 1
    )
    out = bootstrap_isi(curves, k, n_boot=100, seed=0)
    isi, lo, hi = out["isi"]
    assert np.isfinite(isi) and lo <= isi <= hi
    assert out["delta_aic"][0] > 0
    assert out["n_prompts"] == 10
