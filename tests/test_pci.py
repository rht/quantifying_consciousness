import numpy as np
import pytest

from candle.pci import (
    binarize,
    casali_pci,
    casali_scan,
    common_grid,
    common_grid_pci,
    delta_matrix,
    null_threshold,
    pci_from_traces,
    shuffle_pci,
)


def test_delta_matrix_basic():
    h_clean = np.zeros((4, 8, 16), dtype=np.float16)
    h_pert = h_clean.copy()
    h_pert[2, 3, :] = 1.0
    d = delta_matrix(h_clean, h_pert)
    assert d.shape == (4, 8)
    assert d[2, 3] == pytest.approx(4.0)  # sqrt(16)
    assert d.sum() == pytest.approx(4.0)


def test_delta_matrix_shape_mismatch():
    with pytest.raises(ValueError):
        delta_matrix(np.zeros((2, 3, 4)), np.zeros((2, 3, 5)))


def test_null_threshold_percentile():
    null = np.zeros((200, 3, 5), dtype=np.float32)
    null[:, 1, 2] = np.arange(200)
    th = null_threshold(null, q=99.0)
    assert th.shape == (3, 5)
    assert th[1, 2] == pytest.approx(197.01)
    assert th[0, 0] == 0.0


def test_binarize_per_cell():
    delta = np.array([[1.0, 5.0], [5.0, 1.0]])
    theta = np.array([[2.0, 2.0], [8.0, 0.5]])
    B = binarize(delta, theta)
    assert B.tolist() == [[0, 1], [0, 1]]


def test_casali_scan_time_major():
    B = np.array([[1, 2], [3, 4]])  # layers x time
    assert casali_scan(B).tolist() == [1, 3, 2, 4]  # tau=0 col first


def test_pci_zero_matrix_is_zero():
    pci, p = casali_pci(np.zeros((10, 20), dtype=np.uint8))
    assert pci == 0.0 and p == 0.0


def test_pci_full_matrix_is_zero():
    pci, p = casali_pci(np.ones((10, 20), dtype=np.uint8))
    assert pci == 0.0 and p == 1.0


def test_pci_random_near_one():
    rng = np.random.default_rng(0)
    B = rng.integers(0, 2, size=(64, 256))
    pci, p = casali_pci(B)
    assert 0.4 < p < 0.6
    assert 0.7 < pci < 1.3


def test_pci_structured_below_random():
    # Same extent p=0.5, trivially structured: bottom half of layers all 1.
    L, T = 64, 256
    B_struct = np.zeros((L, T), dtype=np.uint8)
    B_struct[: L // 2] = 1
    pci_s, p_s = casali_pci(B_struct)
    rng = np.random.default_rng(1)
    pci_r, _ = casali_pci(rng.integers(0, 2, size=(L, T)))
    assert p_s == pytest.approx(0.5)
    assert pci_s < 0.15 * pci_r  # extent identical, complexity dissociates


def test_pci_sparse_simple_response_small():
    # A single responding layer-band: high extent locally but low complexity.
    B = np.zeros((32, 64), dtype=np.uint8)
    B[10, :] = 1
    pci, p = casali_pci(B)
    assert 0 < p < 0.1
    assert pci < 0.3


def test_pci_from_traces_end_to_end():
    rng = np.random.default_rng(2)
    L, T, D = 6, 32, 24
    h_clean = rng.normal(size=(L, T, D)).astype(np.float16)
    h_pert = h_clean.copy()
    h_pert[3:, 10:, :] += rng.normal(scale=2.0, size=(3, 22, D)).astype(np.float16)
    theta = np.full((L, T), 1.0, dtype=np.float32)
    out = pci_from_traces(h_clean, h_pert, theta, prediv_t=10)
    assert set(out) >= {"pci", "mean_B", "pci_prediv", "mean_B_prediv", "delta_mean"}
    assert 0.0 <= out["pci"] <= 1.5
    assert out["mean_B"] > 0.2
    # nothing perturbed before offset 10 -> pre-divergence extent 0, pci 0
    assert out["mean_B_prediv"] == 0.0
    assert out["pci_prediv"] == 0.0


def test_pci_from_traces_no_prediv():
    h = np.zeros((3, 8, 4), dtype=np.float16)
    out = pci_from_traces(h, h, np.ones((3, 8)), prediv_t=None)
    assert out["pci"] == 0.0
    assert np.isnan(out["pci_prediv"])


# ---------- shuffle-surrogate normalization ----------


def test_shuffle_pci_noise_near_one():
    # iid-random B is its own shuffle null -> PCI_ss ~= 1 regardless of size.
    rng = np.random.default_rng(3)
    for shape in [(6, 64), (32, 64)]:
        B = rng.integers(0, 2, size=shape, dtype=np.uint8)
        out = shuffle_pci(B, n_shuffles=20, seed=0)
        assert 0.9 < out["pci_ss"] < 1.1, shape


def test_shuffle_pci_noise_near_one_sparse():
    # size-invariance must hold at realistic sparse p (~0.05), where the raw
    # Casali normalization is most size-biased.
    rng = np.random.default_rng(4)
    vals = []
    for shape in [(6, 64), (32, 64)]:
        B = (rng.random(size=shape) < 0.05).astype(np.uint8)
        out = shuffle_pci(B, n_shuffles=20, seed=0)
        vals.append(out["pci_ss"])
        assert 0.85 < out["pci_ss"] < 1.15, shape
    assert abs(vals[0] - vals[1]) < 0.15


def test_shuffle_pci_structured_below_one():
    # Block-structured B at p=0.5: far more compressible than its shuffles.
    B = np.zeros((16, 64), dtype=np.uint8)
    B[:8] = 1
    out = shuffle_pci(B, n_shuffles=20, seed=0)
    assert out["pci_ss"] < 0.25
    assert out["c_obs"] < out["c_shuf_mean"]


def test_shuffle_pci_degenerate_zero():
    assert shuffle_pci(np.zeros((4, 8), dtype=np.uint8))["pci_ss"] == 0.0
    assert shuffle_pci(np.ones((4, 8), dtype=np.uint8))["pci_ss"] == 0.0


def test_shuffle_pci_modes_preserve_marginals():
    rng = np.random.default_rng(5)
    B = (rng.random(size=(8, 32)) < 0.3).astype(np.uint8)
    for mode in ("full", "row", "col"):
        out = shuffle_pci(B, n_shuffles=5, seed=1, mode=mode)
        assert 0.0 < out["pci_ss"] < 1.5
    with pytest.raises(ValueError):
        shuffle_pci(B, mode="diagonal")


def test_shuffle_pci_deterministic_given_seed():
    rng = np.random.default_rng(6)
    B = (rng.random(size=(8, 32)) < 0.2).astype(np.uint8)
    a = shuffle_pci(B, n_shuffles=10, seed=42)
    b = shuffle_pci(B, n_shuffles=10, seed=42)
    assert a == b


# ---------- common-grid variant ----------


def test_common_grid_identity_when_equal():
    B = np.arange(6 * 10).reshape(6, 10)
    assert np.array_equal(common_grid(B, 6), B)


def test_common_grid_endpoints_and_shape():
    B = np.arange(32)[:, None] * np.ones((1, 4), dtype=int)
    G = common_grid(B, 6)
    assert G.shape == (6, 4)
    assert G[0, 0] == 0 and G[-1, 0] == 31  # endpoints included
    assert np.all(np.diff(G[:, 0]) > 0)  # strictly increasing depths


def test_common_grid_too_few_layers_raises():
    with pytest.raises(ValueError):
        common_grid(np.zeros((4, 8)), 6)


def test_common_grid_pci_removes_size_bias_for_noise():
    # iid-noise matrices of different L score very differently under raw
    # Casali normalization (finite-size LZ bias) but nearly identically on
    # the common grid -- the whole point of the variant.
    rng = np.random.default_rng(7)
    p = 0.15
    pcis = []
    for L in (6, 32):
        vals = [
            common_grid_pci((rng.random(size=(L, 64)) < p).astype(np.uint8), 6)[0]
            for _ in range(20)
        ]
        pcis.append(np.mean(vals))
    assert abs(pcis[0] - pcis[1]) < 0.08
