import numpy as np
import pytest

from candle.pci import (
    binarize,
    casali_pci,
    casali_scan,
    delta_matrix,
    null_threshold,
    pci_from_traces,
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
