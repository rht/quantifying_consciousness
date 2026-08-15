"""Anesthesia wrapper tests.

Numpy-only parts (head subsets, sliding-window geometry) run locally.
Torch-dependent wrapper tests build a tiny random-init GPTNeoX on CPU and
are importorskip-guarded (exercised in HF Jobs; the job runner re-asserts
the same gates on the real model at bf16 before measuring anything).
"""

import numpy as np
import pytest

from candle.anesthesia import (
    head_channel_indices,
    head_permutation,
    head_subsets,
    n_dropped,
    window_banned,
)

# --------------------------------------------------------------------- #
# numpy-only: head subsets
# --------------------------------------------------------------------- #


def test_n_dropped_rounding():
    assert n_dropped(16, 0.0) == 0
    assert n_dropped(16, 0.1) == 2
    assert n_dropped(16, 0.3) == 5
    assert n_dropped(16, 0.5) == 8
    assert n_dropped(16, 0.7) == 11
    assert n_dropped(16, 1.0) == 16
    with pytest.raises(ValueError):
        n_dropped(16, 1.5)


def test_head_subsets_counts_and_determinism():
    m = head_subsets(24, 16, 0.3, seed=0)
    assert m.shape == (24, 16)
    assert (m.sum(axis=1) == 5).all()
    assert np.array_equal(m, head_subsets(24, 16, 0.3, seed=0))
    assert not np.array_equal(m, head_subsets(24, 16, 0.3, seed=1))


def test_head_subsets_nested_across_doses():
    for p_lo, p_hi in [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.1, 0.7)]:
        lo = head_subsets(12, 16, p_lo, seed=7)
        hi = head_subsets(12, 16, p_hi, seed=7)
        # every head dropped at the lower dose is dropped at the higher
        assert not (lo & ~hi).any()


def test_head_subsets_vary_per_layer():
    m = head_subsets(24, 16, 0.5, seed=0)
    assert len({tuple(row) for row in m}) > 1


def test_head_permutation_rows_are_permutations():
    perm = head_permutation(5, 8, seed=3)
    for row in perm:
        assert sorted(row) == list(range(8))


def test_head_channel_indices():
    idx = head_channel_indices(np.array([0, 2]), head_size=4)
    assert idx.tolist() == [0, 1, 2, 3, 8, 9, 10, 11]
    assert head_channel_indices(np.array([]), head_size=4).size == 0


# --------------------------------------------------------------------- #
# numpy-only: sliding-window geometry
# --------------------------------------------------------------------- #


def test_window_banned_huge_window_is_noop():
    assert not window_banned(10, 10, 10).any()
    assert not window_banned(1, 64, 64).any()
    assert not window_banned(7, 20, 10**9).any()


def test_window_banned_w1_self_only():
    b = window_banned(4, 4, 1)
    # only the diagonal (self) is allowed among past positions
    for q in range(4):
        for kv in range(4):
            if kv < q:
                assert b[q, kv]
            else:
                assert not b[q, kv]  # self and future untouched


def test_window_banned_band():
    b = window_banned(6, 6, 2)  # self + 1 previous allowed
    for q in range(6):
        for kv in range(6):
            expected = (q - kv) >= 2
            assert b[q, kv] == expected


def test_window_banned_cached_generation_step():
    # single-query step at absolute position 9 (kv_len=10), window 3:
    # may attend positions 7, 8, 9
    b = window_banned(1, 10, 3)
    assert b.shape == (1, 10)
    assert b[0].tolist() == [True] * 7 + [False] * 3


def test_window_banned_rejects_bad_window():
    with pytest.raises(ValueError):
        window_banned(4, 4, 0)
