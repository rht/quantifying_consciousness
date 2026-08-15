import numpy as np
import pytest

from candle.lz76 import lz76_complexity, lz76_normalized


def test_empty_and_single():
    assert lz76_complexity("") == 0
    assert lz76_complexity("0") == 1
    assert lz76_complexity([1]) == 1


def test_all_zeros_minimal():
    # "0" | "000...0" -> exactly 2 phrases for any n >= 2
    for n in (2, 5, 64, 1000):
        assert lz76_complexity("0" * n) == 2
        assert lz76_complexity(np.zeros(n, dtype=np.uint8)) == 2


def test_all_ones_minimal():
    assert lz76_complexity("1" * 100) == 2


def test_alternating():
    # "0" | "1" | "0101..." -> 3 phrases
    for n_rep in (2, 8, 500):
        assert lz76_complexity("01" * n_rep) == 3


def test_period_two_symbols_agnostic():
    assert lz76_complexity([3, 7] * 50) == 3


def test_random_iid_near_maximal():
    # c(n) -> n / log2(n) for iid uniform bits; normalized value -> 1
    # (from above, slowly). Wide tolerance for finite n.
    rng = np.random.default_rng(0)
    s = rng.integers(0, 2, size=10_000)
    cn = lz76_normalized(s)
    assert 0.8 < cn < 1.3


def test_random_more_complex_than_structured():
    rng = np.random.default_rng(1)
    n = 4096
    rand = rng.integers(0, 2, size=n)
    periodic = np.tile([0, 1, 1, 0], n // 4)
    assert lz76_complexity(rand) > 5 * lz76_complexity(periodic)


def test_prefix_monotone_nondecreasing():
    rng = np.random.default_rng(2)
    s = rng.integers(0, 2, size=512)
    prev = 0
    for n in (16, 64, 256, 512):
        c = lz76_complexity(s[:n])
        assert c >= prev
        prev = c


def test_str_and_array_agree():
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, size=257)
    assert lz76_complexity(bits) == lz76_complexity("".join(map(str, bits)))
