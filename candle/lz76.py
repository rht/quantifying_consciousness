"""Lempel-Ziv 1976 complexity (exhaustive-history production count).

Implementation follows Kaspar & Schuster (1987), Phys. Rev. A 36:842.
The complexity c(S) is the number of phrases in the exhaustive production
parsing of the sequence S.

Known values (unit-tested):
  - all-zeros (n >= 2)        -> c = 2   ("0" | "000...0")
  - "01" repeated (n >= 4)    -> c = 3   ("0" | "1" | "0101...")
  - random iid binary         -> c ~ n / log2(n)  as n -> inf
"""

from __future__ import annotations

import numpy as np


def lz76_complexity(seq) -> int:
    """Number of phrases in the LZ76 exhaustive production parsing.

    Fast path: symbols are mapped to bytes and the Kaspar-Schuster
    reproducibility test ("does s[l:l+k] occur starting before l, overlap
    with the current phrase allowed?") becomes a single C-speed
    ``bytes.find(sub, 0, l + k - 1)`` call -- an occurrence fully inside
    ``s[0 : l+k-1]`` has start index <= l-1, which is exactly the K-S
    condition. ~1000x faster than the pure-Python scan for our matrix
    sizes; verified equivalent to the reference implementation
    (`_lz76_reference`) by unit test on random sequences.

    Parameters
    ----------
    seq : sequence of symbols (str, list, or 1-D array). Compared with ==.

    Returns
    -------
    int : c(S), the LZ76 phrase count. c("") = 0.
    """
    if isinstance(seq, np.ndarray) and seq.dtype != object:
        arr = seq.ravel()
        if arr.dtype.kind in "biu" and arr.size and (
                arr.min() >= 0 and arr.max() <= 255):
            s = arr.astype(np.uint8).tobytes()
        else:
            _, inv = np.unique(arr, return_inverse=True)
            if inv.max(initial=0) > 255:
                return _lz76_reference(seq)  # >256 symbols: rare, slow path
            s = inv.astype(np.uint8).tobytes()
    else:
        symbols = list(seq)
        codes = {}
        for x in symbols:
            codes.setdefault(x, len(codes))
        if len(codes) > 256:
            return _lz76_reference(seq)
        s = bytes(codes[x] for x in symbols)

    n = len(s)
    if n == 0:
        return 0
    c = 0
    l = 0
    while l < n:
        k = 1
        # longest k with s[l:l+k] reproducible from a start < l; the phrase
        # is that prefix plus one innovation symbol (or the truncated tail).
        while l + k <= n and s.find(s[l:l + k], 0, l + k - 1) != -1:
            k += 1
        c += 1
        l += k
    return c


def _lz76_reference(seq) -> int:
    """Reference Kaspar-Schuster scan (kept for equivalence testing)."""
    # plain Python list: scalar indexing is ~10x faster than numpy here,
    # and the Kaspar-Schuster loop is O(c * n) scalar comparisons.
    s = seq.tolist() if isinstance(seq, np.ndarray) else list(seq)
    n = len(s)
    if n == 0:
        return 0
    if n == 1:
        return 1
    c = 1  # first symbol is always a phrase
    l = 1  # start of the current phrase
    i = 0  # candidate match start in s[0 : l]
    k = 1  # current match length
    k_max = 1  # longest match found for this phrase so far
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:  # reached the end mid-copy: final phrase
                c += 1
                break
        else:
            k_max = max(k, k_max)
            i += 1
            if i == l:  # no earlier match extends: close the phrase
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c


def lz76_normalized(seq) -> float:
    """c(S) * log2(n) / n  -- tends to 1 for iid uniform binary sequences."""
    n = len(seq)
    if n < 2:
        return 0.0
    return lz76_complexity(seq) * np.log2(n) / n
