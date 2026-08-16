"""LLM-PCI: Perturbational Complexity Index head (Casali et al. 2013 port).

Pipeline (PLAN section 4):
  1. Delta[l, tau] = || h_pert[l, tau] - h_clean[l, tau] ||_2   (per trial)
  2. B[l, tau] = Delta > theta(l, tau)      (theta from the sham-pulse null)
  3. c = LZ76 over B scanned Casali-style (spatial concat per timestep,
     scanned temporally, i.e. time-major order)
  4. PCI = c / ( L*T * H(p) / log2(L*T) ),  p = mean(B), H = binary entropy
     -- computed only if the response is significant (p >= p_min); see the
     "Response-significance gate" block below.

All functions are numpy-only so this module is testable without torch.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from candle.lz76 import lz76_complexity

# ---------------------------------------------------------------------------
# Response-significance gate (Casali et al. 2013 precedent)
# ---------------------------------------------------------------------------
# Casali et al. computed PCI only for sessions in which the TMS-evoked
# potential contained a *significant* response (post-stimulus activity tested
# against the pre-stimulus baseline distribution). Our port needs the same
# gate for a purely arithmetic reason on top of the methodological one: the
# Casali denominator L*T*H(p)/log2(L*T) -> 0 as p -> 0, so PCI = c/0 blows up
# rather than flooring. With a handful of suprathreshold cells c_LZ is still
# ~4-6 while n*H(p) ~ log2(n), so PCI *inflates* far above 1 precisely where
# it should floor -- which would let a "brain-dead" control outscore an awake
# model. (Empirically this regime is reached only by the 6x64 pythia-70m
# matrices in the stored runs; see results/pci_floor_guard.md.)
# Measured on 24x64 matrices with cells placed at random: PCI = 3.17 at 1
# active cell, 2.24 at 2, 1.40 at 5, 1.13 at 15, and only settles at ~1.0 for
# >= 20-30 active cells. A gate that requires the response to be statistically
# significant lands in the same place, which is why one constant serves both
# purposes.
#
# PCI_NULL_ALPHA is the nominal per-cell false-positive rate implied by the
# sham-null threshold used throughout this repo: theta = 99th percentile of
# the sham-pulse delta distribution (jobs/run_pci.py, jobs/run_anesthesia.py
# both call null_threshold(..., q=99.0)), so under "no evoked response" each
# cell of B fires with probability 0.01 by construction.
PCI_NULL_ALPHA = 0.01
# PCI_GATE_LEVEL is the matrix-level false-positive rate of the gate itself:
# we require the count of suprathreshold cells to exceed what the sham null
# produces by chance with probability >= 1 - PCI_GATE_LEVEL.
PCI_GATE_LEVEL = 0.01
#
# Known limitation (measured, logged in results/pci_floor_guard.md): the
# binomial tail assumes independent cells, but B's cells are strongly
# correlated across adjacent layers and offsets. On the stored sham nulls the
# count of suprathreshold cells is heavily over-dispersed relative to
# Binomial(n, 0.01) -- e.g. pythia-410m, n = 1536: empirical sham mean 16.9,
# sd 16.2, 99th pct 69, versus binomial sd 3.9 and s_crit 26. So this gate is
# *anticonservative*: it is a floor guard, not a calibrated significance test.
# A correlation-aware gate would use the empirical sham quantile of the cell
# count instead; that is a separate (larger) soundness question, since it
# would reject most trials in every condition of the current protocol.


def _binom_sf(n: int, alpha: float, s: int) -> float:
    """P(Binomial(n, alpha) >= s), computed in log space (stdlib only)."""
    if s <= 0:
        return 1.0
    if s > n:
        return 0.0
    lg = math.lgamma
    la, lb = math.log(alpha), math.log1p(-alpha)
    ln_n1 = lg(n + 1)
    total = 0.0
    for k in range(s, n + 1):
        lp = ln_n1 - lg(k + 1) - lg(n - k + 1) + k * la + (n - k) * lb
        if lp < -745.0 and k > s:
            break  # underflow: remaining terms cannot move the sum
        total += math.exp(lp)
    return min(total, 1.0)


@lru_cache(maxsize=None)
def min_significant_cells(n: int, alpha: float = PCI_NULL_ALPHA,
                          level: float = PCI_GATE_LEVEL) -> int:
    """Smallest active-cell count s with P(Binomial(n, alpha) >= s) < level.

    n     : number of cells in the scored matrix (L*T -- note this is the
            matrix actually scored, so the common-grid and pre-divergence
            variants get their own, smaller, gates).
    alpha : per-cell false-positive rate of the binarization threshold.
    level : matrix-level false-positive rate of the gate.

    Reference values at alpha = 0.01, level = 0.01:
      n =  384 (6x64  common grid) -> 10 cells (p_min = 0.0260)
      n = 1536 (24x64 pythia-410m) -> 26 cells (p_min = 0.0169)
      n = 2048 (32x64 pythia-2.8b) -> 33 cells (p_min = 0.0161)
    """
    if n < 1:
        return 1
    s = 1
    while s <= n and _binom_sf(n, alpha, s) >= level:
        s += 1
    return s


def pci_p_min(n: int, alpha: float = PCI_NULL_ALPHA,
              level: float = PCI_GATE_LEVEL) -> float:
    """Minimum response extent p for PCI to be defined on an n-cell matrix."""
    return min_significant_cells(n, alpha, level) / float(n) if n > 0 else 1.0


def delta_matrix(h_clean: np.ndarray, h_pert: np.ndarray) -> np.ndarray:
    """L2 distance over d_model between aligned traces.

    h_clean, h_pert : [n_layers, T, d_model] (any float dtype; upcast to f32).
    Returns Delta : [n_layers, T] float32.

    Traces stay position-aligned even when token streams diverge; divergence
    is downstream effect (do NOT re-align by content).
    """
    a = np.asarray(h_clean, dtype=np.float32)
    b = np.asarray(h_pert, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return np.linalg.norm(b - a, axis=-1)


def null_threshold(null_deltas: np.ndarray, q: float = 99.0) -> np.ndarray:
    """Per-(layer, offset) threshold from sham-pulse null deltas.

    null_deltas : [n_null, n_layers, T]  (sham trials pooled over draws and,
    optionally, prompts). Returns theta : [n_layers, T] = q-th percentile.
    Per-cell thresholding is required because residual norms grow with depth
    (PLAN section 9: never a global constant).
    """
    null_deltas = np.asarray(null_deltas, dtype=np.float32)
    if null_deltas.ndim != 3:
        raise ValueError("null_deltas must be [n_null, n_layers, T]")
    return np.percentile(null_deltas, q, axis=0)


def binarize(delta: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """B[l, tau] = 1 where delta exceeds the per-cell null threshold."""
    return (np.asarray(delta) > np.asarray(theta)).astype(np.uint8)


def casali_scan(B: np.ndarray) -> np.ndarray:
    """Flatten B [L, T] time-major: all layers at tau=0, then tau=1, ..."""
    return np.asarray(B).T.ravel()


def casali_pci(B: np.ndarray, p_min: float | None = None,
               undefined: float = 0.0) -> tuple[float, float]:
    """Casali-normalized PCI of a binary matrix B [L, T], with a floor guard.

    Returns (pci, p) where p = mean(B) is the response extent.
    PCI = c_LZ(B) / ( L*T * H(p) / log2(L*T) ).

    Guards
    ------
    * Degenerate matrices (all-0 or all-1: H(p)=0) return PCI = 0.0 --
      a response that is absent or spatially trivial has no complexity.
    * **Significant-response gate.** If the response extent is below
      ``p_min`` the index is *undefined*, not small: the denominator
      n*H(p) -> 0 faster than c_LZ does, so the ratio blows up and a
      "brain-dead" matrix scores 2-3x higher than an awake one. Casali
      et al. 2013 avoided this by computing PCI only when the evoked
      response was significant against the pre-stimulus baseline; we port
      that gate directly (see PCI_NULL_ALPHA / min_significant_cells).

    p_min : None (default) -> pci_p_min(B.size), the extent at which the
      count of suprathreshold cells becomes significant against the sham
      null that defined the binarization threshold. Pass 0.0 to disable
      the gate (pre-guard behaviour), or an explicit float to override.
    undefined : value returned when the gate fires. Default 0.0, i.e. the
      index *floors* rather than going NaN. Rationale: 0.0 is already what
      the degenerate p=0 case returns, and it keeps trial means and
      bootstraps finite (NaN would silently delete whole prompts from
      aggregations that are not NaN-aware).

      **Caveat for group means.** Flooring re-couples extent and
      complexity: a condition with lower p floors more often and so gets a
      lower mean PCI *by construction*, which is exactly the confound the
      extent/complexity dissociation is supposed to avoid. Measured on the
      stored runs this inverts the P2 contrast (random-init has the
      largest extent, hence the fewest gated trials, and overtakes its
      trained twin) and roughly doubles the apparent anesthesia
      dose-response. For any aggregate over trials, prefer the strict
      Casali reading -- ``undefined=float("nan")`` plus NaN-aware
      averaging, i.e. *exclude* insignificant trials and report the
      gate-pass rate alongside the index, as Casali et al. do. See
      results/pci_floor_guard.md for both variants on every stored run.
    """
    B = np.asarray(B)
    if B.ndim != 2:
        raise ValueError("B must be 2-D [n_layers, T]")
    n = B.size
    p = float(B.mean())
    if p <= 0.0 or p >= 1.0 or n < 2:
        return 0.0, p
    if p_min is None:
        p_min = pci_p_min(n)
    if p < p_min:
        return float(undefined), p
    h = -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)
    c = lz76_complexity(casali_scan(B))
    pci = float(c * np.log2(n) / (n * h))
    return pci, p


def shuffle_pci(
    B: np.ndarray,
    n_shuffles: int = 20,
    seed: int = 0,
    mode: str = "full",
    p_min: float | None = 0.0,
    undefined: float = 0.0,
) -> dict:
    """Shuffle-surrogate-normalized PCI: PCI_ss = c_LZ(B) / mean_i c_LZ(pi_i(B)).

    Motivation: Casali's analytic normalization L*T*H(p)/log2(L*T) is an
    *asymptotic* upper bound on c_LZ; for finite matrices LZ76 has a strong
    size-dependent bias (small sequences sit far below the bound), so raw
    Casali-normalized PCI is not comparable across models with different
    n_layers. Normalizing by the *empirical* complexity of shuffled surrogates
    of B itself cancels the finite-size bias exactly, because numerator and
    denominator share n = L*T and p.

    Shuffle mode -- why "full" is the principled default:
      The surrogate must answer "how complex is B relative to a maximally
      unstructured matrix of identical size and identical number of active
      cells?"  A full permutation of all L*T cells is exactly that null: it
      preserves n and p and destroys everything else, so the ratio isolates
      spatiotemporal structure from finite-size LZ bias. Marginal-preserving
      shuffles ("row": permute within each layer, preserving per-layer rates;
      "col": permute within each time-slice, preserving the temporal activity
      envelope) condition the null on the marginals -- but *which* layers
      respond and *when* activity peaks is itself part of the evoked
      response's organization that PCI is supposed to credit; conditioning on
      it silently subtracts real signal from the score. They are kept as
      diagnostics only. Precedent: Schartner et al. 2015 (PLoS ONE) normalize
      multichannel Lempel-Ziv (LZc) by exactly this kind of shuffled
      surrogate for EEG under propofol.

    Interpretation: iid-noise-like B -> PCI_ss ~= 1 by construction;
    structured (compressible) propagation -> PCI_ss < 1; values slightly > 1
    are chance-level anti-compressibility. Degenerate B (p in {0,1}) -> 0.0.

    Significance gate: OFF by default (p_min=0.0), unlike casali_pci. The
    guard there exists because the analytic denominator n*H(p) collapses as
    p -> 0; the shuffle surrogate shares n and p with the numerator exactly,
    so PCI_ss stays bounded near 1 no matter how sparse B is and there is no
    blow-up to guard against. Pass p_min=None to opt in to the same
    Casali "significant response required" gate anyway (see casali_pci) --
    used as a sensitivity check, not as the default index definition.

    Returns dict with pci_ss, p, c_obs, c_shuf_mean, c_shuf_std.
    """
    B = np.asarray(B)
    if B.ndim != 2:
        raise ValueError("B must be 2-D [n_layers, T]")
    if mode not in ("full", "row", "col"):
        raise ValueError(f"unknown shuffle mode {mode!r}")
    p = float(B.mean())
    out = dict(pci_ss=0.0, p=p, c_obs=0, c_shuf_mean=float("nan"),
               c_shuf_std=float("nan"))
    if p <= 0.0 or p >= 1.0 or B.size < 2:
        return out
    gate = pci_p_min(B.size) if p_min is None else p_min
    if p < gate:
        out["pci_ss"] = float(undefined)
        return out
    c_obs = lz76_complexity(casali_scan(B))
    rng = np.random.default_rng(seed)
    c_shuf = np.empty(n_shuffles, dtype=np.float64)
    for i in range(n_shuffles):
        if mode == "full":
            S = rng.permutation(B.ravel()).reshape(B.shape)
        elif mode == "row":  # permute within each layer row (over time)
            S = np.stack([rng.permutation(row) for row in B])
        else:  # "col": permute within each time-slice (over layers)
            S = np.stack([rng.permutation(col) for col in B.T]).T
        c_shuf[i] = lz76_complexity(casali_scan(S))
    out.update(c_obs=int(c_obs), c_shuf_mean=float(c_shuf.mean()),
               c_shuf_std=float(c_shuf.std()))
    out["pci_ss"] = float(c_obs / c_shuf.mean()) if c_shuf.mean() > 0 else 0.0
    return out


def common_grid(B: np.ndarray, n_layers_out: int = 6) -> np.ndarray:
    """Subsample the layer axis of B [L, T] to a fixed n_layers_out grid.

    Rows are picked at evenly spaced depth fractions (endpoints included),
    so every model is represented by the same relative depths. Subsampling
    (rather than interpolating or OR-pooling layer bands) is the principled
    choice for a binary significance matrix: each surviving cell is still a
    single (layer, tau) response judged against its own per-cell null
    threshold, with unchanged marginal statistics -- whereas OR-pooling k
    layers per band inflates p by an L-dependent amount (big models pool
    more layers per band), re-introducing exactly the cross-model confound
    this variant exists to remove, and interpolation destroys binarity.
    Identity when L == n_layers_out.
    """
    B = np.asarray(B)
    if B.ndim != 2:
        raise ValueError("B must be 2-D [n_layers, T]")
    L = B.shape[0]
    if L < n_layers_out:
        raise ValueError(f"n_layers={L} < n_layers_out={n_layers_out}")
    idx = np.round(np.linspace(0, L - 1, n_layers_out)).astype(int)
    return B[idx]


def common_grid_pci(B: np.ndarray, n_layers_out: int = 6,
                    p_min: float | None = None,
                    undefined: float = 0.0) -> tuple[float, float]:
    """Casali-normalized PCI on the fixed-size common layer grid.

    All models are scored on identical matrix shapes [n_layers_out, T], so
    the finite-size LZ bias is equal across models and cancels in comparison.
    Returns (pci, p) as in casali_pci.

    The significance gate is evaluated on the *subsampled* matrix (n =
    n_layers_out * T), which is the matrix actually scored -- subsampling
    the layer axis discards active cells, so a response that clears the
    gate on the full L x T matrix need not clear it on the grid.
    """
    return casali_pci(common_grid(B, n_layers_out), p_min=p_min,
                      undefined=undefined)


def pci_from_traces(
    h_clean: np.ndarray,
    h_pert: np.ndarray,
    theta: np.ndarray,
    prediv_t: int | None = None,
    p_min: float | None = None,
    undefined: float = 0.0,
) -> dict:
    """Full per-trial PCI pipeline. Returns a dict of scalars.

    prediv_t : index of the first diverged token (offset units), or None.
      When given, also computes PCI restricted to offsets < prediv_t
      (PLAN section 9: report full-window and pre-divergence PCI).
    p_min / undefined : significance gate, see casali_pci. The default
      (p_min=None) sizes the gate separately for the full window and the
      pre-divergence window, since the latter has far fewer cells.
    """
    delta = delta_matrix(h_clean, h_pert)
    B = binarize(delta, theta)
    pci, extent = casali_pci(B, p_min=p_min, undefined=undefined)
    out = {"pci": pci, "mean_B": extent, "delta_mean": float(delta.mean())}
    if prediv_t is not None and prediv_t >= 2:
        pci_pre, extent_pre = casali_pci(B[:, :prediv_t], p_min=p_min,
                                         undefined=undefined)
        out["pci_prediv"] = pci_pre
        out["mean_B_prediv"] = extent_pre
    else:
        out["pci_prediv"] = float("nan")
        out["mean_B_prediv"] = float("nan")
    return out
