"""LLM-PCI: Perturbational Complexity Index head (Casali et al. 2013 port).

Pipeline (PLAN section 4):
  1. Delta[l, tau] = || h_pert[l, tau] - h_clean[l, tau] ||_2   (per trial)
  2. B[l, tau] = Delta > theta(l, tau)      (theta from the sham-pulse null)
  3. c = LZ76 over B scanned Casali-style (spatial concat per timestep,
     scanned temporally, i.e. time-major order)
  4. PCI = c / ( L*T * H(p) / log2(L*T) ),  p = mean(B), H = binary entropy

All functions are numpy-only so this module is testable without torch.
"""

from __future__ import annotations

import numpy as np

from candle.lz76 import lz76_complexity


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


def casali_pci(B: np.ndarray) -> tuple[float, float]:
    """Casali-normalized PCI of a binary matrix B [L, T].

    Returns (pci, p) where p = mean(B) is the response extent.
    PCI = c_LZ(B) / ( L*T * H(p) / log2(L*T) ).
    Degenerate matrices (all-0 or all-1: H(p)=0) return PCI = 0.0 --
    a response that is absent or spatially trivial has no complexity.
    """
    B = np.asarray(B)
    if B.ndim != 2:
        raise ValueError("B must be 2-D [n_layers, T]")
    n = B.size
    p = float(B.mean())
    if p <= 0.0 or p >= 1.0 or n < 2:
        return 0.0, p
    h = -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)
    c = lz76_complexity(casali_scan(B))
    pci = float(c * np.log2(n) / (n * h))
    return pci, p


def shuffle_pci(
    B: np.ndarray,
    n_shuffles: int = 20,
    seed: int = 0,
    mode: str = "full",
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


def common_grid_pci(B: np.ndarray, n_layers_out: int = 6) -> tuple[float, float]:
    """Casali-normalized PCI on the fixed-size common layer grid.

    All models are scored on identical matrix shapes [n_layers_out, T], so
    the finite-size LZ bias is equal across models and cancels in comparison.
    Returns (pci, p) as in casali_pci.
    """
    return casali_pci(common_grid(B, n_layers_out))


def pci_from_traces(
    h_clean: np.ndarray,
    h_pert: np.ndarray,
    theta: np.ndarray,
    prediv_t: int | None = None,
) -> dict:
    """Full per-trial PCI pipeline. Returns a dict of scalars.

    prediv_t : index of the first diverged token (offset units), or None.
      When given, also computes PCI restricted to offsets < prediv_t
      (PLAN section 9: report full-window and pre-divergence PCI).
    """
    delta = delta_matrix(h_clean, h_pert)
    B = binarize(delta, theta)
    pci, extent = casali_pci(B)
    out = {"pci": pci, "mean_B": extent, "delta_mean": float(delta.mean())}
    if prediv_t is not None and prediv_t >= 2:
        pci_pre, extent_pre = casali_pci(B[:, :prediv_t])
        out["pci_prediv"] = pci_pre
        out["mean_B_prediv"] = extent_pre
    else:
        out["pci_prediv"] = float("nan")
        out["mean_B_prediv"] = float("nan")
    return out
