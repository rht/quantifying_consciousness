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
