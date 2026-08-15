"""TIH: Temporal Integration Horizon head (PLAN section 6).

How long does a causal perturbation of internal state keep influencing
future computation, beyond what is recoverable from the visible context?
The KV-clamp protocol (engine.capture_ext, mode="clamp") teacher-forces the
clean token stream, so the visible context is identical to clean and the
only carrier of the pulse is the internal KV state. This module turns the
resulting per-trial curves into indices:

  D(tau)  = ||h_x[final_layer, tau] - h_ref[final_layer, tau]||_2 / baseline
  KL(tau) = KL( next-token dist of x || ref ) at offset tau

  fit  D(tau) ~ A * exp(-tau / lam) + c      ->  TIH = lam   (tokens)
  TIH50 = tau at which KL(tau) first falls to 50% of its tau=1 value
          (nonparametric twin, linear interpolation between offsets)

The clamped-vs-unclamped gap in lam quantifies internal vs output-laundered
temporal integration; the *clamped* lam is the index. tau=0 (the pulse
token itself, direct feedforward effect) is excluded from fits by the
caller: pass tau starting at 1.

All functions are numpy/scipy-only so this module is testable without
torch.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

# --------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------- #


def normalized_distance(
    h_ref: np.ndarray, h_x: np.ndarray, baseline: float | None = None
) -> np.ndarray:
    """D(tau): per-offset L2 distance between final-layer traces.

    h_ref, h_x : [T, d_model]. Normalized by a *scalar* baseline (default:
    median over tau of ||h_ref[tau]||), so normalization cannot distort the
    decay shape the way a per-tau norm profile would.
    """
    a = np.asarray(h_ref, dtype=np.float32)
    b = np.asarray(h_x, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected matching [T, d] traces, got {a.shape} vs {b.shape}")
    d = np.linalg.norm(b.astype(np.float64) - a.astype(np.float64), axis=-1)
    if baseline is None:
        baseline = float(np.median(np.linalg.norm(a.astype(np.float64), axis=-1)))
    return d / max(float(baseline), 1e-12)


def kl_divergence(logp: np.ndarray, logq: np.ndarray) -> np.ndarray:
    """KL(p || q) from log-probability arrays over the last axis (numpy
    twin of the in-engine computation, for tests and local re-analysis)."""
    logp = np.asarray(logp, dtype=np.float64)
    logq = np.asarray(logq, dtype=np.float64)
    return (np.exp(logp) * (logp - logq)).sum(axis=-1)


# --------------------------------------------------------------------- #
# Exponential-decay fit  ->  TIH = lam
# --------------------------------------------------------------------- #


def exp_decay(tau, A, lam, c):
    return A * np.exp(-np.asarray(tau, dtype=np.float64) / lam) + c


def _aic(sse: float, n: int, n_params: int) -> float:
    return n * np.log(max(sse, 1e-300) / n) + 2 * n_params


def fit_decay(tau: np.ndarray, d: np.ndarray, lam_max: float | None = None) -> dict:
    """Multi-start bounded fit of d(tau) ~ A * exp(-tau/lam) + c.

    Returns dict with:
      A, lam, c, sse, r2      : fit results (nan on failure)
      aic_exp, aic_const,
      delta_aic               : aic_const - aic_exp; POSITIVE means the
                                decay model beats a flat line
      flat                    : True when the constant model is
                                AIC-preferred (or the fit failed) -- lam is
                                then not identified; treat it as "no
                                measurable decay" (lam ~ 0 for an absent
                                response, unbounded for a frozen one --
                                disambiguate via the curve magnitude)
      censored                : True when lam exceeds 2x the tau span, i.e.
                                the window cannot resolve the tail
      n_points
    """
    tau = np.asarray(tau, dtype=np.float64).ravel()
    d = np.asarray(d, dtype=np.float64).ravel()
    ok = np.isfinite(tau) & np.isfinite(d)
    tau, d = tau[ok], d[ok]
    n = tau.size
    out = {
        "n_points": int(n), "A": float("nan"), "lam": float("nan"),
        "c": float("nan"), "sse": float("nan"), "r2": float("nan"),
        "aic_exp": float("nan"), "aic_const": float("nan"),
        "delta_aic": float("nan"), "flat": True, "censored": False,
    }
    if n < 5:
        return out
    span = float(tau.max() - tau.min())
    if lam_max is None:
        lam_max = 10.0 * max(span, 1.0)
    c_hat = float(d.mean())
    sse_c = float(((d - c_hat) ** 2).sum())
    out["aic_const"] = _aic(sse_c, n, 1)
    scale = float(max(d.max(), 1e-12))
    lo = [0.0, 1e-2, 0.0]
    hi = [10.0 * scale, float(lam_max), 1.5 * scale + 1e-12]
    a0 = float(np.clip(d[0] - d.min(), 1e-3 * scale, 10.0 * scale))
    c0 = float(np.clip(d.min(), 0.0, 1.5 * scale))
    best = None
    for lam0 in (1.0, 2.0, 5.0, 10.0, 20.0, 40.0, max(span, 1.0)):
        lam0 = float(np.clip(lam0, lo[1], hi[1]))
        try:
            popt, _ = curve_fit(
                exp_decay, tau, d, p0=[a0, lam0, c0], bounds=(lo, hi),
                maxfev=20_000,
            )
        except (RuntimeError, ValueError):
            continue
        sse = float(((exp_decay(tau, *popt) - d) ** 2).sum())
        if best is None or sse < best[1]:
            best = (tuple(float(v) for v in popt), sse)
    if best is None:
        return out
    (A, lam, c), sse = best
    aic_e = _aic(sse, n, 3)
    out.update(
        A=A, lam=lam, c=c, sse=sse,
        r2=1.0 - sse / sse_c if sse_c > 0 else float("nan"),
        aic_exp=aic_e, delta_aic=out["aic_const"] - aic_e,
        flat=bool(out["aic_const"] - aic_e <= 0.0),
        censored=bool(lam > 2.0 * span),
    )
    return out


# --------------------------------------------------------------------- #
# TIH50: nonparametric half-life of the KL curve
# --------------------------------------------------------------------- #


def tih50(
    tau: np.ndarray, y: np.ndarray, ref_tau: float = 1.0, frac: float = 0.5
) -> dict:
    """First tau >= ref_tau at which y falls to frac * y(ref_tau), linearly
    interpolated between offsets (first crossing).

    Returns {"tih50", "censored", "ref_value"}. censored=True (with
    tih50 = last tau, a lower bound on the true horizon) when y never falls
    below the target inside the window; tih50 = nan when the reference
    value is non-finite or <= 0 (no response to decay).
    """
    tau = np.asarray(tau, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if tau.shape != y.shape:
        raise ValueError("tau and y must have the same shape")
    idx = np.nonzero(tau == ref_tau)[0]
    if idx.size == 0:
        raise ValueError(f"ref_tau={ref_tau} not on the tau grid")
    i_ref = int(idx[0])
    y_ref = float(y[i_ref])
    out = {"tih50": float("nan"), "censored": False, "ref_value": y_ref}
    if not np.isfinite(y_ref) or y_ref <= 0.0:
        return out
    target = frac * y_ref
    for i in range(i_ref + 1, tau.size):
        if not np.isfinite(y[i]):
            continue
        if y[i] <= target:
            y0, y1 = float(y[i - 1]), float(y[i])
            if not np.isfinite(y0) or y0 <= y1:
                out["tih50"] = float(tau[i])
            else:
                f = (y0 - target) / (y0 - y1)
                out["tih50"] = float(tau[i - 1] + f * (tau[i] - tau[i - 1]))
            return out
    out["tih50"] = float(tau[-1])
    out["censored"] = True
    return out


# --------------------------------------------------------------------- #
# Curve statistics for summaries + prompt-bootstrap CIs
# --------------------------------------------------------------------- #


def lam_stat(tau: np.ndarray, curve: np.ndarray) -> float:
    """TIH = lam of the decay fit; nan when the curve is flat (no decay
    identified). For use with bootstrap_curve_stat."""
    fit = fit_decay(tau, curve)
    return float(fit["lam"]) if not fit["flat"] else float("nan")


def tih50_stat(tau: np.ndarray, curve: np.ndarray) -> float:
    """TIH50 of a KL curve (censored values pass through as the window
    edge, a lower bound). For use with bootstrap_curve_stat."""
    return tih50(tau, curve)["tih50"]


def bootstrap_curve_stat(
    curves: np.ndarray,
    tau: np.ndarray,
    stat_fn,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """CI for a curve statistic, resampling prompts and re-evaluating the
    statistic on each resample's mean curve.

    curves : [n_prompts, T'] per-prompt mean curves (rows with any
    non-finite value are dropped). Returns {"value": [point, lo, hi],
    "n_prompts", "n_boot_ok"}.
    """
    curves = np.asarray(curves, dtype=np.float64)
    if curves.ndim != 2:
        raise ValueError("curves must be [n_prompts, T]")
    keep = np.isfinite(curves).all(axis=1)
    curves = curves[keep]
    n_p = curves.shape[0]
    point = stat_fn(tau, curves.mean(axis=0)) if n_p else float("nan")
    vals = []
    rng = np.random.default_rng(seed)
    for _ in range(n_boot if n_p > 1 else 0):
        idx = rng.integers(0, n_p, size=n_p)
        v = stat_fn(tau, curves[idx].mean(axis=0))
        if np.isfinite(v):
            vals.append(float(v))
    if len(vals) >= 10:
        lo = float(np.percentile(vals, 100 * alpha / 2))
        hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    else:
        lo = hi = float("nan")
    return {
        "value": [float(point), lo, hi],
        "n_prompts": int(n_p),
        "n_boot_ok": int(len(vals)),
    }
