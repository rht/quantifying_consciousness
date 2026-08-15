"""ISI: Ignition Sharpness Index head (PLAN section 5) -- the novel index.

GNW's empirical signature is *ignition*: sub-threshold stimuli fade,
supra-threshold stimuli trigger sudden, global, late broadcast. We measure
whether transformers show this as nonlinearity of the dose-response curve
pulse magnitude k -> broadcast extent E(k).

Pipeline
--------
1. Broadcast extent E(k): fraction of B[l, tau] = 1 cells restricted to the
   *late & distal* region: tau > 8 AND l >= pulse_layer + 4. For shallow
   models where pulse_layer + 4 >= n_layers, fall back to
   l >= pulse_layer + max(1, n_layers // 4) (flagged in the output).
2. Behavioral variant E_beh(k) = 1 - token agreement between clean and
   perturbed continuations (over generated offsets tau >= 1; tau = 0 is the
   pulse token, identical by construction).
3. Fit E vs x = ln(k) with (a) a 4-parameter logistic and (b) a linear
   model. The logistic in ln-dose space is exactly the Hill equation:
   E = base + amp / (1 + (K/k)^n) with n = 1/s. So
   ISI = 1/s = Hill coefficient = 4/amp * (midpoint slope dE/dx).
4. delta_aic = AIC(linear) - AIC(logistic): POSITIVE favors the logistic,
   i.e. "there is ignition"; <= 0 means graded/linear response.
5. Ignition latency: first tau at which the distal-layer region activates.

All functions are numpy/scipy-only so this module is testable without torch.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

# --------------------------------------------------------------------- #
# Broadcast extent
# --------------------------------------------------------------------- #


def distal_layer_min(n_layers: int, pulse_layer: int) -> tuple[int, bool]:
    """First layer counted as 'distal'. Returns (layer_min, used_fallback).

    Default: pulse_layer + 4. Shallow-model fallback (PLAN section 5):
    pulse_layer + max(1, n_layers // 4), and never past the last layer.
    """
    layer_min = pulse_layer + 4
    fallback = layer_min >= n_layers
    if fallback:
        layer_min = pulse_layer + max(1, n_layers // 4)
    layer_min = min(layer_min, n_layers - 1)
    return layer_min, fallback


def late_distal_mask(
    n_layers: int, T: int, pulse_layer: int, tau_min: int = 8
) -> tuple[np.ndarray, int, bool]:
    """Boolean mask [n_layers, T] of the late-and-distal region:
    tau > tau_min AND l >= distal_layer_min. Returns (mask, layer_min,
    used_fallback)."""
    layer_min, fallback = distal_layer_min(n_layers, pulse_layer)
    mask = np.zeros((n_layers, T), dtype=bool)
    mask[layer_min:, tau_min + 1 :] = True
    return mask, layer_min, fallback


def broadcast_extent(B: np.ndarray, mask: np.ndarray) -> float:
    """E = fraction of cells with B = 1 inside the late-and-distal region."""
    B = np.asarray(B)
    mask = np.asarray(mask, dtype=bool)
    if B.shape != mask.shape:
        raise ValueError(f"shape mismatch {B.shape} vs {mask.shape}")
    n = int(mask.sum())
    if n == 0:
        return float("nan")
    return float(B[mask].mean())


def behavioral_extent(tokens_clean: np.ndarray, tokens_pert: np.ndarray) -> float:
    """E_beh = 1 - token-level agreement over generated offsets (tau >= 1).

    tau = 0 is the pulse token (last prompt token), identical by
    construction, so it is excluded.
    """
    a = np.asarray(tokens_clean).ravel()[1:]
    b = np.asarray(tokens_pert).ravel()[1:]
    if a.shape != b.shape or a.size == 0:
        raise ValueError("token streams must be equal length with T >= 2")
    return float(1.0 - (a == b).mean())


def ignition_latency(B: np.ndarray, layer_min: int) -> int:
    """First offset tau at which any distal layer (l >= layer_min) has
    B = 1; -1 if the distal region never activates."""
    distal = np.asarray(B)[layer_min:, :]
    taus = np.nonzero(distal.any(axis=0))[0]
    return int(taus[0]) if taus.size else -1


# --------------------------------------------------------------------- #
# Dose-response fits
# --------------------------------------------------------------------- #


def logistic4(x, base, amp, x0, s):
    """4-parameter logistic in x = ln(k). Hill coefficient n = 1/s."""
    z = np.clip(-(np.asarray(x, dtype=np.float64) - x0) / s, -500.0, 500.0)
    return base + amp / (1.0 + np.exp(z))


def fit_logistic(x: np.ndarray, y: np.ndarray):
    """Multi-start bounded logistic fit. Returns (params, sse) or None.

    params = (base, amp, x0, s). Bounds keep base/amp in [0, 1] (extents are
    fractions), x0 within +-2 nats of the sampled dose range, s in
    [1e-3, 20] (s -> large recovers a quasi-linear ramp).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lo = [0.0, 1e-6, x.min() - 2.0, 1e-3]
    hi = [1.0, 1.0, x.max() + 2.0, 20.0]
    base0 = float(np.clip(y.min(), 0.0, 1.0))
    amp0 = float(np.clip(max(y.max() - y.min(), 1e-3), 1e-6, 1.0))
    best = None
    for x0_init in np.percentile(x, [25.0, 50.0, 75.0]):
        for s0 in (0.05, 0.15, 0.5, 1.5, 5.0):
            p0 = [base0, amp0, float(x0_init), s0]
            try:
                popt, _ = curve_fit(
                    logistic4, x, y, p0=p0, bounds=(lo, hi), maxfev=20_000
                )
            except (RuntimeError, ValueError):
                continue
            sse = float(((logistic4(x, *popt) - y) ** 2).sum())
            if best is None or sse < best[1]:
                best = (tuple(float(v) for v in popt), sse)
    return best


def fit_linear(x: np.ndarray, y: np.ndarray):
    """OLS line y = a + b*x. Returns ((a, b), sse)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    b, a = np.polyfit(x, y, 1)
    sse = float(((a + b * x - y) ** 2).sum())
    return (float(a), float(b)), sse


def _aic(sse: float, n: int, n_params: int) -> float:
    return n * np.log(max(sse, 1e-12) / n) + 2 * n_params


def isi_from_curve(k: np.ndarray, E: np.ndarray) -> dict:
    """Fit one dose-response curve; return all ISI statistics.

    k, E : same-length arrays (replicated k values are fine). Fits are done
    in x = ln(k).

    Keys: base, amp, x0, s, k_mid (= e^x0, ignition threshold in k units),
    isi (= 1/s, Hill coefficient), midpoint_slope (= amp/(4s), dE/dlnk at
    midpoint), lin_a, lin_b, sse_logistic, sse_linear, aic_logistic,
    aic_linear, delta_aic (= AIC_linear - AIC_logistic; positive favors
    logistic = ignition), n_points. Failed logistic fits give NaN logistic
    fields.
    """
    k = np.asarray(k, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    ok = np.isfinite(k) & np.isfinite(E) & (k > 0)
    k, E = k[ok], E[ok]
    n = k.size
    out: dict = {"n_points": int(n)}
    nan_keys = ("base", "amp", "x0", "s", "k_mid", "isi", "midpoint_slope",
                "sse_logistic", "aic_logistic", "delta_aic")
    if n < 5:
        out.update({key: float("nan") for key in nan_keys})
        out.update(lin_a=float("nan"), lin_b=float("nan"),
                   sse_linear=float("nan"), aic_linear=float("nan"))
        return out
    x = np.log(k)
    (lin_a, lin_b), sse_lin = fit_linear(x, E)
    aic_lin = _aic(sse_lin, n, 2)
    out.update(lin_a=lin_a, lin_b=lin_b, sse_linear=sse_lin, aic_linear=aic_lin)
    fit = fit_logistic(x, E)
    if fit is None:
        out.update({key: float("nan") for key in nan_keys})
        out["sse_linear"] = sse_lin
        out["aic_linear"] = aic_lin
        return out
    (base, amp, x0, s), sse_log = fit
    aic_log = _aic(sse_log, n, 4)
    out.update(
        base=base, amp=amp, x0=x0, s=s,
        k_mid=float(np.exp(x0)),
        isi=1.0 / s,
        midpoint_slope=amp / (4.0 * s),
        sse_logistic=sse_log,
        aic_logistic=aic_log,
        delta_aic=aic_lin - aic_log,
    )
    return out


def bootstrap_isi(
    curves: np.ndarray,
    k_grid: np.ndarray,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Bootstrap CI for ISI and delta_aic, resampling prompts.

    curves : [n_prompts, n_k] per-prompt mean E(k) curves (NaN rows dropped).
    Refits the mean curve of each prompt resample. Returns
    {isi: [mean_fit, lo, hi], delta_aic: [...], k_mid: [...], n_ok}.
    """
    curves = np.asarray(curves, dtype=np.float64)
    keep = np.isfinite(curves).all(axis=1)
    curves = curves[keep]
    n_p = curves.shape[0]
    point = isi_from_curve(k_grid, curves.mean(axis=0)) if n_p else {}
    stats = {"isi": [], "delta_aic": [], "k_mid": []}
    rng = np.random.default_rng(seed)
    n_ok = 0
    for _ in range(n_boot if n_p > 1 else 0):
        idx = rng.integers(0, n_p, size=n_p)
        fit = isi_from_curve(k_grid, curves[idx].mean(axis=0))
        if not np.isfinite(fit.get("isi", float("nan"))):
            continue
        n_ok += 1
        for key in stats:
            stats[key].append(fit[key])
    out = {"n_prompts": int(n_p), "n_boot_ok": int(n_ok)}
    for key in stats:
        center = point.get(key, float("nan"))
        if len(stats[key]) >= 10:
            lo = float(np.percentile(stats[key], 100 * alpha / 2))
            hi = float(np.percentile(stats[key], 100 * (1 - alpha / 2)))
        else:
            lo = hi = float("nan")
        out[key] = [float(center), lo, hi]
    return out


def default_k_grid(
    k_min: float = 0.05, k_max: float = 8.0, n_k: int = 16
) -> np.ndarray:
    """16 log-spaced magnitudes from 0.05 to 8.0 (PLAN section 5). The
    k_min end doubles as the sham null (sub-threshold, PLAN section 3)."""
    return np.geomspace(k_min, k_max, n_k)
