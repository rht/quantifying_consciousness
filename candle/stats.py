"""Statistics helpers. Phase 1: bootstrap confidence intervals only.

(Logistic/linear fits + AIC for ISI arrive as a later analysis head.)
"""

from __future__ import annotations

import numpy as np


def bootstrap_ci(
    per_group_values,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for the mean, resampling *groups* (e.g. prompts).

    per_group_values : sequence of per-group scalars (e.g. mean PCI per
      prompt, already averaged over trials). NaNs are dropped.

    Returns (mean, lo, hi) with a (1 - alpha) percentile interval.
    """
    vals = np.asarray(
        [v for v in np.ravel(per_group_values) if np.isfinite(v)], dtype=np.float64
    )
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(vals.mean())
    if vals.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    boot_means = vals[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return mean, lo, hi
