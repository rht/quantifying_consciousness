# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "scipy",
#   "pandas",
#   "pyarrow",
#   "diptest",
# ]
# ///
"""Trial-level bimodality test for ISI dose-response data (soundness
review item 2).

A sigmoidal trial-AVERAGED E(k) does not establish GNW ignition: a linear
system seen through a per-cell threshold with heterogeneous gains also
produces a sigmoid (the CDF of per-cell crossing doses). The actual GNW
signature is single-trial all-or-none behavior: at near-threshold doses,
individual trials either ignite (E ~ amp) or fade (E ~ 0), so the
per-trial E distribution at k ~ k_mid should be BIMODAL. A graded system
instead puts a single mode at intermediate E.

For each (model, measure) this script:
  1. refits the mean dose-response (candle.isi.isi_from_curve) to locate
     k_mid, then selects the grid doses nearest k_mid (and its neighbors);
  2. pooled test at each k: Hartigan's dip statistic + p-value over all
     prompt x trial values (n = n_prompts * n_trials), plus a 1- vs
     2-component Gaussian-mixture delta-BIC (EM, 1-D) with the fitted
     component means/weights;
  3. per-prompt dip tests (n = n_trials each; underpowered, reported as
     the fraction of prompts with p < 0.05) -- guards against pooled
     bimodality that is really prompt heterogeneity (different prompts
     igniting at different doses).

Caveats printed with the output: exact zeros are the "did not ignite"
mode, so zero-inflation at mid dose is signal, not artifact; but pooled
bimodality with per-prompt unimodality means prompt heterogeneity, not
trial-level ignition.

Usage:
  uv run scripts/analyze_bimodality.py <isi.parquet> --cols E,E_beh \
      --out results/bimodality_unclamped.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import diptest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from candle.isi import isi_from_curve  # noqa: E402


# --------------------------------------------------------------------- #
# 1-D Gaussian mixture, 1 vs 2 components, via EM
# --------------------------------------------------------------------- #


def _gauss_logpdf(x, mu, var):
    var = max(var, 1e-12)
    return -0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)


def fit_gmm2(x: np.ndarray, n_init: int = 8, n_iter: int = 300,
             seed: int = 0) -> dict:
    """2-component 1-D GMM by EM, multi-start. Returns loglik + params."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        q = rng.uniform(10, 90)
        mu = np.array([np.percentile(x, q / 2), np.percentile(x, 50 + q / 2)])
        var = np.array([x.var(), x.var()]) + 1e-8
        w = np.array([0.5, 0.5])
        ll_old = -np.inf
        for _ in range(n_iter):
            logp = np.stack([
                np.log(w[j] + 1e-300) + _gauss_logpdf(x, mu[j], var[j])
                for j in range(2)])
            m = logp.max(axis=0)
            ll = float((m + np.log(np.exp(logp - m).sum(axis=0))).sum())
            r = np.exp(logp - m - np.log(np.exp(logp - m).sum(axis=0)))
            nk = r.sum(axis=1) + 1e-12
            w = nk / n
            mu = (r * x).sum(axis=1) / nk
            var = (r * (x - mu[:, None]) ** 2).sum(axis=1) / nk
            var = np.maximum(var, 1e-10 + 1e-6 * x.var())
            if abs(ll - ll_old) < 1e-10:
                break
            ll_old = ll
        if best is None or ll > best["loglik"]:
            order = np.argsort(mu)
            best = {"loglik": ll, "w": w[order].tolist(),
                    "mu": mu[order].tolist(), "var": var[order].tolist()}
    return best


def gmm_delta_bic(x: np.ndarray) -> dict:
    """delta_bic = BIC(1 comp) - BIC(2 comp); POSITIVE favors 2 components
    (bimodal). Includes the 2-component fit parameters."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    mu, var = x.mean(), max(x.var(), 1e-12)
    ll1 = float(_gauss_logpdf(x, mu, var).sum())
    bic1 = -2 * ll1 + 2 * np.log(n)
    g2 = fit_gmm2(x)
    bic2 = -2 * g2["loglik"] + 5 * np.log(n)
    return {"delta_bic": float(bic1 - bic2), "gmm2": g2,
            "mu1": float(mu), "n": int(n)}


# --------------------------------------------------------------------- #


def analyze_measure(g: pd.DataFrame, col: str, k_grid: np.ndarray) -> dict:
    mean_curve = g.groupby("ik")[col].mean().reindex(
        range(len(k_grid))).values.astype(float)
    fit = isi_from_curve(k_grid, mean_curve)
    k_mid = fit.get("k_mid", float("nan"))
    out = {"fit_k_mid": float(k_mid), "fit_isi": fit.get("isi"),
           "fit_amp": fit.get("amp"), "censored_hint":
           bool(np.isfinite(k_mid) and k_mid > k_grid[-1]),
           "per_k": []}
    # doses of interest: every k, flagged if within a factor 2 of k_mid
    for ik, k in enumerate(k_grid):
        vals = g[g["ik"] == ik][col].dropna().values.astype(float)
        if vals.size < 20:
            continue
        # dip test needs jitter-free unique handling; diptest handles ties
        dip, pval = diptest.diptest(vals)
        gmm = gmm_delta_bic(vals)
        # per-prompt dips (n = n_trials each)
        pp = []
        for _, gp in g[g["ik"] == ik].groupby("prompt_id"):
            v = gp[col].dropna().values.astype(float)
            if v.size >= 10 and np.ptp(v) > 0:
                pp.append(diptest.diptest(v)[1])
        near_mid = bool(np.isfinite(k_mid) and 0.5 <= k / k_mid <= 2.0)
        out["per_k"].append({
            "ik": int(ik), "k": float(k), "near_k_mid": near_mid,
            "n": int(vals.size),
            "mean": float(vals.mean()), "std": float(vals.std()),
            "frac_zero": float((vals == 0).mean()),
            "dip": float(dip), "dip_p": float(pval),
            "gmm_delta_bic": gmm["delta_bic"],
            "gmm_w": gmm["gmm2"]["w"], "gmm_mu": gmm["gmm2"]["mu"],
            "n_prompts_tested": len(pp),
            "frac_prompts_dip_sig": float(np.mean([p < 0.05 for p in pp]))
            if pp else float("nan"),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--cols", default="E,E_beh")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    k_grid = np.array(sorted(df["k"].unique()))
    cols = [c.strip() for c in args.cols.split(",") if c.strip() in df.columns]
    results = {"parquet": args.parquet, "n_rows": int(len(df)),
               "k_grid": [float(v) for v in k_grid], "models": {}}
    for model, g in df.groupby("model"):
        results["models"][model] = {
            col: analyze_measure(g, col, k_grid) for col in cols}

    # console report: rows near k_mid
    for model, mm in results["models"].items():
        for col, r in mm.items():
            print(f"\n=== {model} / {col} ===  "
                  f"k_mid={r['fit_k_mid']:.3g} amp={r['fit_amp']}")
            print(f"{'k':>8} {'mean':>7} {'f0':>5} {'dip_p':>8} "
                  f"{'dBIC':>8} {'gmm_mu':>18} {'pp_sig':>7}")
            for row in r["per_k"]:
                flag = " <-- near k_mid" if row["near_k_mid"] else ""
                mus = "[" + ", ".join(f"{m:.3f}" for m in row["gmm_mu"]) + "]"
                print(f"{row['k']:8.3g} {row['mean']:7.3f} "
                      f"{row['frac_zero']:5.2f} {row['dip_p']:8.4f} "
                      f"{row['gmm_delta_bic']:8.1f} {mus:>18} "
                      f"{row['frac_prompts_dip_sig']:7.2f}{flag}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
