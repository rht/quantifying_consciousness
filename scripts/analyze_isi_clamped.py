"""Clamped-vs-unclamped ISI analysis (soundness review items 1+2).

Loads the clamped k-sweep (isi-clamped-qwen-1) and the original unclamped
run (isi-qwen-1), refits dose-response curves locally with candle.isi, and
answers three questions:

  Q1  Does E(k) nonlinearity survive the KV-clamp (token-cascade route
      severed)?  -> clamped fits: ISI, delta_AIC, amp per measure
      (E, E_vbeh, kl_late) with prompt-bootstrap CIs.
  Q2  Does the P5 base-vs-instruct threshold shift survive clamping?
      -> paired (joint prompt resample) instruct-minus-base ln k_mid
      within the clamped data.
  Q3  How much of the unclamped response was cascade?  -> within-model
      paired clamped-minus-unclamped comparison on E (directions are
      IDENTICAL across the two runs by seeding, so this is matched
      trial-for-trial), plus amplitude ratios.

Writes:
  results/isi_clamped_analysis.md          (stats; verdict filled by hand)
  results/figures/isi_qwen25_clamped_dose_response.png          (dose-response + trial histograms)
  results/isi-clamped-qwen-1/local_fits.json

Run (no torch):
  uv run --with numpy --with scipy --with pandas --with pyarrow \
    --with matplotlib python scripts/analyze_isi_clamped.py
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from candle.isi import isi_from_curve, logistic4  # noqa: E402

RUN_CLAMP = os.path.join(ROOT, "results", "isi-clamped-qwen-1")
RUN_FREE = os.path.join(ROOT, "results", "isi-qwen-1")
BASE = "Qwen/Qwen2.5-7B"
INSTR = "Qwen/Qwen2.5-7B-Instruct"
COLORS = {BASE: "#2a78d6", INSTR: "#eb6834"}  # validated categorical slots 1-2
N_BOOT = 500


def per_prompt_curves(g: pd.DataFrame, n_k: int, col: str) -> np.ndarray:
    return (
        g.pivot_table(index="prompt_id", columns="ik", values=col, aggfunc="mean")
        .reindex(columns=range(n_k))
        .values
    )


def _fit_one(args):
    """Pool worker: one logistic-vs-linear fit (top-level, picklable)."""
    k_grid, curve = args
    return isi_from_curve(k_grid, curve)


def pool_fits(pool, k_grid, curve_list):
    return pool.map(_fit_one, [(k_grid, c) for c in curve_list], chunksize=8)


def boot_ci(pool, cur, k_grid, n_boot=N_BOOT, seed=0, alpha=0.05):
    """Parallel prompt-bootstrap CIs; same output shape as
    candle.isi.bootstrap_isi ({key: [point, lo, hi]})."""
    cur = np.asarray(cur, dtype=np.float64)
    keep = np.isfinite(cur).all(axis=1)
    cur = cur[keep]
    n = cur.shape[0]
    rng = np.random.default_rng(seed)
    curves = [cur.mean(axis=0)] + [
        cur[rng.integers(0, n, n)].mean(axis=0) for _ in range(n_boot)]
    fits = pool_fits(pool, k_grid, curves)
    point, boots = fits[0], fits[1:]
    out = {"n_prompts": int(n)}
    for key in ("isi", "delta_aic", "k_mid"):
        vals = [f[key] for f in boots if np.isfinite(f.get("isi", np.nan))]
        if len(vals) >= 10:
            lo = float(np.percentile(vals, 100 * alpha / 2))
            hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
        else:
            lo = hi = float("nan")
        out[key] = [float(point.get(key, np.nan)), lo, hi]
    out["n_boot_ok"] = len([f for f in boots
                            if np.isfinite(f.get("isi", np.nan))])
    return out


def paired_boot(pool, ca, cb, k_grid, n_boot=N_BOOT, seed=0):
    """CI for b-minus-a fit differences, prompts resampled jointly."""
    rng = np.random.default_rng(seed)
    n = ca.shape[0]
    idxs = [rng.integers(0, n, n) for _ in range(n_boot)]
    fits_a = pool_fits(pool, k_grid,
                       [np.nanmean(ca[i], axis=0) for i in idxs])
    fits_b = pool_fits(pool, k_grid,
                       [np.nanmean(cb[i], axis=0) for i in idxs])
    diffs = {"isi": [], "ln_k_mid": [], "amp": []}
    for fa, fb in zip(fits_a, fits_b):
        if not (np.isfinite(fa.get("isi", np.nan))
                and np.isfinite(fb.get("isi", np.nan))):
            continue
        diffs["isi"].append(fb["isi"] - fa["isi"])
        diffs["ln_k_mid"].append(np.log(fb["k_mid"]) - np.log(fa["k_mid"]))
        diffs["amp"].append(fb["amp"] - fa["amp"])
    out = {}
    for key, v in diffs.items():
        v = np.asarray(v)
        if v.size == 0:
            out[key] = dict(mean=np.nan, lo=np.nan, hi=np.nan, n_ok=0)
            continue
        out[key] = dict(
            mean=float(v.mean()),
            lo=float(np.percentile(v, 2.5)),
            hi=float(np.percentile(v, 97.5)),
            n_ok=int(v.size),
        )
    return out


def fmt_ci(triple):
    c, lo, hi = triple
    return f"{c:.3g} [{lo:.3g}, {hi:.3g}]"


def fmt_pair(p, key, exp=False):
    m, lo, hi = p[key]["mean"], p[key]["lo"], p[key]["hi"]
    if exp:
        m, lo, hi = np.exp(m), np.exp(lo), np.exp(hi)
    return f"{m:.3g} [{lo:.3g}, {hi:.3g}] (n_ok={p[key]['n_ok']})"


def main():
    dfc = pd.read_parquet(os.path.join(RUN_CLAMP, "isi_clamped.parquet"))
    dff = pd.read_parquet(os.path.join(RUN_FREE, "isi.parquet"))
    k_grid = np.sort(dfc["k"].unique())
    n_k = len(k_grid)
    assert np.allclose(np.sort(dff["k"].unique()), k_grid), "k-grid mismatch"
    print(f"clamped {len(dfc)} rows, free {len(dff)} rows, {n_k} k points")

    pool = Pool()  # one worker per core; fits are independent
    res, curves = {}, {}
    for model in (BASE, INSTR):
        res[model], curves[model] = {}, {}
        gc_, gf = dfc[dfc["model"] == model], dff[dff["model"] == model]
        for tag, g, col in (
            ("E_clamp", gc_, "E"),
            ("E_vbeh_clamp", gc_, "E_vbeh"),
            ("kl_late_clamp", gc_, "kl_late"),
            ("E_free", gf, "E"),
            ("E_beh_free", gf, "E_beh"),
        ):
            cur = per_prompt_curves(g, n_k, col)
            if tag == "kl_late_clamp":  # KL is unbounded; normalize for fit
                norm = np.nanmax(np.nanmean(cur, axis=0))
                cur = cur / (norm if np.isfinite(norm) and norm > 0 else 1.0)
            fit = isi_from_curve(k_grid, np.nanmean(cur, axis=0))
            boot = boot_ci(pool, cur, k_grid, n_boot=N_BOOT, seed=0)
            res[model][tag] = {"fit": fit, "boot": boot}
            curves[model][tag] = cur
            print(f"boot done: {model} {tag}", flush=True)

    # Q2: base-vs-instruct within clamped; Q3: clamped-vs-free within model
    paired = {}
    for key, ca, cb in (
        ("instr_minus_base_clamp_E",
         curves[BASE]["E_clamp"], curves[INSTR]["E_clamp"]),
        ("instr_minus_base_clamp_E_vbeh",
         curves[BASE]["E_vbeh_clamp"], curves[INSTR]["E_vbeh_clamp"]),
        ("instr_minus_base_free_E",
         curves[BASE]["E_free"], curves[INSTR]["E_free"]),
        ("clamp_minus_free_E_base",
         curves[BASE]["E_free"], curves[BASE]["E_clamp"]),
        ("clamp_minus_free_E_instr",
         curves[INSTR]["E_free"], curves[INSTR]["E_clamp"]),
    ):
        paired[key] = paired_boot(pool, ca, cb, k_grid)
        print(f"paired done: {key}", flush=True)
    pool.close()
    pool.join()

    # ------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), dpi=200)
    labels = {BASE: "Qwen2.5-7B (base)", INSTR: "Qwen2.5-7B-Instruct"}
    kk = np.geomspace(k_grid[0], k_grid[-1], 300)

    # (a) clamped mechanistic E(k), both models
    ax = axes[0, 0]
    for model in (BASE, INSTR):
        c = COLORS[model]
        cur = curves[model]["E_clamp"]
        m = np.nanmean(cur, axis=0)
        sem = np.nanstd(cur, axis=0) / np.sqrt(np.isfinite(cur).all(1).sum())
        f = res[model]["E_clamp"]["fit"]
        ax.errorbar(k_grid, m, yerr=sem, fmt="o", ms=5, color=c, mfc=c,
                    mec="white", mew=1.0, lw=0, elinewidth=1.2, capsize=2,
                    label=labels[model], zorder=3)
        if np.isfinite(f.get("isi", np.nan)):
            ax.plot(kk, logistic4(np.log(kk), f["base"], f["amp"], f["x0"],
                                  f["s"]), color=c, lw=2, zorder=2)
            ax.axvline(f["k_mid"], color=c, lw=1, ls=":", alpha=0.6, zorder=1)
    ax.set_title("(a) CLAMPED mechanistic E(k)\n(token cascade severed)",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # (b)+(c) clamped vs unclamped overlay per model (one hue per entity;
    # condition encoded by fill + linestyle)
    for ax, model, tag in ((axes[0, 1], INSTR, "(b)"),
                           (axes[1, 0], BASE, "(c)")):
        c = COLORS[model]
        for cond, ls, mfc in (("E_free", "--", "white"), ("E_clamp", "-", c)):
            cur = curves[model][cond]
            m = np.nanmean(cur, axis=0)
            sem = np.nanstd(cur, axis=0) / np.sqrt(
                np.isfinite(cur).all(1).sum())
            f = res[model][cond]["fit"]
            name = "unclamped" if cond == "E_free" else "clamped"
            ax.errorbar(k_grid, m, yerr=sem, fmt="o", ms=5, color=c, mfc=mfc,
                        mec=c, mew=1.0, lw=0, elinewidth=1.2, capsize=2,
                        label=name, zorder=3)
            if np.isfinite(f.get("isi", np.nan)):
                ax.plot(kk, logistic4(np.log(kk), f["base"], f["amp"],
                                      f["x0"], f["s"]),
                        color=c, lw=2, ls=ls, zorder=2)
        ax.set_title(f"{tag} {labels[model]}: clamped vs unclamped E(k)",
                     fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xscale("log")
        ax.set_xlabel("pulse magnitude k (x median residual norm)")
        ax.set_ylabel("E")
        ax.grid(True, which="both", color="#e8e8e4", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # (d) trial-level histograms at the clamped instruct midpoint dose:
    # the ignition-vs-graded discriminator (bimodality)
    ax = axes[1, 1]
    f_i = res[INSTR]["E_clamp"]["fit"]
    k_mid = f_i.get("k_mid", np.nan)
    if np.isfinite(k_mid):
        ik_mid = int(np.argmin(np.abs(np.log(k_grid) - np.log(k_mid))))
    else:
        ik_mid = n_k // 2
    vals_c = dfc[(dfc["model"] == INSTR) & (dfc["ik"] == ik_mid)]["E"].values
    vals_f = dff[(dff["model"] == INSTR) & (dff["ik"] == ik_mid)]["E"].values
    bins = np.linspace(0, max(vals_c.max(), vals_f.max(), 1e-6), 30)
    c = COLORS[INSTR]
    ax.hist(vals_f, bins=bins, color=c, alpha=0.35, label="unclamped",
            edgecolor="white", linewidth=0.5)
    ax.hist(vals_c, bins=bins, histtype="step", color=c, lw=2,
            label="clamped")
    ax.set_title(f"(d) instruct per-trial E at k={k_grid[ik_mid]:.2g} "
                 f"(nearest clamped k_mid)\nbimodal = trial-level "
                 "all-or-none ignition", fontsize=10)
    ax.set_xlabel("per-trial E")
    ax.set_ylabel("trials")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, color="#e8e8e4", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.suptitle("Clamped ISI: does ignition survive severing the "
                 "autoregressive token-cascade route? (Qwen2.5-7B pair)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    figpath = os.path.join(ROOT, "results", "figures", "isi_qwen25_clamped_dose_response.png")
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    fig.savefig(figpath, facecolor="white")
    print("wrote", figpath)

    # ------------------------------------------------------------- report
    lines = ["# Clamped ISI: ignition with the token-cascade route severed\n"]
    lines.append(
        "Run `isi-clamped-qwen-1`: identical config/directions to "
        "`isi-qwen-1` (20 prompts x 16 k in "
        f"[{k_grid[0]:.3g}, {k_grid[-1]:.3g}] x 20 trials, T=64, bf16, "
        "l4x1, cov-matched directions, seeds shared) but run under the "
        "KV-clamp: every generation step teacher-forces the clean token "
        "stream, so the pulse propagates only through internal KV state. "
        "E: binarized-delta extent in the late-and-distal region "
        "(threshold from clamped k=0.01 sham rows). E_vbeh: fraction of "
        "steps whose own argmax differs from clean under identical "
        "context. kl_late: mean next-token KL over tau>8 "
        "(max-normalized for fitting).\n")
    for tag, name in (("E_clamp", "Clamped mechanistic E(k)"),
                      ("E_vbeh_clamp", "Clamped virtual-behavioral E_vbeh(k)"),
                      ("kl_late_clamp", "Clamped KL broadcast kl_late(k), normalized")):
        lines.append(f"## {name}\n")
        lines.append("| model | ISI (Hill) | k_mid | amp | delta_AIC |")
        lines.append("|---|---|---|---|---|")
        for model in (BASE, INSTR):
            b, f = res[model][tag]["boot"], res[model][tag]["fit"]
            lines.append(
                f"| {model.split('/')[-1]} | {fmt_ci(b['isi'])} | "
                f"{fmt_ci(b['k_mid'])} | {f.get('amp', float('nan')):.3g} | "
                f"{fmt_ci(b['delta_aic'])} |")
        lines.append("")
    lines.append("## Paired comparisons (joint prompt bootstrap)\n")
    lines.append("| comparison | k_mid ratio | dISI | damp |")
    lines.append("|---|---|---|---|")
    for key, name in (
        ("instr_minus_base_clamp_E", "instruct/base, clamped E"),
        ("instr_minus_base_clamp_E_vbeh", "instruct/base, clamped E_vbeh"),
        ("instr_minus_base_free_E", "instruct/base, unclamped E (ref)"),
        ("clamp_minus_free_E_base", "clamped/unclamped, base E"),
        ("clamp_minus_free_E_instr", "clamped/unclamped, instruct E"),
    ):
        p = paired[key]
        lines.append(
            f"| {name} | {fmt_pair(p, 'ln_k_mid', exp=True)} | "
            f"{fmt_pair(p, 'isi')} | {fmt_pair(p, 'amp')} |")
    lines.append("\n## Verdict\n\n(filled in by analysis)\n")
    outpath = os.path.join(ROOT, "results", "isi_clamped_analysis.md")
    with open(outpath, "w") as f:
        f.write("\n".join(lines))
    print("wrote", outpath)

    with open(os.path.join(RUN_CLAMP, "local_fits.json"), "w") as f:
        json.dump({"res": res, "paired": paired}, f, indent=2, default=str)
    brief = {
        m: {t: {"k_mid": res[m][t]["fit"].get("k_mid"),
                "isi": res[m][t]["fit"].get("isi"),
                "amp": res[m][t]["fit"].get("amp"),
                "delta_aic": res[m][t]["fit"].get("delta_aic")}
            for t in res[m]}
        for m in res}
    print(json.dumps(brief, indent=2))
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
