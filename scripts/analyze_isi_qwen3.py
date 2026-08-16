"""CLAMPED ISI dose-response across the Qwen3 pretrain-only scale ladder.

Modern-family replication of the Pythia scale sweep
(`report/plot_isi.py` / `report/figures/isi_pythia_unclamped_dose_response.png`) on
Qwen3-0.6B/1.7B/4B/8B-Base plus a random-init control re-initialized from
the Qwen3-1.7B-Base config.

**Clamped only.** The unclamped companion run (`isi-qwen3-1-lowgrid`)
reproduced the pathology documented in results/isi_clamped_analysis.md:
base-model sham nulls are contaminated by near-tie greedy decoding, which
inflates the binarization threshold, suppresses E, and pushes every fitted
midpoint off the right edge of the grid. Under the KV-clamp every
generation step teacher-forces the clean token stream, so the pulse
propagates only through internal KV state, each condition gets a clean
sham null, and the measured nonlinearity is genuinely internal rather than
an artifact of the autoregressive token cascade. A base-model *scale
ladder* is exactly the case that pathology distorts most, so only the
clamped protocol is reported.

Reads results/isi-qwen3-clamped-1/isi_clamped.parquet and writes:

  results/figures/isi_qwen3_clamped_dose_response.png  (+ copy in report/figures/)
  results/isi_qwen3_analysis.md
  results/isi-qwen3-clamped-1/local_fits.json

Panels mirror the Pythia figure: (a) clamped internal broadcast extent
E(k) with 4-parameter logistic fits in ln k and 95% bootstrap CI bands
over prompts, (b) the clamped behavioral channel (E_vbeh or normalized
kl_late -- whichever fits non-degenerately across the ladder; the choice
is recorded in the output), (c) mean latency of first distal activation.
Trained sizes ride a sequential blue ramp (light -> dark = scale); the
random-init control is dashed orange, matching pci_scale_curve.png.

Bootstrap refits are CPU-bound, so they run across all cores via
multiprocessing.

Run (numpy/scipy/pandas/matplotlib only, no torch, no GPU):
  uv run --with numpy --with scipy --with pandas --with pyarrow \
    --with matplotlib python scripts/analyze_isi_qwen3.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from multiprocessing import Pool, cpu_count

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from candle.isi import isi_from_curve, logistic4  # noqa: E402

RUN = os.path.join(ROOT, "results", "isi-qwen3-clamped-1")
RUN_NAME = "isi-qwen3-clamped-1"
N_BOOT = 500
N_CHUNK = 5  # bootstrap chunks per (model, column) -> parallel tasks

# (model label in parquet, short name, color, linestyle)
# Sequential blue ramp = ordered magnitude (parameter scale); the
# random-init control is a different *kind* of thing, so its own hue+dash.
MODELS = [
    ("Qwen/Qwen3-0.6B-Base", "0.6B", "#74a9cf", "-"),
    ("Qwen/Qwen3-1.7B-Base", "1.7B", "#2b8cbe", "-"),
    ("Qwen/Qwen3-4B-Base", "4B", "#045a8d", "-"),
    ("Qwen/Qwen3-8B-Base", "8B", "#023858", "-"),
    ("random-init-Qwen3-1.7B-Base", "random-init", "#d95f02", "--"),
]
PARAMS_B = {"0.6B": 0.6, "1.7B": 1.7, "4B": 4.0, "8B": 8.0}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c6c0", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e8e6e1", "grid.linewidth": 0.6,
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "xtick.color": "#555", "ytick.color": "#555",
    "text.color": "#222", "axes.labelcolor": "#222",
})


# --------------------------------------------------------------------- #
# Parallel bootstrap
# --------------------------------------------------------------------- #

def _boot_chunk(task):
    """One chunk of prompt-resampled refits. Top-level so it pickles."""
    curves, k_grid, n_boot, seed = task
    rng = np.random.default_rng(seed)
    n = curves.shape[0]
    out = {"isi": [], "k_mid": [], "delta_aic": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        fit = isi_from_curve(k_grid, curves[idx].mean(axis=0))
        if not np.isfinite(fit.get("isi", np.nan)):
            continue
        for key in out:
            out[key].append(fit[key])
    return out


def bootstrap_parallel(pool, curves, k_grid, n_boot=N_BOOT, n_chunk=N_CHUNK):
    """Prompt-bootstrap CIs for isi/k_mid/delta_aic, chunked across cores.

    Equivalent to candle.isi.bootstrap_isi but with the resamples split
    over processes; each chunk gets its own seed so draws stay independent
    and the whole thing stays reproducible.
    """
    curves = np.asarray(curves, dtype=np.float64)
    curves = curves[np.isfinite(curves).all(axis=1)]
    n_p = curves.shape[0]
    point = isi_from_curve(k_grid, curves.mean(axis=0)) if n_p else {}
    per = max(1, n_boot // n_chunk)
    tasks = [(curves, k_grid, per, 1000 + i) for i in range(n_chunk)]
    parts = pool.map(_boot_chunk, tasks)
    merged = {k: [v for p in parts for v in p[k]]
              for k in ("isi", "k_mid", "delta_aic")}
    out = {"n_prompts": int(n_p),
           "n_boot_ok": int(len(merged["isi"]))}
    for key, vals in merged.items():
        center = point.get(key, float("nan"))
        if len(vals) >= 10:
            lo = float(np.percentile(vals, 2.5))
            hi = float(np.percentile(vals, 97.5))
        else:
            lo = hi = float("nan")
        out[key] = [float(center), lo, hi]
    return out, point


def per_prompt_curves(g: pd.DataFrame, n_k: int, col: str) -> np.ndarray:
    return (
        g.pivot_table(index="prompt_id", columns="ik", values=col,
                      aggfunc="mean")
        .reindex(columns=range(n_k))
        .to_numpy()
    )


def boot_band(curves: np.ndarray, n_boot: int = 300, seed: int = 0):
    """Mean curve + 95% bootstrap CI over prompts (cheap: means only)."""
    rng = np.random.default_rng(seed)
    n = curves.shape[0]
    mean = np.nanmean(curves, axis=0)
    draws = np.empty((n_boot, curves.shape[1]))
    for i in range(n_boot):
        draws[i] = np.nanmean(curves[rng.integers(0, n, n)], axis=0)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return mean, lo, hi


def fmt_ci(triple) -> str:
    c, lo, hi = triple
    return f"{c:.3g} [{lo:.3g}, {hi:.3g}]"


def degenerate(boot, fit, k_grid) -> bool:
    """A fit is unusable if the Hill coefficient ran to its bound or the
    midpoint sits outside the sampled dose range (right/left censoring)."""
    isi_c = boot["isi"][0]
    kmid = fit.get("k_mid", float("nan"))
    if not np.isfinite(isi_c) or not np.isfinite(kmid):
        return True
    if isi_c > 50:  # s at the 1e-3 lower bound -> step function
        return True
    return not (k_grid[0] <= kmid <= k_grid[-1])


def main():
    path = os.path.join(RUN, "isi_clamped.parquet")
    df = pd.read_parquet(path)
    k_grid = np.sort(np.asarray(df["k"].unique(), dtype=np.float64))
    n_k = len(k_grid)
    present = set(df["model"].unique())
    models = [m for m in MODELS if m[0] in present]
    missing = [m[0] for m in MODELS if m[0] not in present]
    if missing:
        print(f"WARNING: missing from parquet: {missing}")
    n_proc = min(cpu_count(), 12)
    print(f"{len(df)} rows, {n_k} k points in "
          f"[{k_grid[0]:.3g}, {k_grid[-1]:.3g}], "
          f"models: {[m[0] for m in models]}, procs={n_proc}")

    cols = ("E", "E_vbeh", "kl_late")
    # Per-prompt curves are cheap (a pivot); only the bootstrap refits are
    # expensive, so they are cached. Pass --refit to recompute them.
    cache_path = os.path.join(RUN, "local_fits.json")
    cache = {}
    if "--refit" not in sys.argv and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path)).get("res", {})
            print(f"reusing cached fits from {cache_path} "
                  "(pass --refit to recompute)")
        except (ValueError, OSError):
            cache = {}

    res, curves, latency = {}, {}, {}
    with Pool(n_proc) as pool:
        for hf_id, name, _c, _ls in models:
            g = df[df["model"] == hf_id]
            res[name], curves[name] = {}, {}
            for col in cols:
                cur = per_prompt_curves(g, n_k, col)
                norm = 1.0
                if col == "kl_late":
                    # KL is not a fraction; fit the max-normalized curve
                    norm = float(np.nanmax(np.nanmean(cur, axis=0)))
                    if not np.isfinite(norm) or norm <= 0:
                        norm = 1.0
                    cur = cur / norm
                hit = cache.get(name, {}).get(col)
                if hit and "fit" in hit and "boot" in hit:
                    res[name][col] = hit
                else:
                    boot, fit = bootstrap_parallel(pool, cur, k_grid)
                    res[name][col] = {"fit": fit, "boot": boot,
                                      "normalizer": norm}
                curves[name][col] = cur
            ign = g[g["latency"] >= 0]
            by_k = dict(ign.groupby("ik")["latency"].mean().items())
            ign_frac = dict((g["latency"] >= 0).groupby(g["ik"]).mean()
                            .items())
            latency[name] = {
                "mean_by_k": [float(by_k.get(ik, np.nan))
                              for ik in range(n_k)],
                "frac_ignited_by_k": [float(ign_frac.get(ik, np.nan))
                                      for ik in range(n_k)],
            }
            meta = g.iloc[0]
            res[name]["meta"] = {
                "hf_id": hf_id,
                "n_layers": int(meta["n_layers"]),
                "pulse_layer": int(meta["pulse_layer"]),
                "distal_layer_min": int(meta["distal_layer_min"]),
                "d_model": int(meta["d_model"]),
                "median_norm": float(meta["median_norm"]),
            }
            print(f"  {name}: E ISI={res[name]['E']['boot']['isi'][0]:.3g} "
                  f"k_mid={res[name]['E']['fit'].get('k_mid', float('nan')):.3g}",
                  flush=True)

    # ---- choose the behavioral panel: whichever channel fits cleanly ----
    n_bad = {}
    for col in ("E_vbeh", "kl_late"):
        n_bad[col] = sum(
            degenerate(res[n][col]["boot"], res[n][col]["fit"], k_grid)
            for _h, n, _c, _l in models)
    # Fewer censored fits wins; on a tie prefer E_vbeh, which is the direct
    # clamped analogue of the Pythia figure's panel (b) (E_beh = token
    # disagreement with clean), so the two figures stay comparable
    # panel-for-panel. kl_late is the fallback: fully graded, no argmax
    # discretisation, but not comparable to the original panel.
    beh_col = "E_vbeh" if n_bad["E_vbeh"] <= n_bad["kl_late"] else "kl_late"
    beh_label = ("$E_{vbeh}$: would-be token flips (cascade severed)"
                 if beh_col == "E_vbeh"
                 else "$KL_{late}$: next-token KL, $\\tau>8$ (max-normalized)")
    beh_title = ("(b) Virtual-behavioral broadcast $E_{vbeh}$(k)"
                 if beh_col == "E_vbeh"
                 else "(b) Late next-token KL broadcast (normalized)")
    print(f"behavioral panel: {beh_col} "
          f"(degenerate fits: E_vbeh {n_bad['E_vbeh']}, "
          f"kl_late {n_bad['kl_late']} of {len(models)})")

    # ------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax_e, ax_b, ax_l = axes
    label_kw = dict(fontsize=10, fontweight="bold", va="center")
    kk = np.geomspace(k_grid[0], k_grid[-1], 300)
    end_pts = []

    for hf_id, name, color, ls in models:
        f_e = res[name]["E"]["fit"]
        m, lo, hi = boot_band(curves[name]["E"])
        ax_e.fill_between(k_grid, lo, hi, color=color, alpha=0.15, lw=0)
        ax_e.plot(k_grid, m, "o", color=color, ms=4, mew=0)
        if np.isfinite(f_e.get("isi", np.nan)):
            ax_e.plot(kk, logistic4(np.log(kk), f_e["base"], f_e["amp"],
                                    f_e["x0"], f_e["s"]),
                      ls, color=color, lw=2, label=name)
        else:
            ax_e.plot(k_grid, m, ls, color=color, lw=2, label=name)
        end_pts.append((float(m[-1]), name, color))

        m, lo, hi = boot_band(curves[name][beh_col])
        ax_b.fill_between(k_grid, lo, hi, color=color, alpha=0.15, lw=0)
        ax_b.plot(k_grid, m, ls, marker="o", color=color, ms=4, mew=0, lw=2)

        ax_l.plot(k_grid, latency[name]["mean_by_k"], ls, marker="o",
                  color=color, ms=4, mew=0, lw=2, label=name)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("pulse magnitude k  (x median residual L2 norm)")
        ax.spines[["top", "right"]].set_visible(False)

    # Direct end-labels for panel (a), spread in *display* space so
    # near-equal endpoints do not overprint (data-space nudges do not
    # compose with a log axis).
    fig.canvas.draw()
    px = [(ax_e.transData.transform((k_grid[-1], y))[1], y, nm, c)
          for y, nm, c in end_pts]
    px.sort()
    placed = []
    for disp_y, y, nm, c in px:
        if placed and disp_y - placed[-1] < 13.0:
            disp_y = placed[-1] + 13.0
        placed.append(disp_y)
    for (orig_y, y, nm, c), new_y in zip(px, placed):
        ax_e.annotate(nm, (k_grid[-1], y),
                      xytext=(6, (new_y - orig_y) * 72.0 / fig.dpi),
                      textcoords="offset points", color=c, **label_kw)

    kmids = [res[n]["E"]["fit"].get("k_mid", np.nan)
             for _h, n, _c, _l in models if n in PARAMS_B]
    kmids = [v for v in kmids
             if np.isfinite(v) and k_grid[0] <= v <= k_grid[-1]]
    if len(kmids) >= 2:
        for ax in (ax_e, ax_b):
            ax.axvspan(min(kmids), max(kmids), color="#8a8577", alpha=0.10,
                       lw=0)
        ax_e.annotate(
            f"trained $k_{{mid}}$\n{min(kmids):.2g}–{max(kmids):.2g}",
            xy=(float(np.exp(np.mean(np.log([min(kmids), max(kmids)])))),
                0.03),
            xycoords=("data", "axes fraction"),
            fontsize=9, color="#6b675e", ha="center", va="bottom")

    ax_e.set_title("(a) Internal broadcast extent E(k), KV-clamped")
    ax_e.set_ylabel("E: fraction of late & distal cells significant")
    ax_e.legend(loc="upper left", frameon=False, fontsize=9)
    ax_b.set_title(beh_title)
    ax_b.set_ylabel(beh_label)
    ax_l.set_title("(c) Distal-arrival latency vs pulse magnitude")
    ax_l.set_ylabel("mean latency of first distal activation (tokens)")
    ax_l.legend(loc="upper right", frameon=False, fontsize=9)

    meta0 = df.iloc[0]
    fig.suptitle(
        f"KV-clamped ISI dose-response across Qwen3 scale - {RUN_NAME}: "
        f"{df['prompt_id'].nunique()} prompts x {df['trial'].nunique()} "
        f"trials, {n_k} log-spaced k in [{k_grid[0]:g}, {k_grid[-1]:g}], "
        f"T={int(meta0['T'])}\n"
        "token-cascade route severed (clean stream teacher-forced every "
        "step); bands: 95% bootstrap CI over prompts; "
        "curves in (a): 4-parameter logistic fits in ln k",
        fontsize=10.5, y=1.06)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "figures",
                           "isi_qwen3_clamped_dose_response.png")
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    fig.savefig(figpath, dpi=160, bbox_inches="tight")
    rep = os.path.join(ROOT, "report", "figures",
                       "isi_qwen3_clamped_dose_response.png")
    os.makedirs(os.path.dirname(rep), exist_ok=True)
    shutil.copyfile(figpath, rep)
    print("wrote", figpath, "and", rep)

    # ------------------------------------------------- monotonicity verdict
    trained = [n for _h, n, _c, _l in models if n in PARAMS_B]
    isis = [res[n]["E"]["boot"]["isi"][0] for n in trained]
    kmid_t = [res[n]["E"]["fit"].get("k_mid", np.nan) for n in trained]
    mono_isi = all(b >= a for a, b in zip(isis, isis[1:]))
    spearman = float("nan")
    if len(trained) >= 3:
        rx = pd.Series([PARAMS_B[n] for n in trained]).rank()
        spearman = float(rx.corr(pd.Series(isis).rank()))
    sp_kmid = float("nan")
    if len(trained) >= 3:
        rx = pd.Series([PARAMS_B[n] for n in trained]).rank()
        sp_kmid = float(rx.corr(pd.Series(kmid_t).rank()))

    with open(os.path.join(RUN, "local_fits.json"), "w") as f:
        json.dump({"res": res, "latency": latency,
                   "k_grid": [float(v) for v in k_grid],
                   "behavioral_panel": beh_col,
                   "monotone_isi": bool(mono_isi),
                   "spearman_isi_vs_size": spearman,
                   "spearman_kmid_vs_size": sp_kmid}, f, indent=2,
                  default=str)

    # ------------------------------------------------------------- report
    L = []
    L.append("# KV-clamped ISI across the Qwen3 scale ladder\n")
    L.append(
        f"Run `{RUN_NAME}`: {df['prompt_id'].nunique()} prompts x {n_k} k in "
        f"[{k_grid[0]:.3g}, {k_grid[-1]:.3g}] x {df['trial'].nunique()} "
        f"trials, T={int(meta0['T'])}, bf16, l4x1, covariance-matched "
        "directions, pulse layer at 0.4 depth, distal region "
        f"l >= pulse_layer+4, tau > {int(meta0['tau_min'])}. All five "
        "conditions are pretrain-only (no chat template); the control is "
        "`Qwen3-1.7B-Base` re-initialized from config, mirroring the "
        "`pythia-410m` random-init floor of the Pythia sweep. Each "
        f"condition's null threshold comes from its own clamped k="
        f"{k_grid[0]:.3g} sham rows (99th pct), the internally consistent "
        "Casali choice.\n")
    L.append(
        "**Protocol: KV-clamp only.** Every generation step teacher-forces "
        "the clean token stream into all rows, so the visible context is "
        "identical to clean and the only carrier of the perturbation is "
        "internal KV state. This is not a stylistic choice: the unclamped "
        "companion run on these same five conditions "
        "(`results/isi-qwen3-1-lowgrid/`) reproduced the pathology of "
        "results/isi_clamped_analysis.md -- contaminated base-model sham "
        "nulls inflate the binarization threshold and push every fitted "
        "midpoint off the right edge of the grid. See the reference "
        "comparison below.\n")
    L.append("| model | layers | pulse layer | distal l>= | median resid norm |")
    L.append("|---|---|---|---|---|")
    for _h, n, _c, _l in models:
        mt = res[n]["meta"]
        L.append(f"| {n} | {mt['n_layers']} | {mt['pulse_layer']} | "
                 f"{mt['distal_layer_min']} | {mt['median_norm']:.1f} |")
    L.append("")
    titles = {"E": "Clamped mechanistic E(k)",
              "E_vbeh": "Clamped virtual-behavioral E_vbeh(k)",
              "kl_late": "Clamped late next-token KL (max-normalized)"}
    for col in cols:
        L.append(f"## {titles[col]}\n")
        L.append("| model | ISI (Hill) | k_mid | amp | delta_AIC |")
        L.append("|---|---|---|---|---|")
        for _h, n, _c, _l in models:
            b, f_ = res[n][col]["boot"], res[n][col]["fit"]
            flag = " *" if degenerate(b, f_, k_grid) else ""
            L.append(f"| {n}{flag} | {fmt_ci(b['isi'])} | "
                     f"{fmt_ci(b['k_mid'])} | "
                     f"{f_.get('amp', float('nan')):.3g} | "
                     f"{fmt_ci(b['delta_aic'])} |")
        L.append("")
        L.append("`*` = censored/degenerate fit (Hill at bound or midpoint "
                 "off-grid); do not read its point estimates.\n")
    L.append(f"Panel (b) of the figure shows **{beh_col}** "
             f"(degenerate fits across the ladder: E_vbeh {n_bad['E_vbeh']}, "
             f"kl_late {n_bad['kl_late']} of {len(models)}).\n")
    L.append("## Monotonicity with scale\n")
    L.append("Clamped mechanistic ISI by size: " + ", ".join(
        f"{n} = {res[n]['E']['boot']['isi'][0]:.3g}" for n in trained))
    L.append(f"\n- strictly monotone in scale: **{mono_isi}**")
    L.append(f"\n- Spearman(ISI, params) = {spearman:.3g}; "
             f"Spearman(k_mid, params) = {sp_kmid:.3g}\n")
    # The verdict is written by hand; preserve it across regenerations so
    # re-rendering the figure never silently drops the interpretation.
    outpath = os.path.join(ROOT, "results", "isi_qwen3_analysis.md")
    # Everything from the first hand-written heading onward is kept
    # verbatim (reference comparison, verdict, caveats, costs).
    verdict = "## Verdict\n\n(filled in by analysis)\n"
    if os.path.exists(outpath):
        prev = open(outpath).read()
        anchor = next((h for h in ("## Reference", "## Verdict")
                       if h in prev), None)
        if anchor:
            kept = prev[prev.index(anchor):]
            if "(filled in by analysis)" not in kept:
                verdict = kept
    L.append(verdict)
    with open(outpath, "w") as f:
        f.write("\n".join(L))
    print("wrote", outpath)
    for _h, n, _c, _l in models:
        b, f_ = res[n]["E"]["boot"], res[n]["E"]["fit"]
        print(f"{n:12s} ISI={fmt_ci(b['isi']):26s} "
              f"k_mid={fmt_ci(b['k_mid']):26s} "
              f"dAIC={fmt_ci(b['delta_aic']):22s} "
              f"amp={f_.get('amp', float('nan')):.3g}")
    print(f"monotone_isi={mono_isi} spearman_isi={spearman:.3g} "
          f"spearman_kmid={sp_kmid:.3g}")


if __name__ == "__main__":
    main()
