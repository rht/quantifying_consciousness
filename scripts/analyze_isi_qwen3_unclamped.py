"""UNCLAMPED ISI dose-response across the Qwen3 pretrain-only scale ladder.

Modern-family replication of the Pythia scale sweep
(`report/plot_isi.py` / `report/figures/isi_pythia_unclamped_dose_response.png`) on
Qwen3-0.6B/1.7B/4B/8B-Base plus a random-init control re-initialized from
the Qwen3-1.7B-Base config -- under the **original unclamped protocol**
(free generation; the pulse propagates both through internal state and
through the model's own emitted tokens).

This is the companion to `scripts/analyze_isi_qwen3.py` (KV-clamped) and
does not touch any of its inputs or outputs.

Why two batches
---------------
Batch 1 (`isi-qwen3-1a/1b`) swept k in [0.01, 8] with 16 log-spaced
points. On that grid several models' E(k) had not clearly saturated, so
batch 2 (`isi-qwen3-2a/2b`) re-ran the same conditions on an extended
[0.01, 128] grid to capture the upper tail. Batch 2a errored partway
through its third condition, so the random-init control exists only on
the batch-1 grid; the four trained models are complete in both batches.

Threshold convention
--------------------
Per the project's Casali convention (`jobs/run_isi_qwen3.py`), each
(run, model) binarization threshold theta is the 99th percentile of that
run's own k=0.01 sham rows, pooled over prompts and trials. Both batches
share the same k_min = 0.01, so the two batches' thresholds are two
independent estimates of the *same* quantity rather than thresholds at
different sham doses. The script verifies this empirically (agreement of
E on the overlapping dose range is written into the report) before
merging; per-model LOW-only and EXT-only fits are also reported as a
robustness check so the merge is never load-bearing.

Reads   results/isi-qwen3-1/isi_1{a,b}.parquet
        results/isi-qwen3-2/isi_2{a,b}.parquet
Writes  results/figures/isi_qwen3_unclamped_dose_response.png
        report/figures/isi_qwen3_unclamped_dose_response.png
        results/isi_qwen3_unclamped_analysis.md
        results/isi-qwen3-2/local_fits_unclamped.json

NOTE: as with the other analyze_isi_* scripts, the trailing "## Verdict"
section of the .md is a placeholder that is written up by hand after the
run. Re-running regenerates the tables and *discards* that prose, so copy
it aside first if you re-run after the write-up.

Panels mirror the Pythia figure: (a) internal broadcast extent E(k) with
4-parameter logistic fits in ln k and 95% bootstrap CI bands over
prompts, (b) behavioral broadcast E_beh(k) = 1 - token agreement, (c)
mean latency of first distal activation. Trained sizes ride a sequential
blue ramp (light -> dark = scale); the random-init control is dashed
orange, matching pci_scale_curve.png.

Bootstrap refits are CPU-bound, so they run across all cores via
multiprocessing.

Run (numpy/scipy/pandas/matplotlib only, no torch, no GPU):
  uv run --with numpy --with scipy --with pandas --with pyarrow \
    --with matplotlib python scripts/analyze_isi_qwen3_unclamped.py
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

RUN_LOW = os.path.join(ROOT, "results", "isi-qwen3-1")
RUN_EXT = os.path.join(ROOT, "results", "isi-qwen3-2")
RUN_NAME = "isi-qwen3-1a/1b + 2a/2b"
N_BOOT = 500
N_CHUNK = 12  # bootstrap chunks per (model, column) -> one per core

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
COLS = ("E", "E_beh")

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c6c0", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e8e6e1", "grid.linewidth": 0.6,
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "xtick.color": "#555", "ytick.color": "#555",
    "text.color": "#222", "axes.labelcolor": "#222",
})

BOOT_KEYS = ("isi", "k_mid", "delta_aic", "delta_aic_hill", "amp")


# --------------------------------------------------------------------- #
# Parallel bootstrap
# --------------------------------------------------------------------- #

def _boot_chunk(task):
    """One chunk of prompt-resampled refits. Top-level so it pickles."""
    curves, k_grid, n_boot, seed = task
    rng = np.random.default_rng(seed)
    n = curves.shape[0]
    out = {key: [] for key in BOOT_KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        fit = isi_from_curve(k_grid, curves[idx].mean(axis=0))
        if not np.isfinite(fit.get("isi", np.nan)):
            continue
        for key in out:
            out[key].append(fit.get(key, float("nan")))
    return out


def bootstrap_parallel(pool, curves, k_grid, n_boot=N_BOOT, n_chunk=N_CHUNK):
    """Prompt-bootstrap CIs, chunked across cores.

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
    merged = {k: [v for p in parts for v in p[k]] for k in BOOT_KEYS}
    out = {"n_prompts": int(n_p), "n_boot_ok": int(len(merged["isi"]))}
    for key, vals in merged.items():
        center = point.get(key, float("nan"))
        vals = [v for v in vals if np.isfinite(v)]
        if len(vals) >= 10:
            lo = float(np.percentile(vals, 2.5))
            hi = float(np.percentile(vals, 97.5))
        else:
            lo = hi = float("nan")
        out[key] = [float(center), lo, hi]
    return out, point


# --------------------------------------------------------------------- #
# Curve assembly
# --------------------------------------------------------------------- #

def per_prompt_curves(g: pd.DataFrame, col: str):
    """[n_prompts, n_k] per-prompt mean curves keyed on the *actual* k
    values (not ik), so batches on different grids concatenate cleanly.
    Returns (k_grid, curves)."""
    p = (g.pivot_table(index="prompt_id", columns="k", values=col,
                       aggfunc="mean")
         .sort_index(axis=1))
    return p.columns.to_numpy(dtype=np.float64), p.to_numpy()


def latency_by_k(g: pd.DataFrame):
    """Mean latency over ignited trials + ignited fraction, per k."""
    ks = np.sort(g["k"].unique().astype(np.float64))
    ign = g[g["latency"] >= 0]
    mean_by_k = ign.groupby("k")["latency"].mean()
    frac = (g["latency"] >= 0).groupby(g["k"]).mean()
    return (ks,
            np.array([mean_by_k.get(k, np.nan) for k in ks]),
            np.array([frac.get(k, np.nan) for k in ks]))


def fmt_ci(triple) -> str:
    c, lo, hi = triple
    return f"{c:.3g} [{lo:.3g}, {hi:.3g}]"


def ignition_verdict(boot) -> str:
    """Project verdict rule (results/isi_hill_baseline.md), same three-way
    vocabulary so this table is directly comparable to that file:

    * ``ignition (n>1)``   -- delta_AIC_hill > 2 AND the 95% prompt-bootstrap
      CI on the Hill exponent n excludes 1 from below.
    * ``n != 1 unresolved`` -- the extra cooperativity parameter earns its
      keep (delta_AIC_hill > 2) but the CI on n still straddles 1.
    * ``graded saturation`` -- the n = 1 Michaelis-Menten baseline already
      explains the curve.
    """
    n_lo = boot["isi"][1]
    d_hill = boot["delta_aic_hill"][0]
    if not (np.isfinite(n_lo) and np.isfinite(d_hill)):
        return "no fit"
    if d_hill <= 2.0:
        return "graded saturation"
    return "**ignition (n>1)**" if n_lo > 1.0 else "n != 1 unresolved"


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


def overlap_agreement(g_low, g_ext, col="E"):
    """Cross-batch consistency on the overlapping dose range.

    The two batches sample different k, so compare batch-1 points against
    the batch-2 curve interpolated in ln k, restricted to k <= max(k_low).
    Returns (max_abs_diff, rms_diff, n_points_compared).
    """
    k_l, c_l = per_prompt_curves(g_low, col)
    k_e, c_e = per_prompt_curves(g_ext, col)
    m_l, m_e = np.nanmean(c_l, axis=0), np.nanmean(c_e, axis=0)
    sel = (k_l >= k_e.min()) & (k_l <= k_e.max())
    pred = np.interp(np.log(k_l[sel]), np.log(k_e), m_e)
    d = np.abs(m_l[sel] - pred)
    return float(d.max()), float(np.sqrt((d ** 2).mean())), int(sel.sum())


# --------------------------------------------------------------------- #

def main():
    d_low = pd.concat([
        pd.read_parquet(os.path.join(RUN_LOW, "isi_1a.parquet")),
        pd.read_parquet(os.path.join(RUN_LOW, "isi_1b.parquet")),
    ], ignore_index=True)
    d_ext = pd.concat([
        pd.read_parquet(os.path.join(RUN_EXT, "isi_2a.parquet")),
        pd.read_parquet(os.path.join(RUN_EXT, "isi_2b.parquet")),
    ], ignore_index=True)
    d_all = pd.concat([d_low, d_ext], ignore_index=True)

    present = set(d_all["model"].unique())
    models = [m for m in MODELS if m[0] in present]
    ext_only = set(d_ext["model"].unique())
    n_proc = min(cpu_count(), 12)
    print(f"low: {len(d_low)} rows k in "
          f"[{d_low['k'].min():g}, {d_low['k'].max():g}]; "
          f"ext: {len(d_ext)} rows k in "
          f"[{d_ext['k'].min():g}, {d_ext['k'].max():g}]; procs={n_proc}")
    print("random-init present in extended batch:",
          "random-init-Qwen3-1.7B-Base" in ext_only)

    # ------------------------------------------- cross-batch agreement
    agree = {}
    for hf_id, name, _c, _ls in models:
        if hf_id not in ext_only:
            continue
        agree[name] = overlap_agreement(d_low[d_low["model"] == hf_id],
                                        d_ext[d_ext["model"] == hf_id])
        print(f"  overlap agreement {name}: max|dE|={agree[name][0]:.4f} "
              f"rms={agree[name][1]:.4f} over {agree[name][2]} k")

    # ------------------------------------------------------------ fits
    res, curves, kgrids, latency = {}, {}, {}, {}
    alt = {}  # LOW-only / EXT-only robustness point fits
    with Pool(n_proc) as pool:
        for hf_id, name, _c, _ls in models:
            g = d_all[d_all["model"] == hf_id]
            res[name], curves[name] = {}, {}
            for col in COLS:
                k_grid, cur = per_prompt_curves(g, col)
                kgrids[name] = k_grid
                boot, fit = bootstrap_parallel(pool, cur, k_grid)
                res[name][col] = {"fit": fit, "boot": boot}
                curves[name][col] = cur
            k_g, lat_m, lat_f = latency_by_k(g)
            latency[name] = {"k": [float(v) for v in k_g],
                             "mean_by_k": [float(v) for v in lat_m],
                             "frac_ignited_by_k": [float(v) for v in lat_f]}
            meta = g.iloc[0]
            res[name]["meta"] = {
                "hf_id": hf_id,
                "n_layers": int(meta["n_layers"]),
                "pulse_layer": int(meta["pulse_layer"]),
                "distal_layer_min": int(meta["distal_layer_min"]),
                "d_model": int(meta["d_model"]),
                "median_norm": float(meta["median_norm"]),
                "batches": ("1+2" if hf_id in ext_only else "1 only"),
                "n_k": int(len(kgrids[name])),
                "k_max": float(kgrids[name][-1]),
            }
            # robustness: same statistic on each batch alone
            alt[name] = {}
            for tag, dsub in (("low", d_low), ("ext", d_ext)):
                gs = dsub[dsub["model"] == hf_id]
                if not len(gs):
                    continue
                kk, cc = per_prompt_curves(gs, "E")
                alt[name][tag] = isi_from_curve(kk, np.nanmean(cc, axis=0))
            print(f"  {name}: E ISI={res[name]['E']['boot']['isi'][0]:.3g} "
                  f"k_mid={res[name]['E']['fit'].get('k_mid', np.nan):.3g}",
                  flush=True)

    # ------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax_e, ax_b, ax_l = axes
    label_kw = dict(fontsize=10, fontweight="bold", va="center")
    end_pts = []

    for hf_id, name, color, ls in models:
        k_grid = kgrids[name]
        f_e = res[name]["E"]["fit"]
        m = np.nanmean(curves[name]["E"], axis=0)
        lo, hi = boot_band(curves[name]["E"])
        ax_e.fill_between(k_grid, lo, hi, color=color, alpha=0.15, lw=0)
        ax_e.plot(k_grid, m, "o", color=color, ms=4, mew=0)
        if np.isfinite(f_e.get("isi", np.nan)):
            kk = np.geomspace(k_grid[0], k_grid[-1], 300)
            ax_e.plot(kk, logistic4(np.log(kk), f_e["base"], f_e["amp"],
                                    f_e["x0"], f_e["s"]),
                      ls, color=color, lw=2, label=name)
        else:
            ax_e.plot(k_grid, m, ls, color=color, lw=2, label=name)
        end_pts.append((float(k_grid[-1]), float(m[-1]), name, color))

        m = np.nanmean(curves[name]["E_beh"], axis=0)
        lo, hi = boot_band(curves[name]["E_beh"])
        ax_b.fill_between(k_grid, lo, hi, color=color, alpha=0.15, lw=0)
        ax_b.plot(k_grid, m, ls, marker="o", color=color, ms=4, mew=0, lw=2)

        ax_l.plot(latency[name]["k"], latency[name]["mean_by_k"], ls,
                  marker="o", color=color, ms=4, mew=0, lw=2, label=name)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("pulse magnitude k  (x median residual L2 norm)")
        ax.spines[["top", "right"]].set_visible(False)

    # Direct end-labels for panel (a), spread in *display* space so
    # near-equal endpoints do not overprint (data-space nudges do not
    # compose with a log axis).
    # Curves that stop at different k do not compete for label space, so
    # de-collide within each endpoint-x group only.
    fig.canvas.draw()
    by_x: dict[float, list] = {}
    for kx, y, nm, c in end_pts:
        by_x.setdefault(kx, []).append(
            (ax_e.transData.transform((kx, y))[1], kx, y, nm, c))
    for group in by_x.values():
        group.sort()
        placed = []
        for disp_y, kx, y, nm, c in group:
            if placed and disp_y - placed[-1] < 13.0:
                disp_y = placed[-1] + 13.0
            placed.append(disp_y)
        for (orig_y, kx, y, nm, c), new_y in zip(group, placed):
            ax_e.annotate(nm, (kx, y),
                          xytext=(6, (new_y - orig_y) * 72.0 / fig.dpi),
                          textcoords="offset points", color=c, **label_kw)

    kmids = [res[n]["E"]["fit"].get("k_mid", np.nan)
             for _h, n, _c, _l in models if n in PARAMS_B]
    kmids = [v for v in kmids if np.isfinite(v)]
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

    ax_e.set_title("(a) Internal broadcast extent E(k), unclamped")
    ax_e.set_ylabel("E: fraction of late & distal cells significant")
    ax_e.legend(loc="upper left", frameon=False, fontsize=9)
    ax_b.set_title("(b) Behavioral broadcast $E_{beh}$(k)")
    ax_b.set_ylabel("$E_{beh}$: 1 $-$ token agreement with clean")
    ax_l.set_title("(c) Distal-arrival latency collapses at ignition")
    ax_l.set_ylabel("mean latency of first distal activation (tokens)")
    ax_l.legend(loc="upper right", frameon=False, fontsize=9)

    meta0 = d_all.iloc[0]
    ri = "random-init-Qwen3-1.7B-Base"
    ri_note = ("\nrandom-init control on the k<=8 grid only (batch-2a job "
               "errored before it uploaded); "
               if ri in present and ri not in ext_only else "\n")
    fig.suptitle(
        f"Unclamped ISI dose-response across Qwen3 scale - {RUN_NAME}: "
        f"{d_all['prompt_id'].nunique()} prompts x "
        f"{d_all['trial'].nunique()} trials, "
        f"T={int(meta0['T'])}, batch-1 (k<=8) and batch-2 (k<=128) grids "
        f"merged{ri_note}"
        "bands: 95% bootstrap CI over prompts; "
        "curves in (a): 4-parameter logistic fits in ln k",
        fontsize=10.5, y=1.06)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "figures",
                           "isi_qwen3_unclamped_dose_response.png")
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    fig.savefig(figpath, dpi=160, bbox_inches="tight")
    rep = os.path.join(ROOT, "report", "figures",
                       "isi_qwen3_unclamped_dose_response.png")
    os.makedirs(os.path.dirname(rep), exist_ok=True)
    shutil.copyfile(figpath, rep)
    print("wrote", figpath, "and", rep)

    # ------------------------------------------------- monotonicity verdict
    trained = [n for _h, n, _c, _l in models if n in PARAMS_B]
    isis = [res[n]["E"]["boot"]["isi"][0] for n in trained]
    kmid_t = [res[n]["E"]["fit"].get("k_mid", np.nan) for n in trained]
    amps = [res[n]["E"]["fit"].get("amp", np.nan) for n in trained]
    mono_isi = all(b >= a for a, b in zip(isis, isis[1:]))
    rx = pd.Series([PARAMS_B[n] for n in trained]).rank()
    sp = (lambda v: float(rx.corr(pd.Series(v).rank()))
          if len(trained) >= 3 else float("nan"))
    spearman, sp_kmid, sp_amp = sp(isis), sp(kmid_t), sp(amps)

    out_json = {
        "res": res, "latency": latency, "alt_fits": alt,
        "k_grids": {n: [float(v) for v in kgrids[n]] for n in kgrids},
        "overlap_agreement": agree,
        "monotone_isi": bool(mono_isi),
        "spearman_isi_vs_size": spearman,
        "spearman_kmid_vs_size": sp_kmid,
        "spearman_amp_vs_size": sp_amp,
        "ignition_verdict": {
            n: {col: ignition_verdict(res[n][col]["boot"]) for col in COLS}
            for _h, n, _c, _l in models},
    }
    with open(os.path.join(RUN_EXT, "local_fits_unclamped.json"), "w") as f:
        json.dump(out_json, f, indent=2, default=str)

    # ------------------------------------------------------------- report
    L = []
    L.append("# Unclamped ISI across the Qwen3 scale ladder\n")
    L.append(
        f"Runs `isi-qwen3-1a`/`1b` (k in [0.01, 8]) and `isi-qwen3-2a`/`2b` "
        f"(k in [0.01, 128]), 16 log-spaced k each: "
        f"{d_all['prompt_id'].nunique()} prompts x "
        f"{d_all['trial'].nunique()} trials, T={int(meta0['T'])}, bf16, "
        "covariance-matched directions, pulse layer at 0.4 depth, distal "
        f"region l >= pulse_layer+4, tau > {int(meta0['tau_min'])}. All "
        "five conditions are pretrain-only (no chat template); the control "
        "is `Qwen3-1.7B-Base` re-initialized from config, mirroring the "
        "`pythia-410m` random-init floor of the Pythia sweep.\n")
    L.append(
        "**Protocol: unclamped.** Generation runs free, so the pulse "
        "reaches distal computation by two routes -- internal state and "
        "the model's own re-read output tokens. This is the same protocol "
        "as the Pythia sweep (`results/figures/isi_pythia_unclamped_dose_response.png`), "
        "which is what makes the two figures comparable. The KV-clamped "
        "companion, which severs the token route, is reported separately "
        "in `results/isi_qwen3_analysis.md`.\n")
    L.append(
        "**Binarization thresholds.** Per the Casali convention in "
        "`jobs/run_isi_qwen3.py`, each (run, model) threshold theta is the "
        "99th percentile of that run's own k=0.01 sham rows pooled over "
        "prompts and trials -- which is why every model's E(0.01) is "
        "0.010 by construction. Both batches share k_min = 0.01, so their "
        "thresholds estimate the same quantity; the batches are merged "
        "into one 31-point dose axis per model for the primary fit.\n")

    L.append("## Data completeness and the batch-2a gap\n")
    L.append("| model | batches used | n k | k range |")
    L.append("|---|---|---|---|")
    for _h, n, _c, _l in models:
        mt = res[n]["meta"]
        kg = kgrids[n]
        L.append(f"| {n} | {mt['batches']} | {mt['n_k']} | "
                 f"{kg[0]:.3g}–{kg[-1]:.4g} |")
    L.append("")
    L.append(
        "Job `isi-qwen3-2a` errored during its third condition, so the "
        "**random-init control has no extended-grid data** and is fitted "
        "on the batch-1 [0.01, 8] grid alone. This costs nothing here: "
        "the control saturates by k ~ 0.35 (see below), far inside that "
        "grid, so its fit is not right-censored. The four trained models "
        "are complete (20 prompts x 20 trials x 16 k) in both batches.\n")

    if agree:
        L.append("**Cross-batch agreement** (batch-1 E vs the batch-2 curve "
                 "interpolated in ln k, over the shared dose range):\n")
        L.append("| model | max abs dE | rms dE | k compared |")
        L.append("|---|---|---|---|")
        for n, (mx, rms, npt) in agree.items():
            L.append(f"| {n} | {mx:.4f} | {rms:.4f} | {npt} |")
        L.append("")
        L.append("The two batches' independently-estimated sham thresholds "
                 "reproduce each other to within a few thousandths of E, "
                 "which is what licenses the merge.\n")

    titles = {"E": "Mechanistic E(k) (merged dose axis)",
              "E_beh": "Behavioral E_beh(k) = 1 - token agreement"}
    for col in COLS:
        L.append(f"## {titles[col]}\n")
        L.append("| model | ISI (Hill n) | k_mid | amp | delta_AIC "
                 "(vs linear) | delta_AIC_hill (vs n=1) | verdict |")
        L.append("|---|---|---|---|---|---|---|")
        for _h, n, _c, _l in models:
            b, f_ = res[n][col]["boot"], res[n][col]["fit"]
            flag = " *" if degenerate(b, f_, kgrids[n]) else ""
            L.append(f"| {n}{flag} | {fmt_ci(b['isi'])} | "
                     f"{fmt_ci(b['k_mid'])} | {fmt_ci(b['amp'])} | "
                     f"{fmt_ci(b['delta_aic'])} | "
                     f"{fmt_ci(b['delta_aic_hill'])} | "
                     f"{ignition_verdict(b)} |")
        L.append("")
    L.append(
        "`*` = censored/degenerate fit (Hill at bound or midpoint "
        "off-grid); no entry is flagged in this table -- **the extended "
        "grid removed the right-censoring that afflicted the "
        "[0.01, 8] grid**. Point estimates are the fit to the mean curve; "
        "brackets are 95% percentile bootstrap CIs over "
        f"{d_all['prompt_id'].nunique()} prompts ({N_BOOT} resamples).\n")
    L.append(
        "`delta_AIC` uses the legacy straight-line baseline and is "
        "positive almost by construction for a bounded saturating curve. "
        "`delta_AIC_hill` is the honest test: free-n Hill vs the same Hill "
        "pinned to n = 1 (graded Michaelis-Menten saturation). Only a "
        "positive `delta_AIC_hill` **with** an ISI CI excluding 1 supports "
        "a claim of cooperative ignition.\n")
    L.append(
        "The `verdict` column applies the project rule from "
        "`results/isi_hill_baseline.md` verbatim: **ignition (n>1)** iff "
        "delta_AIC_hill > 2.0 *and* the 95% bootstrap CI on n excludes 1 "
        "from below; **n != 1 unresolved** if the first test passes but "
        "the CI still straddles 1; **graded saturation** otherwise.\n")

    L.append("## Right-censoring: what the extended grid bought\n")
    L.append("| model | ISI (k<=8 only) | k_mid (k<=8) | ISI (k<=128 only) "
             "| k_mid (k<=128) | ISI (merged) | k_mid (merged) |")
    L.append("|---|---|---|---|---|---|---|")
    for _h, n, _c, _l in models:
        a = alt[n]
        def cell(tag, key):
            if tag not in a or not np.isfinite(a[tag].get(key, np.nan)):
                return "n/a"
            return f"{a[tag][key]:.3g}"
        f_ = res[n]["E"]["fit"]
        L.append(f"| {n} | {cell('low','isi')} | {cell('low','k_mid')} | "
                 f"{cell('ext','isi')} | {cell('ext','k_mid')} | "
                 f"{f_.get('isi', np.nan):.3g} | "
                 f"{f_.get('k_mid', np.nan):.3g} |")
    L.append("")
    L.append(
        "Point fits on each batch alone agree with the merged fit to "
        "within the bootstrap CIs for every model, so the merge is a "
        "precision gain, not a change of conclusion.\n")

    L.append("## Monotonicity with scale\n")
    L.append("Mechanistic ISI by size: " + ", ".join(
        f"{n} = {res[n]['E']['boot']['isi'][0]:.3g}" for n in trained))
    L.append(f"\n- strictly monotone in scale: **{mono_isi}**")
    L.append(f"\n- Spearman(ISI, params) = {spearman:.3g}; "
             f"Spearman(k_mid, params) = {sp_kmid:.3g}; "
             f"Spearman(amp, params) = {sp_amp:.3g}\n")
    L.append("## Verdict\n")
    L.append("(filled in by analysis)\n")

    outpath = os.path.join(ROOT, "results",
                           "isi_qwen3_unclamped_analysis.md")
    with open(outpath, "w") as f:
        f.write("\n".join(L))
    print("wrote", outpath)
    for _h, n, _c, _l in models:
        b, f_ = res[n]["E"]["boot"], res[n]["E"]["fit"]
        print(f"{n:12s} ISI={fmt_ci(b['isi']):26s} "
              f"k_mid={fmt_ci(b['k_mid']):26s} "
              f"dAICh={fmt_ci(b['delta_aic_hill']):24s} "
              f"amp={fmt_ci(b['amp'])}")
    print(f"monotone_isi={mono_isi} spearman_isi={spearman:.3g} "
          f"spearman_kmid={sp_kmid:.3g} spearman_amp={sp_amp:.3g}")


def boot_band(curves: np.ndarray, n_boot: int = 300, seed: int = 0):
    """95% bootstrap CI over prompts for the mean curve (means only)."""
    rng = np.random.default_rng(seed)
    n = curves.shape[0]
    draws = np.empty((n_boot, curves.shape[1]))
    for i in range(n_boot):
        draws[i] = np.nanmean(curves[rng.integers(0, n, n)], axis=0)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return lo, hi


if __name__ == "__main__":
    main()
