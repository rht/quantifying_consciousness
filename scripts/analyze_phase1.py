#!/usr/bin/env python3
"""Phase-1 re-analysis: size-robust PCI variants from saved Delta matrices.

Numpy-only; runs locally (no torch, no GPU). Reads the per-model
matrices_*.npz saved by jobs/run_pci.py (per-trial Delta matrices + pooled
null threshold), recomputes B, and scores every trial with:

  - pci        raw Casali normalization (parity check vs the job's parquet)
  - pci_ss     shuffle-surrogate normalization (size-robust headline)
  - pci_cg     Casali normalization on the fixed 6-layer common grid
  - pci_ss_row / pci_ss_col   marginal-preserving shuffle diagnostics

Aggregation: mean over trials per prompt, bootstrap CI over prompts
(candle.stats.bootstrap_ci). Outputs:

  results/phase1_robust_summary.json
  results/figures/pci_scale_curve.png

Usage: python3 scripts/analyze_phase1.py [--run results/phase1-full-3]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from candle.pci import binarize, casali_pci, common_grid_pci, shuffle_pci  # noqa: E402
from candle.stats import bootstrap_ci  # noqa: E402

# (label in npz, pretty name, total params, is_control)
MODELS = [
    ("EleutherAI/pythia-70m", "pythia-70m", 70_426_624, False),
    ("EleutherAI/pythia-410m", "pythia-410m", 405_334_016, False),
    ("EleutherAI/pythia-1.4b", "pythia-1.4b", 1_414_647_808, False),
    ("EleutherAI/pythia-2.8b", "pythia-2.8b", 2_775_208_960, False),
    ("random-init-pythia-410m", "random-init-410m", 405_334_016, True),
]

N_SHUF_FULL = 20
N_SHUF_MARG = 10
COMMON_L = 6


def score_model(npz_path: Path) -> dict:
    z = np.load(npz_path, allow_pickle=False)
    deltas = z["deltas"].astype(np.float32)  # [P, N, L, T]
    theta = z["theta"].astype(np.float32)  # [L, T]
    P, N, L, T = deltas.shape
    t0 = time.time()

    per_trial = {k: np.zeros((P, N)) for k in
                 ("pci", "pci_ss", "pci_cg", "pci_ss_row", "pci_ss_col",
                  "mean_B")}
    B_sum = np.zeros((L, T), dtype=np.float64)
    example_B = None
    for pi in range(P):
        for ti in range(N):
            B = binarize(deltas[pi, ti], theta)
            B_sum += B
            if example_B is None and 0.01 < B.mean() < 0.5:
                example_B = B.copy()
            seed = 1000 * pi + ti  # deterministic, distinct per trial
            pci, extent = casali_pci(B)
            per_trial["pci"][pi, ti] = pci
            per_trial["mean_B"][pi, ti] = extent
            per_trial["pci_ss"][pi, ti] = shuffle_pci(
                B, n_shuffles=N_SHUF_FULL, seed=seed)["pci_ss"]
            per_trial["pci_cg"][pi, ti] = common_grid_pci(B, COMMON_L)[0]
            per_trial["pci_ss_row"][pi, ti] = shuffle_pci(
                B, n_shuffles=N_SHUF_MARG, seed=seed, mode="row")["pci_ss"]
            per_trial["pci_ss_col"][pi, ti] = shuffle_pci(
                B, n_shuffles=N_SHUF_MARG, seed=seed, mode="col")["pci_ss"]

    out = {"n_layers": int(L), "T": int(T),
           "pulse_layer": int(z["pulse_layer"]),
           "B_mean_map": B_sum / (P * N),
           "example_B": example_B,
           "wall_s": time.time() - t0}
    for k, v in per_trial.items():
        per_prompt = v.mean(axis=1)  # mean over trials, per prompt
        mean, lo, hi = bootstrap_ci(per_prompt, seed=0)
        out[k] = {"mean": mean, "lo": lo, "hi": hi}
        out[k + "_per_prompt"] = per_prompt
    return out


# ---------------------------------------------------------------- figure ----

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"  # trained series
ORANGE = "#eb6834"  # random-init control
BLUE_DEEP = "#0d366b"  # sequential ramp far end


def make_figure(results: dict, fig_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlecolor": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    })

    trained = [(m, n, p) for m, n, p, ctl in MODELS if not ctl]
    control = next(m for m, n, p, ctl in MODELS if ctl)

    fig = plt.figure(figsize=(9.6, 6.4), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.42,
                          wspace=0.28, left=0.075, right=0.955, top=0.87,
                          bottom=0.09)

    def scale_panel(ax, key, title, ylabel):
        xs = [p for _, _, p in trained]
        ys = [results[m][key]["mean"] for m, _, _ in trained]
        los = [results[m][key]["lo"] for m, _, _ in trained]
        his = [results[m][key]["hi"] for m, _, _ in trained]
        r = results[control][key]
        ax.set_xscale("log")
        # random-init: flat dashed reference with CI band
        ax.axhspan(r["lo"], r["hi"], color=ORANGE, alpha=0.12, lw=0)
        ax.axhline(r["mean"], color=ORANGE, ls="--", lw=2,
                   label="random-init 410m (control)")
        ax.errorbar(xs, ys, yerr=[np.subtract(ys, los), np.subtract(his, ys)],
                    color=BLUE, lw=2, marker="o", ms=5, capsize=3,
                    label="Pythia (trained)")
        for x, y, (_, name, _) in zip(xs, ys, trained):
            ax.annotate(name.replace("pythia-", ""), (x, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=INK2)
        ax.set_title(title, fontsize=10, loc="left", pad=8)
        ax.set_xlabel("Parameters")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=3, colors=MUTED)

    ax1 = fig.add_subplot(gs[0, 0])
    scale_panel(ax1, "pci_ss",
                "Shuffle-surrogate PCI (size-robust)",
                "PCI$_{ss}$ = c(B) / c(shuffled B)")
    ax1.legend(frameon=False, fontsize=8, loc="best", labelcolor=INK2)

    ax2 = fig.add_subplot(gs[0, 1])
    scale_panel(ax2, "pci_cg",
                f"Common-grid PCI (all models on {COMMON_L}×64)",
                "Casali PCI on fixed grid")

    # ---- bottom row: mean B-matrix heatmaps, shared color scale ----
    cmap = LinearSegmentedColormap.from_list("blues", [SURFACE, BLUE, BLUE_DEEP])
    # the tau=0 pulse column is significant by construction (P ~= 1) and
    # would saturate the shared scale; cap at the post-pulse 99th percentile
    vmax = max(float(np.percentile(results[m]["B_mean_map"][:, 1:], 99))
               for m, *_ in MODELS)
    sub = gs[1, :].subgridspec(1, len(MODELS) + 1,
                               width_ratios=[1] * len(MODELS) + [0.06],
                               wspace=0.15)
    im = None
    for i, (m, name, _, ctl) in enumerate(MODELS):
        ax = fig.add_subplot(sub[0, i])
        M = results[m]["B_mean_map"]
        im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap,
                       vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{name}\nPCI$_{{ss}}$={results[m]['pci_ss']['mean']:.2f}",
                     fontsize=8, color=ORANGE if ctl else INK)
        ax.set_xlabel("token offset τ", fontsize=8)
        if i == 0:
            ax.set_ylabel("layer", fontsize=8)
        # pulse site marker: layer row at tau=0
        ax.plot(0, results[m]["pulse_layer"], marker=">", color=ORANGE,
                ms=6, clip_on=False)
        ax.tick_params(length=2, labelsize=7, colors=MUTED)
        for s in ax.spines.values():
            s.set_color(GRID)
    cax = fig.add_subplot(sub[0, -1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("P(significant)", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_color(GRID)

    fig.suptitle("LLM-PCI across Pythia scale — size-robust normalizations",
                 fontsize=12, x=0.075, y=0.992, ha="left", color=INK)
    fig.text(0.075, 0.948,
             "20 prompts × 20 trials, T=64; error bars: 95% bootstrap CI "
             "over prompts.", fontsize=8, color=INK2)
    fig.text(0.075, 0.923,
             "Bottom: evoked-response significance maps, mean of binary B "
             "over trials (τ=0 pulse column saturates); ▸ = pulse site.",
             fontsize=8, color=INK2)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    print(f"figure -> {fig_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/phase1-full-3")
    args = ap.parse_args()
    run_dir = (REPO / args.run) if not Path(args.run).is_absolute() else Path(args.run)

    results = {}
    for label, name, params, ctl in MODELS:
        npz = run_dir / f"matrices_{label.replace('/', '_')}.npz"
        print(f"scoring {label} ...", flush=True)
        results[label] = score_model(npz)
        r = results[label]
        print(f"  L={r['n_layers']} pci={r['pci']['mean']:.3f} "
              f"pci_ss={r['pci_ss']['mean']:.3f} "
              f"[{r['pci_ss']['lo']:.3f},{r['pci_ss']['hi']:.3f}] "
              f"pci_cg={r['pci_cg']['mean']:.3f} "
              f"row={r['pci_ss_row']['mean']:.3f} "
              f"col={r['pci_ss_col']['mean']:.3f} "
              f"extent={r['mean_B']['mean']:.4f} ({r['wall_s']:.0f}s)",
              flush=True)

    # parity check against the job's own parquet scalars
    try:
        import pandas as pd
        df = pd.read_parquet(run_dir / "pci.parquet")
        for label, *_ in MODELS:
            job = df[df.model == label].groupby("prompt_id")["pci"].mean().mean()
            here = results[label]["pci"]["mean"]
            dev = abs(job - here)
            flag = "OK" if dev < 0.02 else "MISMATCH"
            print(f"parity {label}: job={job:.4f} local={here:.4f} [{flag}]")
    except Exception as e:  # pyarrow may be missing locally
        print(f"parity check skipped: {e}")

    summary = {}
    for label, name, params, ctl in MODELS:
        r = results[label]
        M = r["B_mean_map"]
        summary[label] = {
            "name": name, "params": params, "control": ctl,
            "n_layers": r["n_layers"],
            # echo persistence: mean P(significant) early vs late after pulse
            "extent_tau_1_8": float(M[:, 1:9].mean()),
            "extent_tau_33_64": float(M[:, 33:].mean()),
            **{k: [r[k]["mean"], r[k]["lo"], r[k]["hi"]]
               for k in ("pci", "pci_ss", "pci_cg", "pci_ss_row",
                         "pci_ss_col", "mean_B")},
        }
    out_json = run_dir.parent / "phase1_robust_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"summary -> {out_json}")

    make_figure(results, run_dir.parent / "figures" / "pci_scale_curve.png")


if __name__ == "__main__":
    main()
