"""Local TIH re-analysis from the raw per-trial curves (no GPU needed).

Reads <run>/curves_*.npz (per-trial D(tau) and KL(tau) for the unclamped /
clamped / lobotomy protocols), refits everything locally, and writes:

  results/tih_analysis_summary.json   per-model indices + CIs + verdict data
  results/figures/tih_decay_curves.png  clamped vs unclamped vs lobotomy

Why refit: the in-job D(tau) exponential fits are flat-flagged for the
larger trained models because D has a *persistent floor* (the pulsed KV
entry is re-read by every future attention step, leaving a permanent
hidden-state imprint), while the next-token KL decays cleanly. So the
transient horizon is measured on both D and KL curves here, with the KL
fit (lam_KL) and the nonparametric TIH50 as the headline indices, plus an
absolute response gate (KL at tau=1) that separates "long relative decay of
a vanishing response" (random-init) from genuine temporal integration.

Usage:
  python scripts/analyze_tih.py --run results/tih-full-1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from candle.stats import bootstrap_ci  # noqa: E402
from candle.tih import (  # noqa: E402
    bootstrap_curve_stat,
    fit_decay,
    lam_stat,
    tih50,
    tih50_stat,
)

KL_RESPONSE_GATE = 0.01  # nats at tau=1: below this, "no response to decay"


def analyze_model(npz_path: str, n_boot: int) -> tuple[str, dict]:
    z = np.load(npz_path, allow_pickle=False)
    label = str(z["label"])
    T = int(z["T"])
    tau = np.arange(T, dtype=np.float64)
    protos = [p for p in ("unclamped", "clamped", "lobotomy")
              if f"D_{p}" in z.files]
    out: dict = {"T": T, "n_layers": int(z["n_layers"]),
                 "pulse_layer": int(z["pulse_layer"]), "protocols": {}}
    for pr in protos:
        D = np.asarray(z[f"D_{pr}"], dtype=np.float64)   # [n_p, n_t, T]
        KL = np.asarray(z[f"KL_{pr}"], dtype=np.float64)
        Dp = np.nanmean(D, axis=1)    # per-prompt mean curves [n_p, T]
        KLp = np.nanmean(KL, axis=1)
        mean_D = np.nanmean(Dp, axis=0)
        mean_KL = np.nanmean(KLp, axis=0)
        fit_D = fit_decay(tau[1:], mean_D[1:])
        fit_KL = fit_decay(tau[1:], mean_KL[1:])
        t50 = tih50(tau, mean_KL, ref_tau=1.0)
        kl1_trials = KL[:, :, 1].ravel()
        # per-trial TIH50, medianed within prompt, bootstrapped over prompts
        # (robust to the heavy-tailed prompt distribution that dominates the
        # mean-curve variant)
        t50_prompt_med = np.array([
            np.nanmedian([tih50(tau, KL[p_i, t_i])["tih50"]
                          for t_i in range(KL.shape[1])])
            for p_i in range(KL.shape[0])
        ])
        res = {
            # headline indices (prompt-bootstrap CIs)
            "lam_KL": bootstrap_curve_stat(
                KLp[:, 1:], tau[1:], lam_stat, n_boot=n_boot, seed=0)["value"],
            "tih50": bootstrap_curve_stat(
                KLp, tau, tih50_stat, n_boot=n_boot, seed=0)["value"],
            "lam_D": bootstrap_curve_stat(
                Dp[:, 1:], tau[1:], lam_stat, n_boot=n_boot, seed=0)["value"],
            "tih50_trial_median": list(bootstrap_ci(t50_prompt_med, seed=0)),
            # response magnitude gate
            "kl1_mean": float(np.nanmean(kl1_trials)),
            "kl1_median": float(np.nanmedian(kl1_trials)),
            "responsive_frac": float(np.nanmean(kl1_trials > KL_RESPONSE_GATE)),
            # persistence diagnostics
            "D_floor_c": float(fit_D["c"]),
            "D_flat": bool(fit_D["flat"]),
            "D1": float(mean_D[1]),
            "D_last": float(mean_D[-1]),
            "KL_last": float(mean_KL[-1]),
            "tih50_mean_curve": float(t50["tih50"]),
            "tih50_censored": bool(t50["censored"]),
            "fit_KL_mean_curve": {k: float(fit_KL[k]) for k in
                                  ("A", "lam", "c", "r2", "delta_aic")},
            "mean_D_curve": [float(v) for v in mean_D],
            "mean_KL_curve": [float(v) for v in mean_KL],
        }
        out["protocols"][pr] = res
    return label, out


def make_figure(models: dict, order: list[str], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # dataviz reference palette (light mode), slots 1-3 (all-pairs safe)
    C = {"clamped": "#2a78d6", "unclamped": "#eb6834", "lobotomy": "#1baf7a"}
    SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9"

    present = [m for m in order if m in models]
    fig, axes = plt.subplots(
        2, len(present), figsize=(3.0 * len(present), 5.6),
        sharex=True, sharey="row")
    fig.patch.set_facecolor(SURFACE)
    for j, m in enumerate(present):
        prot = models[m]["protocols"]
        T = models[m]["T"]
        tau = np.arange(1, T)
        for row, key, ylab in ((0, "mean_KL_curve", "KL(τ)  [nats]"),
                               (1, "mean_D_curve", "D(τ)")):
            ax = axes[row, j]
            ax.set_facecolor(SURFACE)
            for pr in ("unclamped", "clamped", "lobotomy"):
                if pr not in prot:
                    continue
                y = np.asarray(prot[pr][key][1:], dtype=float)
                ax.plot(tau, np.maximum(y, 1e-6), color=C[pr], lw=2)
            ax.set_yscale("log")
            ax.grid(True, color=GRID, lw=0.75)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=8)
            if row == 0:
                ax.set_title(m.replace("EleutherAI/", ""), fontsize=9,
                             color=INK)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9, color=INK)
            if row == 1:
                ax.set_xlabel("τ (tokens after pulse)", fontsize=8,
                              color=MUTED)
    from matplotlib.lines import Line2D
    fig.legend(
        handles=[Line2D([], [], color=C[pr], lw=2,
                        label={"unclamped": "unclamped (free-running)",
                               "clamped": "clamped (KV-only route)",
                               "lobotomy": "KV-lobotomy (P7)"}[pr])
                 for pr in ("unclamped", "clamped", "lobotomy")],
        loc="lower center", ncol=3, fontsize=9, frameon=False,
        labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "TIH decay: internal (KV-clamped) memory fades; output-laundered "
        "(unclamped) memory compounds; KV-lobotomy severs it exactly",
        fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/tih-full-1")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--out", default="results/tih_analysis_summary.json")
    ap.add_argument("--fig", default="results/figures/tih_decay_curves.png")
    args = ap.parse_args()

    models = {}
    for path in sorted(glob.glob(os.path.join(args.run, "curves_*.npz"))):
        label, res = analyze_model(path, args.n_boot)
        models[label] = res
        print(f"analyzed {label}")

    order = ["EleutherAI/pythia-70m", "EleutherAI/pythia-410m",
             "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b",
             "random-init-pythia-410m"]

    summary = {"run": args.run, "kl_response_gate": KL_RESPONSE_GATE,
               "models": models}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out}")

    fmt = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:.2f}"
    ci = lambda x: f"{fmt(x[0])} [{fmt(x[1])},{fmt(x[2])}]"
    print(f"\n{'model':26s} {'proto':10s} {'lam_KL [CI]':24s} "
          f"{'tih50 [CI]':24s} {'t50med [CI]':22s} {'lam_D [CI]':24s} "
          f"{'KL1':>8s} {'resp%':>6s} {'D_floor':>8s}")
    for m in order:
        if m not in models:
            continue
        for pr, r in models[m]["protocols"].items():
            print(f"{m:26s} {pr:10s} {ci(r['lam_KL']):24s} "
                  f"{ci(r['tih50']):24s} {ci(r['tih50_trial_median']):22s} "
                  f"{ci(r['lam_D']):24s} "
                  f"{r['kl1_mean']:8.4f} {100*r['responsive_frac']:5.1f}% "
                  f"{r['D_floor_c']:8.3f}")
    make_figure(models, order, args.fig)


if __name__ == "__main__":
    main()
