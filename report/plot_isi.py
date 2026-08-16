"""ISI dose-response figure for the CANDLE report.

Panels: (a) internal broadcast extent E(k) with 4-param logistic fits,
(b) behavioral broadcast E_beh(k), (c) ignition latency vs k.
Trained Pythia on a sequential blue ramp (light -> dark = scale);
random-init control dashed orange, matching pci_scale_curve.png conventions.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/home/rht/github/repos/apart_hackathons/digital_minds/quantifying_consciousness"
df = pd.read_parquet(f"{ROOT}/results/isi-full-1/isi.parquet")
summary = json.load(open(f"{ROOT}/results/isi-full-1/summary.json"))

MODELS = [
    ("EleutherAI/pythia-70m", "70m", "#74a9cf", "-"),
    ("EleutherAI/pythia-410m", "410m", "#2b8cbe", "-"),
    ("EleutherAI/pythia-1.4b", "1.4b", "#045a8d", "-"),
    ("EleutherAI/pythia-2.8b", "2.8b", "#023858", "-"),
    ("random-init-pythia-410m", "random-init", "#d95f02", "--"),
]

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c6c0", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e8e6e1", "grid.linewidth": 0.6,
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "xtick.color": "#555", "ytick.color": "#555",
    "text.color": "#222", "axes.labelcolor": "#222",
})


def logistic4(x, base, amp, x0, s):
    return base + amp / (1.0 + np.exp(-(x - x0) / s))


def prompt_ci(sub, col):
    """Mean curve over k + 95% CI over per-prompt means."""
    per_prompt = sub.groupby(["prompt_id", "k"])[col].mean().unstack("k")
    mean = per_prompt.mean(axis=0)
    n = per_prompt.shape[0]
    boot = np.empty((300, mean.size))
    rng = np.random.default_rng(0)
    vals = per_prompt.to_numpy()
    for i in range(300):
        boot[i] = vals[rng.integers(0, n, n)].mean(axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return mean.index.to_numpy(), mean.to_numpy(), lo, hi


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
ax_e, ax_b, ax_l = axes

label_kw = dict(fontsize=10, fontweight="bold", va="center")
# stagger panel-(a) endpoint labels so near-equal endpoints don't collide
dy_a = {"70m": -6, "410m": 6, "1.4b": 0, "2.8b": 0, "random-init": 0}

for hf_id, name, color, ls in MODELS:
    sub = df[df["model"] == hf_id]
    fit = summary["models"][hf_id]["E"]["fit"]
    lat = summary["models"][hf_id]["latency"]

    # (a) internal broadcast extent
    k, m, lo, hi = prompt_ci(sub, "E")
    ax_e.fill_between(k, lo, hi, color=color, alpha=0.15, lw=0)
    ax_e.plot(k, m, "o", color=color, ms=4, mew=0)
    kk = np.geomspace(k.min(), k.max(), 200)
    ax_e.plot(kk, logistic4(np.log(kk), fit["base"], fit["amp"], fit["x0"],
                            fit["s"]), ls, color=color, lw=2, label=name)
    ax_e.annotate(name, (k[-1], m[-1]), xytext=(6, dy_a[name]),
                  textcoords="offset points", color=color, **label_kw)

    # (b) behavioral broadcast
    k, m, lo, hi = prompt_ci(sub, "E_beh")
    ax_b.fill_between(k, lo, hi, color=color, alpha=0.15, lw=0)
    ax_b.plot(k, m, ls, marker="o", color=color, ms=4, mew=0, lw=2)

    # (c) ignition latency (mean over ignited trials, by k)
    ax_l.plot(summary["k_grid"], lat["mean_by_k"], ls, marker="o",
              color=color, ms=4, mew=0, lw=2, label=name)

for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("pulse magnitude k  (x median residual L2 norm)")
    ax.spines[["top", "right"]].set_visible(False)

# shared ignition-threshold band k_mid ~ 1.9-2.0 for trained >= 410m
for ax in (ax_e, ax_b):
    ax.axvspan(1.77, 2.38, color="#8a8577", alpha=0.10, lw=0)
ax_e.annotate("shared threshold\n$k_{mid}\\approx1.9$–$2.0$", (2.05, 0.205),
              fontsize=9, color="#6b675e", ha="center")

ax_e.set_title("(a) Internal broadcast extent E(k)")
ax_e.set_ylabel("E: fraction of late & distal cells significant")
ax_e.legend(loc="upper left", frameon=False, fontsize=9)
ax_b.set_title("(b) Behavioral broadcast $E_{beh}$(k)")
ax_b.set_ylabel("$E_{beh}$: 1 $-$ token agreement with clean")
ax_l.set_title("(c) Distal-arrival latency collapses at ignition")
ax_l.set_ylabel("mean latency of first distal activation (tokens)")
ax_l.legend(loc="center left", frameon=False, fontsize=9)
ax_l.annotate("sub-threshold: late stochastic\narrival via autoregressive loop",
              (0.11, 24.3), fontsize=9, color="#6b675e")
ax_l.annotate("supra-threshold: distal region\nreached at $\\tau=0$ (feedforward)",
              (0.35, 3.0), fontsize=9, color="#6b675e")

fig.suptitle(
    "ISI dose-response across Pythia scale - isi-full-1: 20 prompts x 20 trials, "
    "16 log-spaced k, T=64; bands: 95% bootstrap CI over prompts; curves in (a): "
    "4-parameter logistic fits in ln k",
    fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(f"{ROOT}/results/figures/isi_pythia_unclamped_dose_response.png", dpi=160,
            bbox_inches="tight")
print("saved")
