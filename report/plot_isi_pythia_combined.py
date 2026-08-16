"""Combined free-running vs KV-clamped ISI figure for the CANDLE report.

Replaces the two separate three-panel Pythia ISI figures (plot_isi.py /
plot_isi_clamped.py) with one figure that puts the protocol contrast at the
center: (a) free-running E(k) from isi-full-1 — the clean, cascade-amplified
scale ladder; (b) KV-clamped E(k) from isi-clamped-pythia-1 — the trained
gate survives at a shared k_mid but the top-of-ladder amplitude growth
flattens (1.4b ~ 2.8b) and random-init floods; (c) distal-arrival latency
from the clamped run — the inverted-latency signature with the
autoregressive cascade severed.

The two protocols are binarized against different sham nulls, so (a) and (b)
keep independent y-scales: within-panel orderings and shapes are the
comparable objects, not absolute levels across panels.

Trained Pythia on a sequential blue ramp (light -> dark = scale);
random-init control dashed orange, matching the report's figure conventions.
"""
import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/home/rht/github/repos/apart_hackathons/digital_minds/quantifying_consciousness"

df_free = pd.read_parquet(f"{ROOT}/results/isi-full-1/isi.parquet")
sum_free = json.load(open(f"{ROOT}/results/isi-full-1/summary.json"))
df_cl = pd.read_parquet(f"{ROOT}/results/isi-clamped-pythia-1/isi_clamped.parquet")
sum_cl = json.load(open(f"{ROOT}/results/isi-clamped-pythia-1/summary.json"))
K_GRID = np.array(sum_cl["k_grid"], dtype=float)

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


def latency_by_k(sub):
    """Mean latency over ignited (latency >= 0) trials, by k (clamped
    parquet; the clamped summary.json carries no latency block)."""
    ign = sub[sub["latency"] >= 0]
    return np.array([
        ign.loc[ign["ik"] == ik, "latency"].mean()
        if (ign["ik"] == ik).any() else np.nan
        for ik in range(len(K_GRID))])


def draw_extent(ax, df, summary, dy):
    for hf_id, name, color, ls in MODELS:
        sub = df[df["model"] == hf_id]
        fit = summary["models"][hf_id]["E"]["fit"]
        k, m, lo, hi = prompt_ci(sub, "E")
        ax.fill_between(k, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(k, m, "o", color=color, ms=4, mew=0)
        kk = np.geomspace(k.min(), k.max(), 200)
        ax.plot(kk, logistic4(np.log(kk), fit["base"], fit["amp"],
                              fit["x0"], fit["s"]),
                ls, color=color, lw=2, label=name)
        ax.annotate(name, (k[-1], m[-1]), xytext=(6, dy[name]),
                    textcoords="offset points", color=color,
                    fontsize=10, fontweight="bold", va="center")


fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15, 4.6))
note_kw = dict(fontsize=9, color="#6b675e")

# --- (a) free-running: the clean, cascade-amplified ladder ----------------
draw_extent(ax_a, df_free, sum_free,
            dy={"70m": -6, "410m": 6, "1.4b": 0, "2.8b": 0,
                "random-init": 0})
ax_a.axvspan(1.77, 2.38, color="#8a8577", alpha=0.10, lw=0)
ax_a.annotate("shared threshold\n$k_{mid}\\approx1.9$–$2.0$", (2.05, 0.205),
              ha="center", **note_kw)
ax_a.annotate("amplitude ladder 410m$\\to$2.8b:\n0.010 $\\to$ 0.115 $\\to$ 0.269",
              xy=(0.02, 0.60), xycoords="axes fraction", va="top", **note_kw)
ax_a.set_title("(a) Free-running E(k): a clean scale ladder")
ax_a.set_ylabel("E: fraction of late & distal cells significant")
ax_a.legend(loc="upper left", frameon=False, fontsize=9)

# --- (b) KV-clamped: gate survives, amplitude ladder flattens -------------
draw_extent(ax_b, df_cl, sum_cl,
            dy={"70m": 0, "410m": 0, "1.4b": -7, "2.8b": 7,
                "random-init": 0})
ci_14 = sum_cl["models"]["EleutherAI/pythia-1.4b"]["E"]["bootstrap"]["k_mid"]
ci_28 = sum_cl["models"]["EleutherAI/pythia-2.8b"]["E"]["bootstrap"]["k_mid"]
ax_b.axvspan(min(ci_14[1], ci_28[1]), max(ci_14[2], ci_28[2]),
             color="#8a8577", alpha=0.10, lw=0)
ax_b.annotate("shared gate: 1.4b & 2.8b $k_{mid}\\approx0.78$–$0.82$,\n"
              "amp 0.68 $\\approx$ 0.73 — the ladder flattens",
              xy=(0.85, 0.87), ha="center", **note_kw)
ax_b.annotate("random-init floods:\n$k_{mid}$ = 0.10, amp $\\approx$ 1.0",
              xy=(0.02, 0.99), xycoords="axes fraction", va="top", **note_kw)
ax_b.annotate("midpoint off-grid", xy=(K_GRID[-1], 0.02),
              xytext=(-4, 0), textcoords="offset points",
              ha="right", va="center", **note_kw)
ax_b.set_ylim(-0.03, 1.12)
ax_b.set_title("(b) KV-clamped E(k): the gate survives")
ax_b.set_ylabel("E: fraction of late & distal cells significant")

# --- (c) latency inversion, cascade severed -------------------------------
for hf_id, name, color, ls in MODELS:
    ax_c.plot(K_GRID, latency_by_k(df_cl[df_cl["model"] == hf_id]),
              ls, marker="o", color=color, ms=4, mew=0, lw=2, label=name)
ax_c.annotate("sub-threshold: late,\nstochastic distal arrival",
              (0.013, 22.5), **note_kw)
ax_c.annotate("supra-threshold: distal region\nreached at $\\tau=0$ "
              "(feedforward),\ntoken-cascade route severed",
              (0.5, 6.0), **note_kw)
ax_c.set_ylim(-1.5, 26)
ax_c.set_title("(c) Latency inversion survives the clamp")
ax_c.set_ylabel("mean latency of first distal activation (tokens)")
ax_c.legend(loc="center right", frameon=False, fontsize=9,
            bbox_to_anchor=(1.0, 0.55))

for ax in (ax_a, ax_b, ax_c):
    ax.set_xscale("log")
    ax.set_xlabel("pulse magnitude k  (x median residual L2 norm)")
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "ISI dose-response across Pythia scale, free-running (isi-full-1) vs "
    "KV-clamped (isi-clamped-pythia-1): 20 prompts x 20 trials, 16 log-spaced "
    "k, T=64; bands: 95% bootstrap CI over prompts; curves in (a, b): "
    "4-parameter logistic fits in ln k",
    fontsize=11, y=1.02)
fig.tight_layout()
out = f"{ROOT}/results/figures/isi_pythia_free_vs_clamped_dose_response.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
shutil.copyfile(out, f"{ROOT}/report/figures/"
                     "isi_pythia_free_vs_clamped_dose_response.png")
print(f"saved {out}")
