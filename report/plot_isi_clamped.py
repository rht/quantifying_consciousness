"""KV-clamped ISI dose-response figure for the CANDLE report (Pythia scale).

Clamped analogue of plot_isi.py (which renders the unclamped isi-full-1 run).
Under the clamp protocol the pulse enters the KV cache but every generation
step teacher-forces the clean token stream, so the autoregressive token
cascade is severed and the only carrier of the perturbation is internal
state.

Panels: (a) internal broadcast extent E(k) with 4-param logistic fits,
(b) virtual behavioral broadcast E_vbeh(k) -- would-be argmax flips under
identical clean context, (c) ignition latency vs k (recomputed from the
parquet: the clamped summary.json carries no latency block).
Trained Pythia on a sequential blue ramp (light -> dark = scale);
random-init control dashed orange, matching plot_isi.py conventions.
"""
import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/home/rht/github/repos/apart_hackathons/digital_minds/quantifying_consciousness"
RUN = "isi-clamped-pythia-1"
df = pd.read_parquet(f"{ROOT}/results/{RUN}/isi_clamped.parquet")
summary = json.load(open(f"{ROOT}/results/{RUN}/summary.json"))
K_GRID = np.array(summary["k_grid"], dtype=float)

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
    """Mean latency over ignited (latency >= 0) trials, and frac ignited.

    Mirrors run_isi.py's summarize (the clamped job does not emit a
    latency block, but the per-row latency column is present).
    """
    ign = sub[sub["latency"] >= 0]
    mean_by_k = np.array([
        ign.loc[ign["ik"] == ik, "latency"].mean()
        if (ign["ik"] == ik).any() else np.nan
        for ik in range(len(K_GRID))])
    frac = np.array([
        float((sub.loc[sub["ik"] == ik, "latency"] >= 0).mean())
        for ik in range(len(K_GRID))])
    return mean_by_k, frac


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
ax_e, ax_b, ax_l = axes
ax_f = ax_l.twinx()  # fraction-ignited companion for panel (c)
ax_f.grid(False)

label_kw = dict(fontsize=10, fontweight="bold", va="center")
# stagger endpoint labels so near-equal endpoints don't collide
dy_a = {"70m": 0, "410m": 0, "1.4b": -7, "2.8b": 7, "random-init": 0}
dy_b = {"70m": 7, "410m": -7, "1.4b": -7, "2.8b": 7, "random-init": 0}

for hf_id, name, color, ls in MODELS:
    sub = df[df["model"] == hf_id]
    fit_e = summary["models"][hf_id]["E"]["fit"]

    # (a) internal broadcast extent
    k, m, lo, hi = prompt_ci(sub, "E")
    ax_e.fill_between(k, lo, hi, color=color, alpha=0.15, lw=0)
    ax_e.plot(k, m, "o", color=color, ms=4, mew=0)
    kk = np.geomspace(k.min(), k.max(), 200)
    ax_e.plot(kk, logistic4(np.log(kk), fit_e["base"], fit_e["amp"],
                            fit_e["x0"], fit_e["s"]),
              ls, color=color, lw=2, label=name)
    ax_e.annotate(name, (k[-1], m[-1]), xytext=(6, dy_a[name]),
                  textcoords="offset points", color=color, **label_kw)

    # (b) virtual behavioral broadcast (cascade route severed)
    k, m, lo, hi = prompt_ci(sub, "E_vbeh")
    ax_b.fill_between(k, lo, hi, color=color, alpha=0.15, lw=0)
    ax_b.plot(k, m, ls, marker="o", color=color, ms=4, mew=0, lw=2)
    ax_b.annotate(name, (k[-1], m[-1]), xytext=(6, dy_b[name]),
                  textcoords="offset points", color=color, **label_kw)

    # (c) ignition latency (mean over ignited trials, by k) + frac ignited
    mean_lat, frac_ign = latency_by_k(sub)
    ax_l.plot(K_GRID, mean_lat, ls, marker="o", color=color, ms=4, mew=0,
              lw=2, label=name)
    ax_f.plot(K_GRID, frac_ign, ":", color=color, lw=1.2, alpha=0.55)

for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("pulse magnitude k  (x median residual L2 norm)")
    ax.spines[["top", "right"]].set_visible(False)
ax_f.set_xscale("log")
ax_f.spines[["top", "left"]].set_visible(False)

# --- threshold band derived from the CLAMPED fits themselves --------------
# Only pythia-1.4b and -2.8b share a tight k_mid under clamping; 410m's
# logistic midpoint runs off the k-grid (see report). Band = union of the
# two bootstrap 95% CIs for k_mid.
band_models = ["EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b"]
ci = [summary["models"][m]["E"]["bootstrap"]["k_mid"] for m in band_models]
band_lo = min(c[1] for c in ci)
band_hi = max(c[2] for c in ci)
mids = [summary["models"][m]["E"]["fit"]["k_mid"] for m in band_models]
ax_e.axvspan(band_lo, band_hi, color="#8a8577", alpha=0.10, lw=0)
f70 = summary["models"]["EleutherAI/pythia-70m"]["E"]["fit"]
ax_e.annotate(f"band: 1.4b & 2.8b, $k_{{mid}}\\approx{mids[0]:.2f}$–"
              f"${mids[1]:.2f}$\n70m $k_{{mid}}$={f70['k_mid']:.2f} "
              f"(amp {f70['amp']:.2f}); 410m off-grid",
              xy=(0.995, 0.99), xycoords="axes fraction", fontsize=9,
              color="#6b675e", ha="right", va="top")

ax_e.set_ylim(-0.03, 1.30)
ax_e.set_title("(a) Internal broadcast extent E(k), KV-clamped")
ax_e.set_ylabel("E: fraction of late & distal cells significant")
ax_e.legend(loc="upper left", frameon=False, fontsize=9,
            bbox_to_anchor=(0.0, 0.86))

vb_max = max(df.groupby(["model", "k"])["E_vbeh"].mean().max(), 0.05)
ax_b.set_ylim(0.0, vb_max * 1.35)
ax_b.set_title("(b) Virtual behavioral broadcast $E_{vbeh}$(k)")
ax_b.set_ylabel("$E_{vbeh}$: fraction of steps whose own argmax\n"
                "differs from clean (identical context)")
vb_amps = [summary["models"][m]["E_vbeh"]["fit"]["amp"] for m, *_ in MODELS]
vb_floor = [summary["models"][m]["E_vbeh"]["curve_mean"][0] for m, *_ in MODELS]
ax_b.annotate("cascade route severed: fitted amplitudes are only "
              f"{min(vb_amps):.02f}–{max(vb_amps):.2f}\n"
              f"and sit on a nonzero sham floor ({min(vb_floor):.2f}–"
              f"{max(vb_floor):.2f} at the lowest k).\n"
              f"Note the y-scale: this panel tops out at {vb_max * 1.35:.2f}, "
              "not 1.0.",
              xy=(0.03, 0.975), xycoords="axes fraction", va="top",
              fontsize=9, color="#6b675e")

ax_l.set_ylim(-1.5, 30)
ax_l.set_title("(c) Distal-arrival latency still collapses under clamp")
ax_l.set_ylabel("mean latency of first distal activation (tokens)")
ax_f.set_ylim(0.0, 1.05)
ax_f.set_ylabel("fraction of trials ignited (dotted)", color="#777",
                fontsize=10)
ax_f.tick_params(axis="y", colors="#777")
ax_l.legend(loc="center right", frameon=False, fontsize=9,
            bbox_to_anchor=(1.0, 0.36))
ax_l.annotate("collapse to $\\tau=0$ happens well\n"
              "below the $E$ midpoint: first distal\n"
              "arrival is cheap, region-wide\n"
              "broadcast is not",
              xy=(0.99, 0.88), xycoords="axes fraction", va="top", ha="right",
              fontsize=9, color="#6b675e")

fig.suptitle(
    "KV-clamped ISI dose-response across Pythia scale - isi-clamped-pythia-1: "
    "20 prompts x 20 trials, 16 log-spaced k, T=64, teacher-forced clean "
    "context (token-cascade route severed); bands: 95% bootstrap CI over "
    "prompts; curves in (a): 4-parameter logistic fits in ln k",
    fontsize=11, y=1.02)
fig.tight_layout()
out = f"{ROOT}/results/figures/isi_pythia_clamped_dose_response.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
shutil.copyfile(out, f"{ROOT}/report/figures/"
                     "isi_pythia_clamped_dose_response.png")
print(f"saved {out}")
