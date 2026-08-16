"""P5 extension: base vs instruct ignition (Qwen3.5-9B pair).

Loads results/isi-qwen35-1/isi.parquet, refits dose-response curves locally
with candle.isi, bootstraps per-model CIs and *paired* (same prompt
resample for both models) CIs for the instruct-minus-base differences in
ISI, ln k_mid, and amp, then writes:

  results/isi_qwen35_analysis.md
  results/figures/isi_qwen35_unclamped_dose_response.png

Architecture caveat carried into the writeup: Qwen3.5-9B is a hybrid
stack — 24/32 decoder layers are gated-DeltaNet linear attention, only
every 4th layer (3, 7, ..., 31) is full softmax attention, and the pulse
layer (13 = round(0.4*32)) is a *linear-attention* layer. The recurrent
linear-attention state is an extra intra-layer carrier that pure-attention
models (Qwen2.5) lack, so broadcast dynamics are comparable only at the
level of the measured E(k) curves, not mechanism-for-mechanism.

Run (numpy/scipy/pandas only, no torch):
  uv run --with numpy --with scipy --with pandas --with pyarrow \
    --with matplotlib python scripts/analyze_isi_qwen35.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from candle.isi import bootstrap_isi, isi_from_curve, logistic4  # noqa: E402

RUN = os.path.join(ROOT, "results", "isi-qwen35-1")
BASE = "Qwen/Qwen3.5-9B-Base"
INSTR = "Qwen/Qwen3.5-9B"
COLORS = {BASE: "#2a78d6", INSTR: "#eb6834"}  # validated categorical slots 1-2
N_BOOT = 500


def per_prompt_curves(g: pd.DataFrame, n_k: int, col: str) -> np.ndarray:
    return (
        g.pivot_table(index="prompt_id", columns="ik", values=col, aggfunc="mean")
        .reindex(columns=range(n_k))
        .to_numpy()
    )


def paired_boot(ca, cb, k_grid, n_boot=N_BOOT, seed=0):
    """CI for instruct(b) - base(a) differences, prompts resampled jointly."""
    rng = np.random.default_rng(seed)
    n = ca.shape[0]
    diffs = {"isi": [], "ln_k_mid": [], "amp": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        fa = isi_from_curve(k_grid, ca[idx].mean(axis=0))
        fb = isi_from_curve(k_grid, cb[idx].mean(axis=0))
        if not (np.isfinite(fa.get("isi", np.nan)) and np.isfinite(fb.get("isi", np.nan))):
            continue
        diffs["isi"].append(fb["isi"] - fa["isi"])
        diffs["ln_k_mid"].append(np.log(fb["k_mid"]) - np.log(fa["k_mid"]))
        diffs["amp"].append(fb["amp"] - fa["amp"])
    out = {}
    for key, v in diffs.items():
        v = np.asarray(v)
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


def main():
    df = pd.read_parquet(os.path.join(RUN, "isi.parquet"))
    k_grid = np.sort(np.asarray(df["k"].unique(), dtype=np.float64))
    n_k = len(k_grid)
    print(f"{len(df)} rows, {n_k} k points, models: {sorted(df.model.unique())}")

    res = {}
    curves = {}
    for model in (BASE, INSTR):
        g = df[df["model"] == model]
        assert isinstance(g, pd.DataFrame) and len(g), f"no rows for {model}"
        res[model] = {}
        curves[model] = {}
        for col in ("E", "E_beh"):
            cur = per_prompt_curves(g, n_k, col)
            fit = isi_from_curve(k_grid, np.nanmean(cur, axis=0))
            boot = bootstrap_isi(cur, k_grid, n_boot=N_BOOT, seed=0)
            res[model][col] = {"fit": fit, "boot": boot}
            curves[model][col] = cur

    paired = {
        col: paired_boot(curves[BASE][col], curves[INSTR][col], k_grid)
        for col in ("E", "E_beh")
    }

    # ------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
    labels = {BASE: "Qwen3.5-9B-Base", INSTR: "Qwen3.5-9B (instruct, chat-templated)"}
    kk = np.geomspace(k_grid[0], k_grid[-1], 300)
    for ax, col, title in zip(
        axes,
        ("E", "E_beh"),
        ("Mechanistic broadcast E(k)\n(late & distal region)",
         "Behavioral broadcast E_beh(k)\n(1 - token agreement)"),
    ):
        for model in (BASE, INSTR):
            c = COLORS[model]
            cur = curves[model][col]
            m = np.nanmean(cur, axis=0)
            sem = np.nanstd(cur, axis=0) / np.sqrt(np.isfinite(cur).all(1).sum())
            f = res[model][col]["fit"]
            ax.errorbar(k_grid, m, yerr=sem, fmt="o", ms=5, color=c,
                        mfc=c, mec="white", mew=1.0, lw=0, elinewidth=1.2,
                        capsize=2, label=labels[model], zorder=3)
            if np.isfinite(f.get("isi", np.nan)):
                ax.plot(kk, logistic4(np.log(kk), f["base"], f["amp"],
                                      f["x0"], f["s"]),
                        color=c, lw=2, zorder=2)
                ax.axvline(f["k_mid"], color=c, lw=1, ls=":", alpha=0.6,
                           zorder=1)
        ax.set_xscale("log")
        ax.set_xlabel("pulse magnitude k (x median residual norm)")
        ax.set_ylabel(col)
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", color="#e8e8e4", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("P5 extension: ignition dose-response, base vs instruct "
                 "(Qwen3.5-9B pair, hybrid DeltaNet/attention stack). "
                 "Dotted lines: fitted ignition threshold k_mid.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figpath = os.path.join(ROOT, "results", "figures",
                           "isi_qwen35_unclamped_dose_response.png")
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    fig.savefig(figpath, facecolor="white")
    print("wrote", figpath)

    # ------------------------------------------------------------- report
    meta = df.iloc[0]
    lines = []
    lines.append("# P5 extension: base vs instruct ignition — Qwen3.5-9B pair\n")
    lines.append(
        f"Run `isi-qwen35-1`: {df['prompt_id'].nunique()} prompts x {n_k} k "
        f"in [{k_grid[0]:.3g}, {k_grid[-1]:.3g}] x "
        f"{df['trial'].nunique()} trials, T={int(meta['T'])}, bf16, l40sx1, "
        f"cov-matched directions, pulse layer {int(meta['pulse_layer'])}/"
        f"{int(meta['n_layers'])} (0.4 depth), distal region "
        f"l>={int(meta['distal_layer_min'])}, tau>{int(meta['tau_min'])}. "
        "Instruct prompts wrapped with `tokenizer.apply_chat_template` "
        "(user turn + generation prompt); pulse site = last templated "
        "prompt token. Base uses raw prompts. Null threshold per model "
        f"from its own k={k_grid[0]:.3g} sham rows (99th pct).\n")
    lines.append(
        "**Architecture caveat:** Qwen3.5-9B is a hybrid stack — 24/32 "
        "decoder layers are gated-DeltaNet *linear attention*; only every "
        "4th layer (3, 7, ..., 31) is full softmax attention. The pulse "
        f"layer ({int(meta['pulse_layer'])}) is a linear-attention layer. "
        "The DeltaNet recurrent state is an extra carrier of the "
        "perturbation that pure-attention models (Qwen2.5-7B) lack, so "
        "E(k) curves are comparable as input-output dose-response "
        "measurements, not mechanism-for-mechanism.\n")
    for col, name in (("E", "Mechanistic E(k)"), ("E_beh", "Behavioral E_beh(k)")):
        lines.append(f"## {name}\n")
        lines.append("| model | ISI (Hill) | k_mid | amp | delta_AIC |")
        lines.append("|---|---|---|---|---|")
        for model in (BASE, INSTR):
            b = res[model][col]["boot"]
            f = res[model][col]["fit"]
            lines.append(
                f"| {model.split('/')[-1]} | {fmt_ci(b['isi'])} | "
                f"{fmt_ci(b['k_mid'])} | {f['amp']:.3g} | "
                f"{fmt_ci(b['delta_aic'])} |")
        p = paired[col]
        ratio = np.exp([p["ln_k_mid"]["mean"], p["ln_k_mid"]["lo"],
                        p["ln_k_mid"]["hi"]])
        lines.append("")
        lines.append(
            f"Paired bootstrap (instruct - base, {p['isi']['n_ok']}/{N_BOOT} "
            "resamples): "
            f"dISI = {p['isi']['mean']:.3g} "
            f"[{p['isi']['lo']:.3g}, {p['isi']['hi']:.3g}]; "
            f"k_mid ratio = {ratio[0]:.3g} [{ratio[1]:.3g}, {ratio[2]:.3g}]; "
            f"damp = {p['amp']['mean']:.3g} "
            f"[{p['amp']['lo']:.3g}, {p['amp']['hi']:.3g}].\n")
    lines.append("## Verdict\n")
    lines.append("(filled in by analysis)\n")
    outpath = os.path.join(ROOT, "results", "isi_qwen35_analysis.md")
    with open(outpath, "w") as f:
        f.write("\n".join(lines))
    print("wrote", outpath)

    with open(os.path.join(RUN, "local_fits.json"), "w") as f:
        json.dump({"res": res, "paired": paired}, f, indent=2, default=str)
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
