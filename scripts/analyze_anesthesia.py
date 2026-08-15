"""Phase-4 anesthesia analysis: dose-response figure + verdict numbers.

Reads a downloaded run directory (results/<run-name>/ with pci.parquet,
isi.parquet, tih.parquet, summary.json from jobs/run_anesthesia.py) and

  * prints per-condition-dose numbers (PCI_ss, extent, ISI, delta_aic,
    TIH50 clamped/unclamped, lam) with bootstrap CIs,
  * writes results/figures/anesthesia_dose_response.png -- one panel per
    index, x = dose level, both conditions overlaid, shared baseline.

Everything comes from summary.json (the job's prompt-bootstrap CIs);
parquet files are used only for sanity counts.

Usage:  python3 scripts/analyze_anesthesia.py --run results/anes-full-1
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# reference palette (dataviz skill): light mode, committed single look
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE_AXIS = "#c3c2b7"
SERIES = {"attn_dropout": "#2a78d6", "context_amnesia": "#eb6834"}
BASE_MARK = "#52514e"

COND_NAME = {"attn_dropout": "attn dropout",
             "context_amnesia": "context amnesia"}


def load(run_dir):
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    return summary


def dose_series(summary, condition):
    """Ordered [(dose_label, entry), ...] for one condition, baseline first
    (shared dose level 0)."""
    conds = summary["conditions"]
    out = []
    base = conds.get("baseline:baseline")
    if base:
        out.append(("baseline", base))
    rest = [(key, e) for key, e in conds.items()
            if e["condition"] == condition]

    def order(item):
        e = item[1]
        # attn: ascending p; amnesia: descending window = ascending dose
        return e["dose"] if condition == "attn_dropout" else -e["dose"]

    out.extend((e["dose_label"], e) for _, e in sorted(rest, key=order))
    return out


def get_metric(entry, path):
    """path e.g. ('pci','pci_ss') -> [mean, lo, hi] or None."""
    cur = entry
    for key in path:
        if cur is None or key not in cur:
            return None
        cur = cur[key]
    return cur


METRICS = [
    ("PCI_ss (shuffle-normalized complexity)", ("pci", "pci_ss"), "pci_ss"),
    ("Response extent mean(B)", ("pci", "mean_B"), "mean_B"),
    ("ISI (Hill coefficient of E(k))",
     ("isi", "E", "bootstrap", "isi"), "isi"),
    ("TIH50, clamped (tokens)",
     ("tih", "clamped", "tih50"), "tih50_clamped"),
]


def collect(summary):
    """{condition: {metric_key: (x, mean, lo, hi, labels)}}"""
    data = {}
    for cond in ("attn_dropout", "context_amnesia"):
        series = dose_series(summary, cond)
        per_metric = {}
        for _, path, mkey in METRICS:
            xs, ms, los, his, labels = [], [], [], [], []
            for i, (label, entry) in enumerate(series):
                v = get_metric(entry, path)
                if v is None:
                    continue
                xs.append(i)
                ms.append(v[0])
                los.append(v[1])
                his.append(v[2])
                labels.append(label)
            per_metric[mkey] = (np.array(xs), np.array(ms, dtype=float),
                                np.array(los, dtype=float),
                                np.array(his, dtype=float), labels)
        data[cond] = per_metric
    return data


def print_table(summary):
    print(f"run: {summary['run_name']}  model: {summary['model']}")
    print("gates:")
    for k, v in summary.get("gates", {}).items():
        print(f"  {k}: {v}")
    hdr = (f"{'condition':<28}{'PCI_ss':<24}{'mean_B':<24}"
           f"{'ISI':<22}{'dAIC':<8}{'TIH50 clamp':<22}{'TIH50 unclamp':<22}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for key in sorted(summary["conditions"], key=str):
        e = summary["conditions"][key]

        def fmt(path, nd=3):
            v = get_metric(e, path)
            if v is None:
                return "-"
            f = [("nan" if not np.isfinite(x) else f"{x:.{nd}f}") for x in v]
            return f"{f[0]} [{f[1]},{f[2]}]"

        daic = get_metric(e, ("isi", "E", "fit", "delta_aic"))
        daic_s = "-" if daic is None or not np.isfinite(daic) else f"{daic:.1f}"
        print(f"{key:<28}"
              f"{fmt(('pci', 'pci_ss')):<24}"
              f"{fmt(('pci', 'mean_B'), 4):<24}"
              f"{fmt(('isi', 'E', 'bootstrap', 'isi'), 2):<22}"
              f"{daic_s:<8}"
              f"{fmt(('tih', 'clamped', 'tih50'), 2):<22}"
              f"{fmt(('tih', 'unclamped', 'tih50'), 2):<22}")


def make_figure(summary, out_path):
    data = collect(summary)
    # tick labels: dose level with both conditions' dose at that level
    attn_series = dose_series(summary, "attn_dropout")
    amn_series = dose_series(summary, "context_amnesia")
    n_levels = max(len(attn_series), len(amn_series))
    tick_labels = []
    for i in range(n_levels):
        if i == 0:
            tick_labels.append("baseline")
            continue
        parts = []
        if i < len(attn_series):
            parts.append(attn_series[i][0])
        if i < len(amn_series):
            parts.append(amn_series[i][0])
        tick_labels.append("\n".join(parts))

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    for (title, _path, mkey), ax in zip(METRICS, axes.ravel()):
        ax.set_facecolor(SURFACE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(BASELINE_AXIS)
            ax.spines[spine].set_linewidth(0.8)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=7.5, length=0)

        for cond in ("attn_dropout", "context_amnesia"):
            xs, ms, los, his, _ = data[cond][mkey]
            if xs.size == 0:
                continue
            color = SERIES[cond]
            yerr = np.stack([np.clip(ms - los, 0, None),
                             np.clip(his - ms, 0, None)])
            ok = np.isfinite(ms)
            ax.errorbar(
                xs[ok], ms[ok], yerr=yerr[:, ok], color=color,
                linewidth=2.0, marker="o", markersize=5.5,
                markerfacecolor=color, markeredgecolor=SURFACE,
                markeredgewidth=1.2, capsize=2.5, elinewidth=1.1,
                label=COND_NAME[cond], zorder=3)
            # shared baseline point re-marked neutrally
            if ok.size and xs[0] == 0 and np.isfinite(ms[0]):
                ax.plot([0], [ms[0]], marker="o", markersize=5.5,
                        markerfacecolor=BASE_MARK,
                        markeredgecolor=SURFACE, markeredgewidth=1.2,
                        zorder=4)
        if mkey == "pci_ss":
            ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.text(0.99, 1.0, "iid noise = 1.0", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7, color=MUTED)
        if mkey == "isi":
            # upper CI bounds are censored at the fit bound (s >= 1e-3
            # -> ISI <= 1000); log scale keeps the points readable
            ax.set_yscale("log")
            ax.text(0.02, 0.02, "log scale; CI upper bounds censored at\n"
                    "the fit bound ISI = 1000", transform=ax.transAxes,
                    fontsize=6.5, color=MUTED, va="bottom")
        if mkey == "tih50_clamped":
            # mechanistic reference: the attention window itself
            xs_a, _, _, _, labels_a = data["context_amnesia"][mkey]
            for x, lab in zip(xs_a, labels_a):
                if lab.startswith("w="):
                    w = float(lab[2:])
                    ax.plot([x], [w], marker="D", markersize=6,
                            markerfacecolor="none",
                            markeredgecolor=MUTED, markeredgewidth=1.2,
                            linestyle="none", zorder=2)
            ax.text(0.02, 0.96, "$\\diamond$ = attention window w",
                    transform=ax.transAxes, fontsize=7, color=MUTED,
                    va="top")
        ax.set_title(title, fontsize=9.5, color=INK, pad=8, loc="left")
        ax.set_xticks(range(n_levels))
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("anesthesia dose", fontsize=8, color=INK2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False,
               fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(
        f"Anesthesia dose-response -- {summary['model']} "
        f"(run {summary['run_name']})",
        fontsize=11, color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    print(f"\nfigure -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run-name> dir")
    ap.add_argument("--out-fig",
                    default="results/figures/anesthesia_dose_response.png")
    args = ap.parse_args()
    summary = load(args.run)
    print_table(summary)
    make_figure(summary, args.out_fig)


if __name__ == "__main__":
    main()
