#!/usr/bin/env python3
"""Soundness control: re-score every stored PCI run with the p->0 floor guard.

Background (PLAN_soundness_review item 3). Casali-normalized PCI divides by
L*T*H(p)/log2(L*T), which collapses to 0 as the response extent p -> 0, so a
matrix with a handful of suprathreshold cells scores *higher* than an awake
one instead of flooring. candle.pci now ports Casali et al.'s
"significant response required" precondition: PCI is undefined (returned as
0.0, or NaN in the strict variant) when the count of suprathreshold cells
does not significantly exceed the sham null that defined the binarization
threshold.

This script recomputes, from the saved per-trial Delta matrices, the ungated
and gated versions of every PCI variant used anywhere in the report, and
reports which (run, model/condition, prompt) cells trigger the gate.

Outputs: results/pci_floor_guard.json  (+ a hand-written .md summary)

Usage: python3 scripts/analyze_pci_floor_guard.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from candle.pci import (  # noqa: E402
    PCI_GATE_LEVEL,
    PCI_NULL_ALPHA,
    binarize,
    casali_pci,
    common_grid,
    common_grid_pci,
    min_significant_cells,
    pci_p_min,
    shuffle_pci,
)
from candle.stats import bootstrap_ci  # noqa: E402

N_SHUF = 20
COMMON_L = 6
NAN = float("nan")

RUNS = [
    ("phase1-full-3", [
        "EleutherAI_pythia-70m", "EleutherAI_pythia-410m",
        "EleutherAI_pythia-1.4b", "EleutherAI_pythia-2.8b",
        "random-init-pythia-410m",
    ]),
    ("anes-full-1", [
        "baseline", "attn_dropout_p0.1", "attn_dropout_p0.3",
        "attn_dropout_p0.5", "attn_dropout_p0.7",
        "context_amnesia_w32", "context_amnesia_w8", "context_amnesia_w2",
    ]),
]


# ------------------------------------------------------------------ worker --

_SHARED: dict = {}


def _init(deltas, theta, diverged_at):
    _SHARED["deltas"] = deltas
    _SHARED["theta"] = theta
    _SHARED["div"] = diverged_at


def _score_prompt(pi: int) -> dict:
    """Score all trials of one prompt. Returns per-trial arrays."""
    deltas = _SHARED["deltas"]
    theta = _SHARED["theta"]
    div = _SHARED["div"]
    N = deltas.shape[1]
    keys = ("p", "pci_raw", "pci_gated", "cg_p", "cg_raw", "cg_gated",
            "ss_raw", "ss_gated", "prediv_p", "prediv_raw", "prediv_gated")
    out = {k: np.full(N, NAN) for k in keys}
    for ti in range(N):
        B = binarize(deltas[pi, ti].astype(np.float32), theta)
        seed = 1000 * pi + ti  # matches scripts/analyze_phase1.py
        raw, p = casali_pci(B, p_min=0.0)
        out["p"][ti] = p
        out["pci_raw"][ti] = raw
        out["pci_gated"][ti] = casali_pci(B)[0]
        G = common_grid(B, COMMON_L)
        cg_raw, cg_p = casali_pci(G, p_min=0.0)
        out["cg_p"][ti] = cg_p
        out["cg_raw"][ti] = cg_raw
        out["cg_gated"][ti] = common_grid_pci(B, COMMON_L)[0]
        out["ss_raw"][ti] = shuffle_pci(B, n_shuffles=N_SHUF, seed=seed)["pci_ss"]
        out["ss_gated"][ti] = shuffle_pci(
            B, n_shuffles=N_SHUF, seed=seed, p_min=None)["pci_ss"]
        d_at = int(div[pi, ti])
        if d_at == -1:  # never diverged: full window is pre-divergence
            out["prediv_p"][ti] = p
            out["prediv_raw"][ti] = raw
            out["prediv_gated"][ti] = out["pci_gated"][ti]
        elif d_at >= 2:
            pre_raw, pre_p = casali_pci(B[:, :d_at], p_min=0.0)
            out["prediv_p"][ti] = pre_p
            out["prediv_raw"][ti] = pre_raw
            out["prediv_gated"][ti] = casali_pci(B[:, :d_at])[0]
    return out


# ------------------------------------------------------------------- driver --


def _sham_cell_count(z, theta) -> dict | None:
    """Empirical null distribution of the suprathreshold-cell count.

    The analytic gate models it as Binomial(n, alpha) with alpha = 0.01, the
    per-cell false-positive rate of the q=99 threshold. B's cells are
    correlated, so the real null is over-dispersed; this records by how much.
    """
    if "sham_deltas" not in z.files:
        return None
    S = (z["sham_deltas"].astype(np.float32) > theta)
    S = S.reshape(-1, theta.size).sum(axis=1)
    n = int(theta.size)
    return {
        "n_sham_trials": int(S.size),
        "mean": float(S.mean()), "sd": float(S.std()),
        "q95": float(np.quantile(S, 0.95)), "q99": float(np.quantile(S, 0.99)),
        "max": int(S.max()),
        "binomial_mean": n * PCI_NULL_ALPHA,
        "binomial_sd": float(np.sqrt(n * PCI_NULL_ALPHA * (1 - PCI_NULL_ALPHA))),
        "overdispersion": float(
            S.std() / np.sqrt(n * PCI_NULL_ALPHA * (1 - PCI_NULL_ALPHA))),
    }


def ci(per_prompt) -> list:
    m, lo, hi = bootstrap_ci(per_prompt, seed=0)
    return [m, lo, hi]


def score_file(npz_path: Path, n_proc: int) -> dict:
    z = np.load(npz_path, allow_pickle=False)
    deltas = z["deltas"]
    theta = z["theta"].astype(np.float32)
    div = z["diverged_at"]
    P, N, L, T = deltas.shape
    n = L * T
    with Pool(n_proc, initializer=_init, initargs=(deltas, theta, div)) as pool:
        per = pool.map(_score_prompt, range(P))
    stack = {k: np.stack([d[k] for d in per]) for k in per[0]}  # [P, N]

    s_crit = min_significant_cells(n)
    n_cg = COMMON_L * T
    fired = stack["p"] * n < s_crit
    fired_cg = stack["cg_p"] * n_cg < min_significant_cells(n_cg)
    pre_n = np.where(div < 0, n, L * np.maximum(div, 0))
    s_crit_pre = np.array([[min_significant_cells(int(x)) if x >= 2 else 0
                            for x in row] for row in pre_n])
    with np.errstate(invalid="ignore"):
        fired_pre = (stack["prediv_p"] * pre_n < s_crit_pre) & np.isfinite(
            stack["prediv_p"])

    def agg(key, mask=None):
        """mean over trials per prompt -> bootstrap CI over prompts."""
        v = stack[key]
        if mask is None:
            per_prompt = np.nanmean(v, axis=1)
        else:  # strict Casali reading: drop gated trials instead of flooring
            vv = np.where(mask, np.nan, v)
            with np.errstate(invalid="ignore"):
                per_prompt = np.array([
                    np.nanmean(r) if np.isfinite(r).any() else np.nan
                    for r in vv])
        return ci(per_prompt)

    return {
        "n_layers": int(L), "T": int(T), "n_cells": int(n),
        "n_prompts": int(P), "n_trials": int(N),
        "s_crit": int(s_crit), "p_min": pci_p_min(n),
        "s_crit_common_grid": int(min_significant_cells(n_cg)),
        "p_min_common_grid": pci_p_min(n_cg),
        "extent": {"mean": float(stack["p"].mean()),
                   "min": float(stack["p"].min()),
                   "min_active_cells": int(round(stack["p"].min() * n)),
                   "q05": float(np.quantile(stack["p"], 0.05))},
        "gate_fired": {
            "pci": {"n_trials": int(fired.sum()), "frac": float(fired.mean()),
                    "n_prompts_any": int((fired.any(axis=1)).sum()),
                    "n_prompts_all": int((fired.all(axis=1)).sum()),
                    "per_prompt_frac": [float(x) for x in fired.mean(axis=1)]},
            "pci_cg": {"n_trials": int(fired_cg.sum()),
                       "frac": float(fired_cg.mean()),
                       "n_prompts_any": int((fired_cg.any(axis=1)).sum()),
                       "n_prompts_all": int((fired_cg.all(axis=1)).sum()),
                       "per_prompt_frac": [float(x) for x in
                                           fired_cg.mean(axis=1)]},
            "pci_prediv": {"n_trials": int(fired_pre.sum()),
                           "frac": float(fired_pre.mean()),
                           "n_scored": int(np.isfinite(
                               stack["prediv_p"]).sum())},
        },
        "pci": {"ungated": agg("pci_raw"), "gated_zero": agg("pci_gated"),
                "gated_nan": agg("pci_raw", mask=fired)},
        "pci_cg": {"ungated": agg("cg_raw"), "gated_zero": agg("cg_gated"),
                   "gated_nan": agg("cg_raw", mask=fired_cg)},
        "pci_ss": {"ungated": agg("ss_raw"), "gated_zero": agg("ss_gated"),
                   "gated_nan": agg("ss_raw", mask=fired)},
        "pci_prediv": {"ungated": agg("prediv_raw"),
                       "gated_zero": agg("prediv_gated"),
                       "gated_nan": agg("prediv_raw", mask=fired_pre)},
        # calibration check: is Binomial(n, alpha) the right null for the
        # *count* of suprathreshold cells? (only phase-1 npz stores the sham)
        "sham_cell_count": _sham_cell_count(z, theta),
        "max_ungated_pci_of_gated_trials": (
            float(np.nanmax(stack["pci_raw"][fired])) if fired.any() else None),
        "mean_ungated_pci_of_gated_trials": (
            float(np.nanmean(stack["pci_raw"][fired])) if fired.any() else None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--out", default="results/pci_floor_guard.json")
    args = ap.parse_args()

    out = {
        "_meta": {
            "what": "PCI floor guard (Casali significant-response gate) "
                    "re-scored from stored per-trial Delta matrices",
            "gate": "PCI undefined when #suprathreshold cells < s_crit, "
                    "s_crit = min s with P(Binom(n, alpha) >= s) < level",
            "alpha": PCI_NULL_ALPHA,
            "alpha_note": "per-cell false-positive rate of the q=99 sham-null "
                          "binarization threshold",
            "level": PCI_GATE_LEVEL,
            "undefined_default": 0.0,
            "variants": {
                "ungated": "pre-guard behaviour (p_min=0)",
                "gated_zero": "guard on, gated trials scored 0.0 (shipped "
                              "default)",
                "gated_nan": "strict Casali reading, gated trials dropped "
                             "from the trial mean",
            },
            "aggregation": "mean over trials per prompt, 95% bootstrap CI "
                           "over prompts (candle.stats.bootstrap_ci, seed 0)",
            "n_shuffles": N_SHUF, "common_grid_layers": COMMON_L,
        },
        "runs": {},
    }
    for run, labels in RUNS:
        run_dir = REPO / "results" / run
        if not run_dir.is_dir():
            print(f"skip {run} (not downloaded)")
            continue
        out["runs"][run] = {}
        for label in labels:
            npz = run_dir / f"matrices_{label}.npz"
            if not npz.is_file():
                print(f"skip {run}/{label} (missing)")
                continue
            print(f"scoring {run}/{label} ...", flush=True)
            r = score_file(npz, args.procs)
            out["runs"][run][label] = r
            g = r["gate_fired"]["pci"]
            print(f"  n={r['n_cells']} s_crit={r['s_crit']} "
                  f"p_min={r['p_min']:.4f} | gate fired on "
                  f"{g['n_trials']}/{r['n_prompts'] * r['n_trials']} trials "
                  f"({100 * g['frac']:.1f}%), {g['n_prompts_any']} prompts "
                  f"affected | PCI {r['pci']['ungated'][0]:.3f} -> "
                  f"{r['pci']['gated_zero'][0]:.3f} (zero) / "
                  f"{r['pci']['gated_nan'][0]:.3f} (nan) | PCI_ss "
                  f"{r['pci_ss']['ungated'][0]:.3f} -> "
                  f"{r['pci_ss']['gated_zero'][0]:.3f}", flush=True)

    dest = REPO / args.out
    dest.write_text(json.dumps(out, indent=2))
    print(f"\n-> {dest}")


if __name__ == "__main__":
    main()
