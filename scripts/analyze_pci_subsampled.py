#!/usr/bin/env python3
"""Fixed-matrix-size control for the P1 PCI-vs-scale claim.

Soundness-review item #5. The binary response matrix B is L x T with
L = n_layers, which ranges from 6 (pythia-70m) to 32 (pythia-2.8b).
Normalized Lempel-Ziv has a strong size-dependent finite-sample bias, so any
cross-model PCI comparison partly measures "the matrix got bigger" rather
than "the response got more complex". This script removes that degree of
freedom by scoring *every* model on identical matrix shapes:

  B_g = B[rows at n_g evenly spaced fractional depths]   ->  [n_g, T]

for several grid sizes n_g <= min_model_L (= 6), and recomputing PCI per
trial with unchanged normalization. Grid sensitivity (n_g in {3, 4, 5, 6})
tests that the conclusion is not an artifact of one particular grid.

Three scores per (trial, grid):

  pci_casali   Casali normalization c*log2(n) / (n*H(p)), guarded (see below)
  pci_ss       shuffle-surrogate normalization c(B) / mean c(perm(B)) --
               cancels *both* the size bias and the p (extent) dependence,
               so it is the cleanest fixed-size comparison
  pci_iid      expected Casali PCI of an iid matrix with the same (n, k):
               the pure finite-size/sparsity bias floor for that cell

H(p) -> 0 guard: with n_g*T as small as 192 cells and a median of only
3-12 active cells, H(p) is tiny and c*log2(n)/(n*H(p)) explodes. Trials with
fewer than MIN_ACTIVE active (or inactive) cells are flagged and excluded
from the guarded aggregate (the unguarded aggregate is also reported so the
effect of the guard is visible). candle/pci.py is NOT modified here.

CPU-bound (LZ76 over ~2000 trials x 4 grids x 41 sequences); parallelized
with multiprocessing over (model, prompt) tasks.

Outputs
  results/pci_subsampled.json
  results/pci_subsampled.md

Usage: python3 scripts/analyze_pci_subsampled.py [--run results/phase1-full-3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from candle.lz76 import lz76_complexity  # noqa: E402
from candle.pci import binarize, casali_scan, common_grid  # noqa: E402
from candle.stats import bootstrap_ci  # noqa: E402

# (npz label, pretty name, params, is_control)
MODELS = [
    ("EleutherAI/pythia-70m", "pythia-70m", 70_426_624, False),
    ("EleutherAI/pythia-410m", "pythia-410m", 405_334_016, False),
    ("EleutherAI/pythia-1.4b", "pythia-1.4b", 1_414_647_808, False),
    ("EleutherAI/pythia-2.8b", "pythia-2.8b", 2_775_208_960, False),
    ("random-init-pythia-410m", "random-init-410m", 405_334_016, True),
]

GRIDS = [3, 4, 5, 6]      # n_g <= min L over models (pythia-70m has 6)
MIN_ACTIVE = 4            # H(p)->0 guard: need >=4 active and >=4 inactive
N_SHUF = 20               # surrogates for pci_ss
N_IID = 20                # draws for the iid bias floor
N_WORKERS = min(12, os.cpu_count() or 1)


# --------------------------------------------------------------- scoring ----

def _casali(B: np.ndarray) -> tuple[float, float, int]:
    """Unguarded Casali PCI (candle convention: 0.0 when p in {0,1})."""
    n = B.size
    k = int(B.sum())
    p = k / n
    if k == 0 or k == n or n < 2:
        return 0.0, p, k
    h = -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)
    c = lz76_complexity(casali_scan(B))
    return float(c * np.log2(n) / (n * h)), p, k


def _score_matrix(B: np.ndarray, seed: int) -> dict:
    """All three normalizations for one binary matrix."""
    pci, p, k = _casali(B)
    n = B.size
    flagged = (k < MIN_ACTIVE) or (n - k < MIN_ACTIVE)
    rng = np.random.default_rng(seed)

    if k == 0 or k == n:
        return dict(pci=pci, pci_guarded=np.nan, pci_ss=0.0, pci_iid=np.nan,
                    p=p, k=k, flagged=True)

    c_obs = lz76_complexity(casali_scan(B))
    flat = B.ravel()
    c_shuf = np.empty(N_SHUF)
    for i in range(N_SHUF):
        c_shuf[i] = lz76_complexity(
            casali_scan(rng.permutation(flat).reshape(B.shape)))
    pci_ss = float(c_obs / c_shuf.mean()) if c_shuf.mean() > 0 else 0.0

    # iid bias floor: same n, same k, cells placed at random == the shuffle
    # surrogate, so reuse it -- Casali-normalized this time.
    h = -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)
    pci_iid = float(c_shuf.mean() * np.log2(n) / (n * h))

    return dict(pci=pci, pci_guarded=(np.nan if flagged else pci),
                pci_ss=pci_ss, pci_iid=pci_iid, p=p, k=k, flagged=flagged)


def _prompt_task(args):
    """One (model, prompt): score every trial on every grid + native L."""
    label, pi, B_stack = args           # B_stack: [n_trials, L, T] uint8
    N, L, T = B_stack.shape
    grids = [g for g in GRIDS if g <= L] + [L]
    out = {}
    for g in grids:
        rows = {k: np.empty(N) for k in
                ("pci", "pci_guarded", "pci_ss", "pci_iid", "p", "k",
                 "flagged")}
        for ti in range(N):
            Bg = common_grid(B_stack[ti], g) if g != L else B_stack[ti]
            s = _score_matrix(np.ascontiguousarray(Bg), seed=1000 * pi + ti)
            for k in rows:
                rows[k][ti] = float(s[k])
        out[g] = rows
    return label, pi, out


# ------------------------------------------------------------ aggregation ----

def aggregate(per_trial, seed=0):
    """per_trial: [P, N] -> per-prompt means (nan-safe) + bootstrap CI."""
    with np.errstate(invalid="ignore"):
        per_prompt = np.array([
            np.nan if np.all(~np.isfinite(row)) else np.nanmean(row[np.isfinite(row)])
            for row in per_trial])
    mean, lo, hi = bootstrap_ci(per_prompt, seed=seed)
    return dict(mean=mean, lo=lo, hi=hi,
                per_prompt=[None if not np.isfinite(v) else float(v)
                            for v in per_prompt])


def paired_bootstrap_trend(per_prompt_by_model, n_boot=10_000, seed=0):
    """Paired-over-prompts bootstrap of the scale trend across trained models.

    per_prompt_by_model : list of [P] arrays, ordered small -> large model.
    Returns Spearman rho of the 4 model means (point + CI + P(rho>0)),
    P(strictly increasing), and the largest-minus-smallest contrast.
    """
    M = np.vstack(per_prompt_by_model)          # [n_models, P]
    ok = np.all(np.isfinite(M), axis=0)
    M = M[:, ok]
    P = M.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, P, size=(n_boot, P))
    boot = M[:, idx].mean(axis=2)               # [n_models, n_boot]

    def spearman(col):
        r = np.argsort(np.argsort(col)).astype(float)
        x = np.arange(len(col), dtype=float)
        r = r - r.mean(); x = x - x.mean()
        d = np.sqrt((r * r).sum() * (x * x).sum())
        return float((r * x).sum() / d) if d > 0 else 0.0

    rhos = np.array([spearman(boot[:, b]) for b in range(n_boot)])
    obs_rho = spearman(M.mean(axis=1))
    inc = np.all(np.diff(boot, axis=0) > 0, axis=0)
    dec = np.all(np.diff(boot, axis=0) < 0, axis=0)
    contrast = boot[-1] - boot[0]
    return dict(
        rho=obs_rho,
        rho_lo=float(np.percentile(rhos, 2.5)),
        rho_hi=float(np.percentile(rhos, 97.5)),
        p_rho_positive=float((rhos > 0).mean()),
        p_strictly_increasing=float(inc.mean()),
        p_strictly_decreasing=float(dec.mean()),
        contrast_largest_minus_smallest=float(contrast.mean()),
        contrast_lo=float(np.percentile(contrast, 2.5)),
        contrast_hi=float(np.percentile(contrast, 97.5)),
        p_contrast_positive=float((contrast > 0).mean()),
        n_prompts=int(P),
    )


def paired_diff(a, b, n_boot=10_000, seed=0):
    """Bootstrap of mean(a) - mean(b), resampling prompts jointly."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return dict(diff=float(a.mean() - b.mean()),
                lo=float(np.percentile(d, 2.5)),
                hi=float(np.percentile(d, 97.5)),
                p_positive=float((d > 0).mean()))


# ------------------------------------------------------ finite-size demo ----

def _bias_task(args):
    L, T, p, seed = args
    rng = np.random.default_rng(seed)
    n = L * T
    k = max(1, int(round(p * n)))
    vals = []
    for _ in range(N_IID):
        B = np.zeros(n, dtype=np.uint8)
        B[rng.choice(n, k, replace=False)] = 1
        vals.append(_casali(B.reshape(L, T))[0])
    return (L, p), (float(np.mean(vals)), float(np.std(vals)))


def finite_size_bias_curve(pool):
    """E[Casali PCI] for iid matrices of matched extent, vs L.

    Quantifies the confound directly: how much does raw PCI move when only
    the matrix size changes and the content stays pure noise?
    """
    Ls = [3, 4, 5, 6, 12, 24, 32]
    ps = [0.01, 0.03, 0.05, 0.10]
    tasks = [(L, 64, p, 7000 + 13 * i + j)
             for i, L in enumerate(Ls) for j, p in enumerate(ps)]
    res = dict(pool.map(_bias_task, tasks))
    return {f"p={p}": {str(L): res[(L, p)][0] for L in Ls} for p in ps}


# -------------------------------------------------------------------- main --

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/phase1-full-3")
    ap.add_argument("--out-json", default="results/pci_subsampled.json")
    ap.add_argument("--out-md", default="results/pci_subsampled.md")
    args = ap.parse_args()
    run_dir = REPO / args.run if not Path(args.run).is_absolute() else Path(args.run)

    t0 = time.time()

    # ---- load + binarize (cheap, single process) ----
    tasks, meta = [], {}
    for label, name, params, ctl in MODELS:
        z = np.load(run_dir / f"matrices_{label.replace('/', '_')}.npz",
                    allow_pickle=False)
        deltas = z["deltas"].astype(np.float32)      # [P, N, L, T]
        theta = z["theta"].astype(np.float32)
        P, N, L, T = deltas.shape
        meta[label] = dict(name=name, params=params, control=ctl,
                           n_layers=int(L), T=int(T), n_prompts=int(P),
                           n_trials=int(N),
                           pulse_layer=int(z["pulse_layer"]),
                           grid_rows={})
        for g in GRIDS:
            if g <= L:
                meta[label]["grid_rows"][str(g)] = \
                    np.round(np.linspace(0, L - 1, g)).astype(int).tolist()
        for pi in range(P):
            B_stack = np.stack([binarize(deltas[pi, ti], theta)
                                for ti in range(N)])
            tasks.append((label, pi, B_stack))
        del deltas

    print(f"{len(tasks)} (model, prompt) tasks on {N_WORKERS} workers ...",
          flush=True)

    store = {lab: {} for lab, *_ in MODELS}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for label, pi, out in pool.map(_prompt_task, tasks, chunksize=1):
            for g, rows in out.items():
                store[label].setdefault(g, {})[pi] = rows
        print(f"  scored in {time.time() - t0:.0f}s; finite-size bias curve ...",
              flush=True)
        bias_curve = finite_size_bias_curve(pool)

    # ---- aggregate ----
    METRICS = ("pci", "pci_guarded", "pci_ss", "pci_iid", "p", "k", "flagged")
    results = {}
    for label, *_ in MODELS:
        L = meta[label]["n_layers"]
        results[label] = {}
        for g in sorted(store[label]):
            P = meta[label]["n_prompts"]
            agg = {}
            for m in METRICS:
                mat = np.vstack([store[label][g][pi][m] for pi in range(P)])
                agg[m] = aggregate(mat)
            # a model whose native L equals a requested grid is its own
            # common grid: record it under both keys so no column is blank.
            results[label]["full" if g == L else str(g)] = agg
            if g == L and g in GRIDS:
                results[label][str(g)] = agg

    # ---- trend tests on the fixed grids ----
    trained = [lab for lab, _, _, ctl in MODELS if not ctl]
    control = next(lab for lab, _, _, ctl in MODELS if ctl)
    trend = {}
    for gkey in [str(g) for g in GRIDS] + ["full"]:
        trend[gkey] = {}
        for metric in ("pci", "pci_guarded", "pci_ss"):
            try:
                pp = [np.array([np.nan if v is None else v
                                for v in results[lab][gkey][metric]["per_prompt"]],
                               dtype=float) for lab in trained]
            except KeyError:
                continue
            entry = paired_bootstrap_trend(pp)
            entry["contrast_2.8b_vs_70m"] = entry.pop(
                "contrast_largest_minus_smallest")
            # trained-410m vs random-init-410m (identical architecture and L)
            try:
                a = np.array([np.nan if v is None else v for v in
                              results["EleutherAI/pythia-410m"][gkey][metric]["per_prompt"]],
                             dtype=float)
                b = np.array([np.nan if v is None else v for v in
                              results[control][gkey][metric]["per_prompt"]],
                             dtype=float)
                entry["trained410m_minus_randominit"] = paired_diff(a, b)
            except KeyError:
                pass
            trend[gkey][metric] = entry

    payload = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S"),
        run=str(run_dir.relative_to(REPO)),
        config=dict(grids=GRIDS, min_active_guard=MIN_ACTIVE,
                    n_shuffles=N_SHUF, n_iid=N_IID, n_workers=N_WORKERS),
        models=meta,
        results=results,
        trend=trend,
        finite_size_bias_curve_iid=bias_curve,
        wall_s=time.time() - t0,
    )
    out_json = REPO / args.out_json
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"json -> {out_json}  ({time.time() - t0:.0f}s)")

    write_markdown(payload, REPO / args.out_md)


# ------------------------------------------------------------- markdown -----

def _fmt(a):
    if a is None or not np.isfinite(a["mean"]):
        return "n/a"
    return f"{a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]"


def write_markdown(pay, path: Path):
    R, meta = pay["results"], pay["models"]
    order = [lab for lab, *_ in MODELS]
    L = []
    A = L.append
    A("# PCI fixed-matrix-size control (soundness item #5)\n")
    A(f"Run `{pay['run']}`, regenerated {pay['generated']} by "
      "`scripts/analyze_pci_subsampled.py` "
      f"({pay['wall_s']:.0f}s, {pay['config']['n_workers']} processes).\n")
    A("**Question.** P1 predicts PCI rises with model scale. But B is "
      "`L x T` with `L = n_layers` (6 for pythia-70m, 24 for 410m/1.4b, 32 "
      "for 2.8b), and normalized Lempel-Ziv carries a large size-dependent "
      "finite-sample bias, so the raw cross-model comparison confounds "
      "\"more complex response\" with \"bigger matrix\". **Control.** Score "
      "every model on identical matrix shapes by subsampling the layer axis "
      "to a fixed number of rows at matched fractional depths "
      "(`candle.pci.common_grid`, endpoints included), for grids "
      f"{pay['config']['grids']} (the ceiling is 6 = pythia-70m's layer "
      "count). Everything else -- per-cell sham threshold, binarization, "
      "normalization, prompt-level bootstrap -- is unchanged.\n")

    A("## How big is the size bias? (iid matrices, content held constant)\n")
    A("Expected Casali PCI of a *pure-noise* matrix with the given extent, "
      "as only `L` changes (T = 64, mean of 20 draws):\n")
    Ls = sorted({int(k) for v in pay["finite_size_bias_curve_iid"].values()
                 for k in v}, key=int)
    A("| extent p | " + " | ".join(f"L={l}" for l in Ls) + " |")
    A("|---|" + "---|" * len(Ls))
    for pk, v in pay["finite_size_bias_curve_iid"].items():
        A(f"| {pk} | " + " | ".join(f"{v[str(l)]:.3f}" for l in Ls) + " |")
    A("\nThe bias is not a nuisance term, it is the dominant term: at "
      "p = 0.03 an iid matrix scores ~"
      f"{pay['finite_size_bias_curve_iid']['p=0.03'][str(Ls[0])]:.2f} at "
      f"L = {Ls[0]} and ~"
      f"{pay['finite_size_bias_curve_iid']['p=0.03'][str(Ls[-1])]:.2f} at "
      f"L = {Ls[-1]} with *identical* statistical content. Any raw-PCI "
      "ordering across models of different depth is therefore uninterpretable "
      "before this control.\n")

    A("## Original (native L) vs fixed-grid PCI\n")
    A("Mean [95% bootstrap CI over 20 prompts]; per trial first, "
      "trials averaged within prompt.\n")
    for metric, title, note in [
        ("pci", "Casali PCI (unguarded, as originally reported)",
         "`pci` at grid `full` reproduces the published raw numbers."),
        ("pci_guarded", "Casali PCI, H(p)->0 guard applied",
         f"trials with <{pay['config']['min_active_guard']} active (or "
         "inactive) cells dropped -- see flag rates below."),
        ("pci_ss", "Shuffle-surrogate PCI on the same fixed grid",
         "cancels both matrix size and extent; 1.0 = indistinguishable from "
         "noise."),
    ]:
        A(f"\n### {title}\n\n{note}\n")
        grids = [str(g) for g in pay["config"]["grids"]] + ["full"]
        A("| model | L | " + " | ".join(
            ("native L" if g == "full" else f"grid {g}") for g in grids) + " |")
        A("|---|---|" + "---|" * len(grids))
        for lab in order:
            row = [meta[lab]["name"], str(meta[lab]["n_layers"])]
            for g in grids:
                row.append(_fmt(R[lab].get(g, {}).get(metric)))
            A("| " + " | ".join(row) + " |")

    A("\n### Guard flag rate and extent per grid\n")
    A("Fraction of trials failing the H(p) guard (too few active/inactive "
      "cells), and mean active-cell count k:\n")
    grids = [str(g) for g in pay["config"]["grids"]] + ["full"]
    A("| model | " + " | ".join(
        ("native L" if g == "full" else f"grid {g}") for g in grids) + " |")
    A("|---|" + "---|" * len(grids))
    for lab in order:
        cells = []
        for g in grids:
            e = R[lab].get(g)
            if e is None:
                cells.append("n/a")
            else:
                cells.append(f"{e['flagged']['mean']*100:.0f}% (k={e['k']['mean']:.1f})")
        A(f"| {meta[lab]['name']} | " + " | ".join(cells) + " |")

    A("\n## Does the scale trend survive at fixed matrix size?\n")
    A("Paired bootstrap over the 20 shared prompts across the four trained "
      "models (70m -> 410m -> 1.4b -> 2.8b): Spearman rho of the four model "
      "means, probability the ladder is strictly monotone, and the "
      "2.8b - 70m contrast. Also the trained-410m minus random-init-410m "
      "contrast (identical architecture, identical L -- no size confound "
      "even before subsampling).\n")
    for metric in ("pci", "pci_guarded", "pci_ss"):
        A(f"\n**{metric}**\n")
        A("| grid | rho (mean ranks) | P(rho>0) | P(strictly increasing) | "
          "P(strictly decreasing) | 2.8b - 70m | trained410m - random-init |")
        A("|---|---|---|---|---|---|---|")
        for g in grids:
            t = pay["trend"].get(g, {}).get(metric)
            if t is None:
                continue
            c = t["contrast_2.8b_vs_70m"]
            cl, ch = t["contrast_lo"], t["contrast_hi"]
            d = t.get("trained410m_minus_randominit")
            ds = ("n/a" if d is None else
                  f"{d['diff']:+.3f} [{d['lo']:.3f}, {d['hi']:.3f}], "
                  f"P>0={d['p_positive']:.3f}")
            A(f"| {'native L' if g == 'full' else g} | {t['rho']:+.2f} "
              f"[{t['rho_lo']:+.2f}, {t['rho_hi']:+.2f}] | "
              f"{t['p_rho_positive']:.3f} | {t['p_strictly_increasing']:.3f} | "
              f"{t['p_strictly_decreasing']:.3f} | "
              f"{c:+.3f} [{cl:.3f}, {ch:.3f}] | {ds} |")

    A("\n### Per-model noise floor `pci_iid`\n")
    A("Casali PCI of the matched iid surrogate (same n, same active-cell "
      "count) for each model/grid -- i.e. the score that cell would get with "
      "zero real structure. Note the identity `pci / pci_iid == pci_ss`, so "
      "`pci_ss` *is* the floor-corrected Casali PCI.\n")
    A("| model | " + " | ".join(
        ("native L" if g == "full" else f"grid {g}") for g in grids) + " |")
    A("|---|" + "---|" * len(grids))
    for lab in order:
        A(f"| {meta[lab]['name']} | " + " | ".join(
            ("n/a" if g not in R[lab] else f"{R[lab][g]['pci_iid']['mean']:.3f}")
            for g in grids) + " |")

    # ---- verdict, computed from the payload ----
    g0 = str(max(pay["config"]["grids"]))       # primary (largest) common grid
    def gv(lab, metric, g):
        return R[lab][g][metric]["mean"]
    t_full = pay["trend"]["full"]
    t_g0 = pay["trend"][g0]
    A("\n## Verdict\n")
    A(f"**The P1 scaling claim does not survive the fixed-size control, and "
      f"neither does the published reversal of it.**\n")
    A(f"1. *At native L the ladder is monotone decreasing* — raw PCI "
      f"{gv('EleutherAI/pythia-70m','pci','full'):.3f} -> "
      f"{gv('EleutherAI/pythia-410m','pci','full'):.3f} -> "
      f"{gv('EleutherAI/pythia-1.4b','pci','full'):.3f} -> "
      f"{gv('EleutherAI/pythia-2.8b','pci','full'):.3f}, "
      f"rho = {t_full['pci']['rho']:+.2f}, "
      f"P(strictly decreasing) = {t_full['pci']['p_strictly_decreasing']:.3f}. "
      f"But the matched iid floor moves almost as far over the same range "
      f"({R['EleutherAI/pythia-70m']['full']['pci_iid']['mean']:.2f} at L=6 vs "
      f"{R['EleutherAI/pythia-2.8b']['full']['pci_iid']['mean']:.2f} at L=32), "
      "so most of that slope is estimator bias, not response content.\n")
    A(f"2. *On the common {g0}-layer grid the sign flips* — raw PCI "
      f"{gv('EleutherAI/pythia-70m','pci',g0):.3f} -> "
      f"{gv('EleutherAI/pythia-410m','pci',g0):.3f} -> "
      f"{gv('EleutherAI/pythia-1.4b','pci',g0):.3f} -> "
      f"{gv('EleutherAI/pythia-2.8b','pci',g0):.3f} "
      f"(rho = {t_g0['pci']['rho']:+.2f}, 2.8b - 70m = "
      f"{t_g0['pci']['contrast_2.8b_vs_70m']:+.3f} "
      f"[{t_g0['pci']['contrast_lo']:.3f}, {t_g0['pci']['contrast_hi']:.3f}]). "
      "The trained models above 70m are, however, *flat within CI* — the only "
      "reliable step is 70m -> everything-else. So at matched matrix size "
      "there is a 'has the model learned anything at all' step, not a "
      "monotone scaling curve.\n")
    A(f"3. *The floor-corrected score reverses too* — `pci_ss` at native L "
      f"falls with scale ({gv('EleutherAI/pythia-70m','pci_ss','full'):.3f} -> "
      f"{gv('EleutherAI/pythia-2.8b','pci_ss','full'):.3f}, rho = "
      f"{t_full['pci_ss']['rho']:+.2f}) but on the {g0}-layer grid it *rises* "
      f"({gv('EleutherAI/pythia-70m','pci_ss',g0):.3f} -> "
      f"{gv('EleutherAI/pythia-410m','pci_ss',g0):.3f} -> "
      f"{gv('EleutherAI/pythia-1.4b','pci_ss',g0):.3f} -> "
      f"{gv('EleutherAI/pythia-2.8b','pci_ss',g0):.3f}, rho = "
      f"{t_g0['pci_ss']['rho']:+.2f}). Mechanistically this is informative "
      "rather than contradictory: the structure that drives deep models far "
      "below 1.0 at native L is **contiguous-layer redundancy** — adjacent "
      "layers repeating the same significance pattern — and subsampling to "
      "matched *relative* depths deletes it. A 32-layer model simply has more "
      "adjacent layers available to be redundant across, which is a size "
      "effect on the content as well as on the estimator. Once distant depths "
      "are compared like-for-like, the deep models' responses are close to "
      f"noise-like ({gv('EleutherAI/pythia-2.8b','pci_ss',g0):.2f} vs 1.0) "
      "while 70m's is the most compressible. Neither reading of P1 in "
      "`results/phase1_analysis.md` (the 'stereotyped-wave' reading or the "
      "'distance-from-noise rises' reading) is robust to this control; both "
      "are statements about how many layers the model has.\n")
    A("4. *The one comparison that is clean at every grid is training* — "
      "trained-410m vs random-init-410m share architecture, depth and matrix "
      "shape, so no size confound exists in either direction. Casali PCI: "
      f"{gv('EleutherAI/pythia-410m','pci',g0):.3f} vs "
      f"{gv('random-init-pythia-410m','pci',g0):.3f} on the {g0}-grid "
      f"(diff {t_g0['pci']['trained410m_minus_randominit']['diff']:+.3f} "
      f"[{t_g0['pci']['trained410m_minus_randominit']['lo']:.3f}, "
      f"{t_g0['pci']['trained410m_minus_randominit']['hi']:.3f}], P>0 = "
      f"{t_g0['pci']['trained410m_minus_randominit']['p_positive']:.3f}), "
      "versus a near-null "
      f"{t_full['pci']['trained410m_minus_randominit']['diff']:+.3f} "
      f"[{t_full['pci']['trained410m_minus_randominit']['lo']:.3f}, "
      f"{t_full['pci']['trained410m_minus_randominit']['hi']:.3f}] at native "
      "L. Subsampling *strengthens* the training signal, because it isolates "
      "differentiation between distant depths — which training builds — from "
      "adjacent-layer smoothness, which random propagation also has. In the "
      "subsampled ranking random-init-410m places "
      + ", ".join(
          "{}/{} at grid {}".format(
              1 + sorted((gv(l, "pci", str(g)) for l in order),
                         reverse=True).index(gv("random-init-pythia-410m",
                                                "pci", str(g))),
              len(order), g)
          for g in pay["config"]["grids"])
      + " (1 = highest of the five); it is last or second-last everywhere, "
      "trading places only with pythia-70m, which is itself near its own "
      "detection floor.\n")
    A("5. *Grid sensitivity* — the conclusion above is read off grid "
      f"{g0} (the largest common grid). Grids 3-5 agree that the native-L "
      "decreasing trend is not real, but disagree among themselves on the "
      "residual sign for raw PCI (rho = "
      + ", ".join(f"{pay['trend'][str(g)]['pci']['rho']:+.2f} at grid {g}"
                  for g in pay["config"]["grids"] if str(g) in pay["trend"])
      + "). That instability is expected and is itself a caveat: at 3-5 rows "
      "the matrices hold a median of only ~5-15 active cells and "
      f"{max(R[l][str(min(pay['config']['grids']))]['flagged']['mean'] for l in order)*100:.0f}% "
      "of trials fail the H(p) guard, so those cells are not measuring much. "
      "The floor-corrected `pci_ss` is stable in sign across all four grids "
      "(rho >= 0 everywhere), which is why the reversal in (3) is stated with "
      "more confidence than any particular ordering.\n")
    A("**Bottom line for the report:** cross-model PCI comparisons in this "
      "setup should be presented as *not size-controllable in a fully "
      "satisfying way* — the fixed-grid control removes the estimator bias "
      "but cannot remove the fact that deeper models have more layers over "
      "which to be redundant. The within-architecture contrasts (trained vs "
      "random-init at matched L; the anesthesia ladder within one model) are "
      "the sound comparisons; the scaling ladder should be reported with "
      "both the native-L and fixed-grid numbers side by side and no "
      "directional claim.\n")

    A("\n## Layer rows used per grid\n")
    A("| model | " + " | ".join(f"grid {g}" for g in pay["config"]["grids"]) + " |")
    A("|---|" + "---|" * len(pay["config"]["grids"]))
    for lab in order:
        gr = meta[lab]["grid_rows"]
        A(f"| {meta[lab]['name']} (L={meta[lab]['n_layers']}) | " + " | ".join(
            str(gr.get(str(g), "n/a")) for g in pay["config"]["grids"]) + " |")

    path.write_text("\n".join(L) + "\n")
    print(f"markdown -> {path}")


if __name__ == "__main__":
    main()
