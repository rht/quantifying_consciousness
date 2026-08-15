# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=4.44,<5",
#   "accelerate",
#   "numpy",
#   "scipy",
#   "pandas",
#   "pyarrow",
#   "huggingface_hub",
# ]
# ///
"""CANDLE Phase 4: anesthesia validation ladder (PLAN section 7).

ONE model (default pythia-410m), the double-dissociation condition pair:

  attn_dropout(p)    p in {0.1, 0.3, 0.5, 0.7}  -- zero a fixed random
                     subset of round(p*H) heads per layer (nested across
                     doses, one seed for the whole run)
  context_amnesia(w) w in {32, 8, 2}            -- sliding-window causal
                     attention (each query sees the last w positions)

plus an in-job unmodified baseline, so all comparisons share one
environment. Per condition x dose, three indices on the wrapped model:

  PCI  : k=1.0 pulse, sham-null threshold, per-trial Casali PCI + the
         size-robust shuffle-surrogate PCI_ss (trained models sit BELOW
         1.0 = structured; anesthesia prediction is movement TOWARD noise,
         PCI_ss -> 1.0, and/or extent changes -- both are recorded)
  ISI  : reduced k-grid (8 log-spaced in [0.01, 8.0], lowest k doubles as
         the sham null), late-distal broadcast extent E(k) + behavioral
         E_beh(k), logistic-vs-linear fits
  TIH  : KV-clamp protocol, unclamped + clamped D(tau)/KL(tau) decay fits
         (context_amnesia is predicted to selectively kill TIH)

In-job gates (hard asserts unless noted):
  * wrapper gates on the loaded model, once:
      - context_amnesia(w=1e9) forward == unwrapped forward BITWISE
      - context_amnesia(w=2) differs; attn_dropout(p=0) identical;
        attn_dropout(p=0.3) differs
      - channel-zeroing hook == zeroing the same out-proj weight columns
        BITWISE (single head, multi-head, all-heads cases)
      - head-major layout probe via HF head_mask (soft: skipped if the
        installed transformers version ignores head_mask)
      - explicit-4D-mask cross-check of the sliding window on the prompt
        forward (soft: skipped if 4-D masks are rejected), plus a
        cached-vs-uncached windowed generation consistency check
  * per condition x dose: bitwise determinism gate + zero-pulse gate
  * per prompt in the TIH block: zero-pulse clamped row == free-run clean
    trace BITWISE

Outputs to su3su2u1/candle-results/<run-name>/: pci.parquet, isi.parquet,
tih.parquet (rows tagged condition/dose), per-condition matrices_*.npz and
curves_*.npz, summary.json with prompt-bootstrap CIs.

Example (smoke):
  hf jobs uv run --flavor l4x1 --secrets HF_TOKEN jobs/run_anesthesia.py \
    --model EleutherAI/pythia-410m --n-prompts 3 --n-trials 3 --T 32 \
    --attn-doses 0.3 --amnesia-windows 8 --isi-n-k 4 --run-name anes-smoke-1
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, snapshot_download

CODE_REPO = "su3su2u1/candle-code"
RESULTS_REPO = "su3su2u1/candle-results"
OUTDIR = "/tmp/candle_out"


def fetch_code():
    path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    sys.path.insert(0, path)
    return path


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="EleutherAI/pythia-410m")
    p.add_argument("--attn-doses", default="0.1,0.3,0.5,0.7")
    p.add_argument("--amnesia-windows", default="32,8,2")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--head-seed", type=int, default=0)
    p.add_argument("--n-prompts", type=int, default=20)
    p.add_argument("--n-trials", type=int, default=10)
    p.add_argument("--n-sham", type=int, default=10)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--sham-k", type=float, default=0.05)
    p.add_argument("--isi-k-min", type=float, default=0.01)
    p.add_argument("--isi-k-max", type=float, default=8.0)
    p.add_argument("--isi-n-k", type=int, default=8)
    p.add_argument("--tau-min", type=int, default=8)
    p.add_argument("--max-batch", type=int, default=40)
    p.add_argument("--direction-mode", default="cov", choices=["cov", "iso"])
    p.add_argument("--pulse-layer-frac", type=float, default=0.4)
    p.add_argument("--indices", default="pci,isi,tih")
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--run-name", required=True)
    p.add_argument("--results-repo", default=RESULTS_REPO)
    p.add_argument("--no-upload", action="store_true")
    return p.parse_args(argv)


def build_conditions(args):
    conds = []
    if not args.no_baseline:
        conds.append(("baseline", 0.0, "baseline", 0))
    for i, tok in enumerate(v for v in args.attn_doses.split(",") if v.strip()):
        p = float(tok)
        conds.append(("attn_dropout", p, f"p={p:g}", i + 1))
    for i, tok in enumerate(v for v in args.amnesia_windows.split(",") if v.strip()):
        w = int(tok)
        conds.append(("context_amnesia", float(w), f"w={w}", i + 1))
    return conds


# ------------------------------------------------------------------ #
# Wrapper correctness gates (run once, on the real model)
# ------------------------------------------------------------------ #


@torch.no_grad()
def wrapper_gates(eng, prompt_text):
    from candle.anesthesia import (
        AttnDropout, ContextAmnesia, get_attn_modules, get_out_proj,
        head_channel_indices, window_banned,
    )

    model = eng.model
    ids = eng._encode(prompt_text)
    ref = model(ids).logits.clone()

    class _Status(dict):
        def __setitem__(self, key, val):
            super().__setitem__(key, val)
            print(f"  gate {key}: {val}", flush=True)

    status = _Status()

    # --- amnesia identity: huge window == unwrapped, bitwise ---
    with ContextAmnesia(model, window=10**9):
        out = model(ids).logits
    assert torch.equal(out, ref), "amnesia(w=1e9) != baseline bitwise"
    status["amnesia_identity_bitwise"] = "pass"

    # --- amnesia engages ---
    with ContextAmnesia(model, window=2):
        out_w2 = model(ids).logits.clone()
    assert not torch.equal(out_w2, ref), "amnesia(w=2) did not change output"
    status["amnesia_engages"] = "pass"

    # --- dropout identity / engages ---
    with AttnDropout(model, p=0.0):
        out = model(ids).logits
    assert torch.equal(out, ref), "attn_dropout(p=0) != baseline bitwise"
    with AttnDropout(model, p=0.3, seed=0):
        out = model(ids).logits
    assert not torch.equal(out, ref), "attn_dropout(p=0.3) did not change output"
    status["dropout_identity_and_engages"] = "pass"

    # --- channel-zeroing == weight-column-zeroing, bitwise ---
    n_layers = len(get_attn_modules(model))
    n_heads = model.config.num_attention_heads
    head_size = model.config.hidden_size // n_heads
    cases = [(n_layers // 2, [0]), (n_layers // 3, [1, n_heads - 1]),
             (0, list(range(n_heads)))]
    for layer, heads in cases:
        hm = np.zeros((n_layers, n_heads), dtype=bool)
        hm[layer, heads] = True
        with AttnDropout(model, head_mask=hm):
            a = model(ids).logits.clone()
        proj = get_out_proj(get_attn_modules(model)[layer])
        idx = torch.as_tensor(
            head_channel_indices(np.array(heads), head_size),
            device=proj.weight.device)
        saved = proj.weight[:, idx].clone()
        proj.weight[:, idx] = 0
        try:
            b = model(ids).logits.clone()
        finally:
            proj.weight[:, idx] = saved
        assert torch.equal(a, b), (
            f"channel-zeroing != weight-column zeroing (layer {layer}, "
            f"heads {heads})")
    status["dropout_channel_vs_weight_bitwise"] = "pass"

    # --- head-major layout probe via HF head_mask (soft) ---
    # Precheck: an all-ones head_mask must reproduce the baseline; if not,
    # this transformers version's head_mask path is broken (e.g. 4.57.x
    # GPTNeoX builds an additive min-mask but multiplies it in) and the
    # probe premise is invalid. Layout is then vouched for by source
    # inspection: attn_output.transpose(1, 2).reshape(b, s, H*hd) is
    # head-major in every HF eager implementation.
    layer, head = n_layers // 2, n_heads // 2
    hm_hf = torch.ones(n_layers, n_heads, device=ids.device)
    hm_hf[layer, head] = 0.0
    try:
        sane = torch.equal(
            model(ids, head_mask=torch.ones_like(hm_hf)).logits, ref)
        via_hf = model(ids, head_mask=hm_hf).logits.clone() if sane else None
    except (TypeError, ValueError):
        sane, via_hf = False, None
    if not sane:
        status["dropout_head_layout_probe"] = (
            "skipped (head_mask path unsupported or broken in this "
            "transformers version; layout asserted from source)")
    elif torch.equal(via_hf, ref):
        status["dropout_head_layout_probe"] = "skipped (head_mask inert)"
    else:
        hm = np.zeros((n_layers, n_heads), dtype=bool)
        hm[layer, head] = True
        with AttnDropout(model, head_mask=hm):
            via_hook = model(ids).logits
        assert torch.equal(via_hook, via_hf), (
            "head-channel hook != head_mask: head-major layout assumption "
            "violated")
        status["dropout_head_layout_probe"] = "pass"

    # --- amnesia cross-check vs explicit 4-D input mask (soft) ---
    w = 4
    seq = ids.shape[1]
    dtype = next(model.parameters()).dtype
    allowed = np.tril(np.ones((seq, seq), dtype=bool)) & ~window_banned(seq, seq, w)
    mask4 = torch.full((1, 1, seq, seq), torch.finfo(dtype).min,
                       dtype=dtype, device=ids.device)
    mask4[0, 0][torch.from_numpy(allowed).to(ids.device)] = 0.0
    try:
        via_mask = model(ids, attention_mask=mask4).logits.clone()
    except Exception as e:  # 4-D masks not accepted by this version
        via_mask = None
        status["amnesia_4dmask_crosscheck"] = f"skipped ({type(e).__name__})"
    if via_mask is not None:
        with ContextAmnesia(model, window=w):
            via_hook = model(ids).logits
        if torch.equal(via_hook, via_mask):
            status["amnesia_4dmask_crosscheck"] = "pass (bitwise)"
        else:
            diff = (via_hook.float() - via_mask.float()).abs().max().item()
            assert diff < 1e-2, (
                f"windowed hook vs explicit 4-D mask differ (max {diff})")
            status["amnesia_4dmask_crosscheck"] = f"pass (max diff {diff:.2e})"

    # --- amnesia cached-vs-uncached generation consistency ---
    # validates q_len=1 position alignment during cached generation:
    # misaligned windows would change the attended set and blow this up.
    def gen_two_ways(wrapped_ctx, steps=8):
        with wrapped_ctx:
            cur = ids.clone()
            out = model(cur, use_cache=True)
            past, toks, logits_c = out.past_key_values, [], []
            nxt = out.logits[:, -1:, :].argmax(-1)
            for _ in range(steps):
                toks.append(int(nxt[0, 0])); logits_c.append(out.logits[:, -1, :].clone())
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(-1)
            # uncached replay of the same token stream
            full = torch.cat(
                [ids, torch.tensor([toks], device=ids.device)], dim=1)
            logits_u = model(full, use_cache=False).logits
            return toks, torch.stack(logits_c, 1)[0], logits_u[0, seq - 1: seq - 1 + steps]

    from candle.anesthesia import NullWrapper
    _, lc0, lu0 = gen_two_ways(NullWrapper())
    base_gap = (lc0.float() - lu0.float()).abs().max().item()
    toks_c, lc, lu = gen_two_ways(ContextAmnesia(model, window=4))
    gap = (lc.float() - lu.float()).abs().max().item()
    tol = max(10.0 * base_gap, 0.5)
    assert gap <= tol, (
        f"windowed cached-vs-uncached logit gap {gap:.3f} > tol {tol:.3f} "
        f"(baseline gap {base_gap:.3f}): generation-step window misaligned")
    status["amnesia_cached_alignment"] = (
        f"pass (gap {gap:.3e}, baseline {base_gap:.3e})")

    return dict(status)


# ------------------------------------------------------------------ #
# Per-condition measurement blocks
# ------------------------------------------------------------------ #


def pci_block(eng, prompts, args, cond_name, dose, dose_label, tag):
    from candle.engine import Pulse
    from candle.pci import (binarize, casali_pci, delta_matrix,
                            null_threshold, shuffle_pci)

    all_sham, per_prompt = [], []
    for p in prompts:
        pid = p["id"]
        dirs_sham = eng.sample_directions(
            args.n_sham, seed=10_000 + pid, mode=args.direction_mode)
        dirs_pert = eng.sample_directions(
            args.n_trials, seed=20_000 + pid, mode=args.direction_mode)
        scale = np.concatenate([
            np.full(args.n_sham, args.sham_k / args.k, dtype=np.float32),
            np.ones(args.n_trials, dtype=np.float32),
        ])[:, None]
        dirs = np.concatenate([dirs_sham, dirs_pert], axis=0) * scale
        pulse = Pulse(layer=eng.pulse_layer, directions=dirs,
                      magnitude=args.k * eng.median_norm)
        tr = eng.capture_batch(p["text"], pulse, gen_tokens=args.T, seed=0)
        clean = tr.resid[0]
        sham_deltas = np.stack([
            delta_matrix(clean, tr.resid[1 + i]) for i in range(args.n_sham)])
        pert = tr.resid[1 + args.n_sham:]
        pert_deltas = np.stack([delta_matrix(clean, x) for x in pert])
        div = [tr.diverged_at(1 + args.n_sham + i) for i in range(args.n_trials)]
        all_sham.append(sham_deltas)
        per_prompt.append((p, pert_deltas, div))

    theta = null_threshold(np.concatenate(all_sham, axis=0), q=99.0)

    os.makedirs(OUTDIR, exist_ok=True)
    np.savez_compressed(
        os.path.join(OUTDIR, f"matrices_{tag}.npz"),
        deltas=np.stack([d for _, d, _ in per_prompt]).astype(np.float16),
        theta=theta.astype(np.float32),
        prompt_ids=np.array([p["id"] for p, _, _ in per_prompt]),
        diverged_at=np.array(
            [[-1 if d is None else d for d in div] for _, _, div in per_prompt],
            dtype=np.int32),
        condition=cond_name, dose=dose,
        n_layers=eng.n_layers, pulse_layer=eng.pulse_layer,
        median_norm=eng.median_norm,
    )

    rows = []
    for p, pert_deltas, div in per_prompt:
        for i in range(args.n_trials):
            B = binarize(pert_deltas[i], theta)
            pci, extent = casali_pci(B)
            ss = shuffle_pci(B, n_shuffles=20, seed=0, mode="full")
            d_at = div[i]
            if d_at is not None and d_at >= 2:
                pci_pre, _ = casali_pci(B[:, :d_at])
            elif d_at is None:
                pci_pre = pci
            else:
                pci_pre = float("nan")
            rows.append(dict(
                condition=cond_name, dose=dose, dose_label=dose_label,
                prompt_id=p["id"], register=p["register"], trial=i,
                k=args.k, pci=pci, pci_ss=ss["pci_ss"], pci_prediv=pci_pre,
                mean_B=extent, delta_mean=float(pert_deltas[i].mean()),
                diverged_at=-1 if d_at is None else d_at,
                median_norm=eng.median_norm,
            ))
    return rows


def isi_block(eng, prompts, k_grid, args, cond_name, dose, dose_label):
    from candle.engine import Pulse
    from candle.isi import (behavioral_extent, broadcast_extent,
                            ignition_latency, late_distal_mask)
    from candle.pci import binarize, delta_matrix, null_threshold

    mask, layer_min, fallback = late_distal_mask(
        eng.n_layers, args.T, eng.pulse_layer, tau_min=args.tau_min)
    n_k, n_trials = len(k_grid), args.n_trials
    k_ref = float(k_grid[-1])

    records = {}
    for p in prompts:
        pid = p["id"]
        dirs = eng.sample_directions(
            n_trials, seed=40_000 + pid, mode=args.direction_mode)
        pairs = [(ik, it) for ik in range(n_k) for it in range(n_trials)]
        for c0 in range(0, len(pairs), args.max_batch - 1):
            chunk = pairs[c0:c0 + args.max_batch - 1]
            rows_d = np.stack([
                dirs[it] * np.float32(k_grid[ik] / k_ref) for ik, it in chunk])
            pulse = Pulse(layer=eng.pulse_layer, directions=rows_d,
                          magnitude=k_ref * eng.median_norm)
            tr = eng.capture_batch(p["text"], pulse, gen_tokens=args.T, seed=0)
            clean = tr.resid[0]
            for j, (ik, it) in enumerate(chunk):
                records[(pid, ik, it)] = (
                    delta_matrix(clean, tr.resid[1 + j]),
                    behavioral_extent(tr.tokens[0], tr.tokens[1 + j]),
                    tr.diverged_at(1 + j))

    null_deltas = np.stack([
        records[(p["id"], 0, it)][0]
        for p in prompts for it in range(n_trials)])
    theta = null_threshold(null_deltas, q=99.0)

    rows = []
    for p in prompts:
        pid = p["id"]
        for ik, k in enumerate(k_grid):
            for it in range(n_trials):
                delta, e_beh, div = records[(pid, ik, it)]
                B = binarize(delta, theta)
                rows.append(dict(
                    condition=cond_name, dose=dose, dose_label=dose_label,
                    prompt_id=pid, register=p["register"], trial=it,
                    ik=ik, k=float(k),
                    E=broadcast_extent(B, mask), E_beh=e_beh,
                    E_all=float(B.mean()),
                    latency=ignition_latency(B, layer_min),
                    diverged_at=-1 if div is None else div,
                    distal_layer_min=layer_min,
                    distal_fallback=bool(fallback),
                    median_norm=eng.median_norm,
                ))
    return rows


def tih_block(eng, prompts, args, cond_name, dose, dose_label, tag):
    from candle.engine import Pulse
    from candle.tih import fit_decay, normalized_distance, tih50

    T, n_t, n_p = args.T, args.n_trials, len(prompts)
    final_l = eng.n_layers - 1
    tau = np.arange(T, dtype=np.float64)
    protos = ["unclamped", "clamped"]
    D = {pr: np.full((n_p, n_t, T), np.nan, np.float32) for pr in protos}
    KL = {pr: np.full((n_p, n_t, T), np.nan, np.float32) for pr in protos}

    rows = []
    for ip, p in enumerate(prompts):
        pid = p["id"]
        dirs = eng.sample_directions(
            n_t, seed=30_000 + pid, mode=args.direction_mode)
        pulse = Pulse(layer=eng.pulse_layer, directions=dirs,
                      magnitude=args.k * eng.median_norm)
        trA = eng.capture_ext(p["text"], pulse, gen_tokens=T, seed=0,
                              mode="free")
        trB = eng.capture_ext(p["text"], pulse, gen_tokens=T, seed=0,
                              mode="clamp")
        # CRITICAL gate: zero-pulse clamped row == free-run clean, bitwise
        assert np.array_equal(trB.resid[0], trA.resid[0]), (
            f"[{tag}] zero-pulse clamped != clean BITWISE (prompt {pid})")
        assert np.array_equal(trB.tokens[0], trA.tokens[0])
        assert np.array_equal(
            trB.tokens, np.broadcast_to(trB.tokens[0], trB.tokens.shape))
        assert float(np.abs(trB.kl_to_ref[0]).max()) == 0.0

        h_clean = trA.resid[0, final_l].astype(np.float32)
        baseline = float(np.median(np.linalg.norm(
            h_clean.astype(np.float64), axis=-1)))
        for pr, tr in (("unclamped", trA), ("clamped", trB)):
            ref = tr.resid[0, final_l]
            for i in range(n_t):
                D[pr][ip, i] = normalized_distance(
                    ref, tr.resid[1 + i, final_l], baseline=baseline)
                KL[pr][ip, i] = tr.kl_to_ref[1 + i]
                fit = fit_decay(tau[1:], D[pr][ip, i, 1:].astype(np.float64))
                t50 = tih50(tau, KL[pr][ip, i].astype(np.float64), ref_tau=1.0)
                d_at = trA.diverged_at(1 + i) if pr == "unclamped" else None
                rows.append(dict(
                    condition=cond_name, dose=dose, dose_label=dose_label,
                    protocol=pr, prompt_id=pid, register=p["register"],
                    trial=i, k=args.k,
                    A=fit["A"], lam=fit["lam"], c=fit["c"], r2=fit["r2"],
                    delta_aic=fit["delta_aic"], flat=bool(fit["flat"]),
                    censored=bool(fit["censored"]),
                    tih50=t50["tih50"],
                    tih50_censored=bool(t50["censored"]),
                    kl1=t50["ref_value"],
                    D1=float(D[pr][ip, i, 1]),
                    D_last=float(D[pr][ip, i, -1]),
                    diverged_at=-1 if d_at is None else d_at,
                    median_norm=eng.median_norm, baseline=baseline,
                ))

    np.savez_compressed(
        os.path.join(OUTDIR, f"curves_{tag}.npz"),
        prompt_ids=np.array([p["id"] for p in prompts]),
        condition=cond_name, dose=dose, T=T,
        **{f"D_{pr}": D[pr] for pr in protos},
        **{f"KL_{pr}": KL[pr] for pr in protos},
    )
    curves = {pr: (np.nanmean(D[pr], axis=1), np.nanmean(KL[pr], axis=1))
              for pr in protos}
    return rows, curves


# ------------------------------------------------------------------ #
# Summaries
# ------------------------------------------------------------------ #


def summarize(pci_df, isi_df, tih_curves, k_grid, args):
    from candle.isi import bootstrap_isi, isi_from_curve
    from candle.stats import bootstrap_ci
    from candle.tih import (bootstrap_curve_stat, fit_decay, lam_stat,
                            tih50, tih50_stat)

    out = {}
    keys = set()
    for df in (pci_df, isi_df):
        if len(df):
            keys |= set(zip(df["condition"], df["dose"], df["dose_label"]))
    for cond, dose in tih_curves:
        label = next((dl for c, d, dl in keys if c == cond and d == dose),
                     f"dose={dose:g}")
        keys.add((cond, dose, label))
    for cond, dose, dlabel in sorted(keys, key=str):
        key = f"{cond}:{dlabel}"
        entry = {"condition": cond, "dose": dose, "dose_label": dlabel}
        g = pci_df[(pci_df["condition"] == cond) & (pci_df["dose"] == dose)] \
            if len(pci_df) else pci_df
        if len(g):
            entry["pci"] = {}
            for col in ("pci", "pci_ss", "mean_B"):
                per_prompt = g.groupby("prompt_id")[col].mean().values
                m, lo, hi = bootstrap_ci(per_prompt, seed=0)
                entry["pci"][col] = [m, lo, hi]
            entry["pci"]["n_rows"] = int(len(g))
        gi = isi_df[(isi_df["condition"] == cond) & (isi_df["dose"] == dose)] \
            if len(isi_df) else isi_df
        if len(gi):
            entry["isi"] = {}
            for col in ("E", "E_beh"):
                mean_curve = gi.groupby("ik")[col].mean().reindex(
                    range(len(k_grid))).values
                per_prompt = gi.pivot_table(
                    index="prompt_id", columns="ik", values=col,
                    aggfunc="mean").reindex(columns=range(len(k_grid))).values
                entry["isi"][col] = {
                    "curve_k": [float(v) for v in k_grid],
                    "curve_mean": [float(v) for v in mean_curve],
                    "fit": isi_from_curve(k_grid, mean_curve),
                    "bootstrap": bootstrap_isi(
                        per_prompt, k_grid, n_boot=args.n_boot, seed=0),
                }
        curves = tih_curves.get((cond, dose))
        if curves:
            tau = np.arange(args.T, dtype=np.float64)
            entry["tih"] = {}
            for pr, (Dc, KLc) in curves.items():
                mean_D = np.nanmean(Dc, axis=0)
                mean_KL = np.nanmean(KLc, axis=0)
                fit = fit_decay(tau[1:], mean_D[1:])
                t50 = tih50(tau, mean_KL, ref_tau=1.0)
                entry["tih"][pr] = {
                    "lam": bootstrap_curve_stat(
                        Dc[:, 1:], tau[1:], lam_stat,
                        n_boot=args.n_boot, seed=0)["value"],
                    "tih50": bootstrap_curve_stat(
                        KLc, tau, tih50_stat,
                        n_boot=args.n_boot, seed=0)["value"],
                    "fit_mean_curve": {
                        kk: (bool(fit[kk]) if kk in ("flat", "censored")
                             else float(fit[kk]))
                        for kk in ("A", "lam", "c", "r2", "delta_aic",
                                   "flat", "censored")},
                    "tih50_mean_curve": float(t50["tih50"]),
                    "tih50_censored": bool(t50["censored"]),
                    "kl1_mean": float(t50["ref_value"]),
                    "D_curve": [round(float(v), 5) for v in mean_D],
                    "KL_curve": [round(float(v), 5) for v in mean_KL],
                }
        out[key] = entry
    return out


# ------------------------------------------------------------------ #


def main():
    argv = sys.argv[1:]
    fetch_code()
    args = parse_args(argv)
    do = {name.strip() for name in args.indices.split(",")}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device} torch={torch.__version__}", flush=True)

    import transformers
    print(f"transformers={transformers.__version__}", flush=True)

    code_path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    with open(os.path.join(code_path, "prompts.json")) as f:
        battery = json.load(f)
    prompts = battery["prompts"][: args.n_prompts]
    k_grid = np.geomspace(args.isi_k_min, args.isi_k_max, args.isi_n_k)
    conds = build_conditions(args)
    print(f"{len(prompts)} prompts, {args.n_trials} trials, T={args.T}; "
          f"conditions: {[(c, d) for c, d, _, _ in conds]}; "
          f"isi k_grid: {[round(float(v), 4) for v in k_grid]}", flush=True)

    from candle.anesthesia import make_condition
    from candle.engine import PerturbationEngine, Pulse

    eng = PerturbationEngine(
        args.model, device=device, dtype=dtype,
        pulse_layer_frac=args.pulse_layer_frac)
    print(f"[{args.model}] n_layers={eng.n_layers} d_model={eng.d_model} "
          f"pulse_layer={eng.pulse_layer}", flush=True)

    print("wrapper gates:", flush=True)
    gate_status = wrapper_gates(eng, prompts[0]["text"])

    pci_rows, isi_rows, tih_rows = [], [], []
    tih_curves, timings = {}, []
    for cond_name, dose, dose_label, dose_level in conds:
        tag = ("baseline" if cond_name == "baseline"
               else f"{cond_name}_{dose_label.replace('=', '')}")
        t0 = time.time()
        wrapper = make_condition(eng.model, cond_name, dose,
                                 seed=args.head_seed)
        with wrapper:
            # per-condition gates: bitwise determinism + zero pulse
            eng.assert_deterministic(prompts[0]["text"],
                                     gen_tokens=min(16, args.T))
            zp = Pulse(layer=eng.pulse_layer,
                       directions=np.zeros((1, eng.d_model), dtype=np.float32),
                       magnitude=0.0)
            tr = eng.capture_batch(prompts[0]["text"], zp,
                                   gen_tokens=min(16, args.T))
            assert np.array_equal(tr.resid[1], tr.resid[0]), "zero pulse != clean"

            # condition-relative pulse calibration + null
            eng.fit_directions([p["text"] for p in prompts])
            print(f"[{tag}] gates ok; median_norm={eng.median_norm:.3f}",
                  flush=True)

            if "pci" in do:
                rows = pci_block(eng, prompts, args, cond_name, dose,
                                 dose_label, tag)
                for r in rows:
                    r["dose_level"] = dose_level
                pci_rows.extend(rows)
                t_pci = time.time()
                print(f"[{tag}] pci done ({t_pci - t0:.0f}s)", flush=True)
            if "isi" in do:
                rows = isi_block(eng, prompts, k_grid, args, cond_name,
                                 dose, dose_label)
                for r in rows:
                    r["dose_level"] = dose_level
                isi_rows.extend(rows)
                print(f"[{tag}] isi done ({time.time() - t0:.0f}s cum)",
                      flush=True)
            if "tih" in do:
                rows, curves = tih_block(eng, prompts, args, cond_name,
                                         dose, dose_label, tag)
                for r in rows:
                    r["dose_level"] = dose_level
                tih_rows.extend(rows)
                tih_curves[(cond_name, dose)] = curves
                print(f"[{tag}] tih done ({time.time() - t0:.0f}s cum)",
                      flush=True)
        timings.append({"tag": tag, "wall_s": time.time() - t0})
        _save_and_maybe_upload(pci_rows, isi_rows, tih_rows, tih_curves,
                               k_grid, timings, gate_status, args,
                               final=False)

    _save_and_maybe_upload(pci_rows, isi_rows, tih_rows, tih_curves,
                           k_grid, timings, gate_status, args, final=True)
    print("ALL DONE", flush=True)


def _save_and_maybe_upload(pci_rows, isi_rows, tih_rows, tih_curves,
                           k_grid, timings, gate_status, args, final):
    os.makedirs(OUTDIR, exist_ok=True)
    pci_df = pd.DataFrame(pci_rows)
    isi_df = pd.DataFrame(isi_rows)
    tih_df = pd.DataFrame(tih_rows)
    if len(pci_df):
        pci_df.to_parquet(os.path.join(OUTDIR, "pci.parquet"), index=False)
    if len(isi_df):
        isi_df.to_parquet(os.path.join(OUTDIR, "isi.parquet"), index=False)
    if len(tih_df):
        tih_df.to_parquet(os.path.join(OUTDIR, "tih.parquet"), index=False)

    summary = {
        "run_name": args.run_name, "config": vars(args),
        "model": args.model, "gates": gate_status,
        "isi_k_grid": [float(v) for v in k_grid],
        "timings": timings,
        "conditions": summarize(pci_df, isi_df, tih_curves, k_grid, args),
    }
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    brief = {}
    for key, e in summary["conditions"].items():
        b = {}
        if "pci" in e:
            b["pci_ss"] = [round(v, 3) for v in e["pci"]["pci_ss"]]
            b["mean_B"] = [round(v, 4) for v in e["pci"]["mean_B"]]
        if "isi" in e:
            b["isi"] = [None if not np.isfinite(v) else round(v, 2)
                        for v in e["isi"]["E"]["bootstrap"]["isi"]]
            b["delta_aic"] = [None if not np.isfinite(v) else round(v, 1)
                              for v in e["isi"]["E"]["bootstrap"]["delta_aic"]]
        if "tih" in e:
            for pr in e["tih"]:
                b[f"tih50_{pr}"] = [
                    None if not np.isfinite(v) else round(v, 2)
                    for v in e["tih"][pr]["tih50"]]
        brief[key] = b
    print("SUMMARY:", json.dumps(brief, indent=2), flush=True)

    if args.no_upload:
        return
    api = HfApi()
    api.create_repo(args.results_repo, repo_type="dataset", private=True,
                    exist_ok=True)
    api.upload_folder(folder_path=OUTDIR, path_in_repo=args.run_name,
                      repo_id=args.results_repo, repo_type="dataset")
    print(f"uploaded to {args.results_repo}/{args.run_name} "
          f"(final={final})", flush=True)


if __name__ == "__main__":
    main()
