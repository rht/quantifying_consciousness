# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=4.51,<5",
#   "accelerate",
#   "numpy",
#   "scipy",
#   "pandas",
#   "pyarrow",
#   "huggingface_hub",
# ]
# ///
"""CANDLE Phase 2 (modern-family replication): ISI k-sweep over the Qwen3
pretrain-only scale ladder, runs on HF Jobs.

Same protocol as run_isi.py -- this variant exists only to (a) pin
transformers>=4.51, the first release with the `qwen3` architecture, and
(b) document the ladder: Qwen3-0.6B/1.7B/4B/8B-Base plus a random-init
control re-initialized from the Qwen3-1.7B-Base config, mirroring the
pythia-410m random-init floor of the original Pythia sweep. All five are
pretrain-only (no chat template, no instruct tuning), so the sweep isolates
scale exactly as the Pythia ladder did with a 2025-era architecture
(GQA + QK-norm + SwiGLU, 28/28/36/36 layers).

Downloads the candle package from the su3su2u1/candle-code dataset repo,
sweeps pulse magnitude k over a log-spaced grid for each model x prompt x
trial, computes broadcast extent E(k) (late-and-distal region) and the
behavioral variant E_beh(k), fits logistic vs linear dose-response curves,
and uploads parquet + summary.json to su3su2u1/candle-results/<run-name>/.

The lowest-k rows (default k=0.05) double as the sham null: the per-cell
binarization threshold theta is the 99th percentile of their deltas pooled
over prompts and trials (no separate sham batch is run).

Model specs: plain HF ids, "random:<hf_id>" for a random-init control, or
"chat:<hf_id>" to wrap each prompt with the tokenizer's chat template
(user role + generation prompt) -- required for instruct models so base
vs instruct comparisons are not confounded (PLAN section 9). The pulse
site stays "last prompt token", i.e. the final token of the templated
assistant header.

Example (GPU smoke, all five conditions, wide grid to locate ignition):
  hf jobs uv run --flavor l4x1 --secrets HF_TOKEN --timeout 45m -d \
    jobs/run_isi_qwen3.py \
    --models Qwen/Qwen3-0.6B-Base,Qwen/Qwen3-1.7B-Base,Qwen/Qwen3-4B-Base,\
Qwen/Qwen3-8B-Base,random:Qwen/Qwen3-1.7B-Base \
    --n-prompts 2 --n-trials 3 --T 32 --k-min 0.003 --k-max 32 --n-k 8 \
    --max-batch 16 --run-name isi-qwen3-smoke-1
"""

import argparse
import gc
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


def fetch_code():
    path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    sys.path.insert(0, path)
    return path


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True,
                   help="comma-separated HF ids; prefix 'random:' for random-init")
    p.add_argument("--n-prompts", type=int, default=20)
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--k-grid", default="",
                   help="comma-separated magnitudes; empty = log-spaced "
                        "n-k points from k-min to k-max")
    p.add_argument("--k-min", type=float, default=0.05)
    p.add_argument("--k-max", type=float, default=8.0)
    p.add_argument("--n-k", type=int, default=16)
    p.add_argument("--tau-min", type=int, default=8)
    p.add_argument("--max-batch", type=int, default=40,
                   help="max rows per forward batch incl. the clean element")
    p.add_argument("--direction-mode", default="cov", choices=["cov", "iso"])
    p.add_argument("--pulse-layer-frac", type=float, default=0.4)
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--run-name", required=True)
    p.add_argument("--results-repo", default=RESULTS_REPO)
    p.add_argument("--no-upload", action="store_true")
    return p.parse_args(argv)


def get_k_grid(args):
    if args.k_grid.strip():
        k = np.array(sorted(float(v) for v in args.k_grid.split(",")))
    else:
        k = np.geomspace(args.k_min, args.k_max, args.n_k)
    return k.astype(np.float64)


def run_model(spec, prompts, k_grid, args, device, dtype):
    from candle.engine import PerturbationEngine, Pulse
    from candle.isi import (behavioral_extent, broadcast_extent,
                            ignition_latency, late_distal_mask)
    from candle.pci import binarize, delta_matrix, null_threshold

    random_init = spec.startswith("random:")
    chat = spec.startswith("chat:")
    hf_id = spec.split(":", 1)[1] if (random_init or chat) else spec
    condition = "random_init" if random_init else "trained"
    label = f"random-init-{hf_id.split('/')[-1]}" if random_init else hf_id

    t0 = time.time()
    print(f"[{label}] loading (device={device}, dtype={dtype}) ...", flush=True)
    eng = PerturbationEngine(
        hf_id, device=device, dtype=dtype, random_init=random_init,
        pulse_layer_frac=args.pulse_layer_frac, chat_template=chat,
    )
    if chat:
        n_raw = len(eng.tokenizer(prompts[0]["text"]).input_ids)
        n_tmpl = eng._encode(prompts[0]["text"]).shape[1]
        print(f"[{label}] chat template ON: prompt 0 tokens "
              f"{n_raw} raw -> {n_tmpl} templated", flush=True)
    mask, layer_min, fallback = late_distal_mask(
        eng.n_layers, args.T, eng.pulse_layer, tau_min=args.tau_min)
    print(f"[{label}] n_layers={eng.n_layers} d_model={eng.d_model} "
          f"pulse_layer={eng.pulse_layer} distal_layer_min={layer_min} "
          f"shallow_fallback={fallback} region_cells={int(mask.sum())}",
          flush=True)

    # --- determinism gate (PLAN section 9) ---
    eng.assert_deterministic(prompts[0]["text"], gen_tokens=min(16, args.T))
    print(f"[{label}] determinism check passed (bitwise-identical traces)",
          flush=True)

    # --- zero-pulse in-batch correctness check ---
    zp = Pulse(layer=eng.pulse_layer,
               directions=np.zeros((1, eng.d_model), dtype=np.float32),
               magnitude=0.0)
    tr = eng.capture_batch(prompts[0]["text"], zp, gen_tokens=min(16, args.T))
    assert np.array_equal(tr.resid[1], tr.resid[0]), "zero pulse != clean"
    print(f"[{label}] zero-pulse == clean check passed", flush=True)

    # --- direction statistics from the clean prompt battery ---
    eng.fit_directions([p["text"] for p in prompts])
    # fit_directions() is what fills median_norm (None until then); every
    # pulse magnitude below is scaled by it, so pin the invariant here
    # rather than let a None propagate into the Pulse spec.
    assert eng.median_norm is not None, "fit_directions() did not set median_norm"
    median_norm = float(eng.median_norm)
    print(f"[{label}] median residual norm @ pulse layer = "
          f"{median_norm:.3f}", flush=True)

    n_k, n_trials = len(k_grid), args.n_trials
    k_ref = float(k_grid[-1])  # per-row magnitudes via direction pre-scaling

    # --- capture: per prompt, all (k, trial) pairs in chunked batches ---
    # records[(pid, ik, it)] = (delta [L, T], e_beh, diverged_at)
    records = {}
    for p in prompts:
        pid = p["id"]
        dirs = eng.sample_directions(
            n_trials, seed=20_000 + pid, mode=args.direction_mode)
        pairs = [(ik, it) for ik in range(n_k) for it in range(n_trials)]
        t_p = time.time()
        n_div = 0
        for c0 in range(0, len(pairs), args.max_batch - 1):
            chunk = pairs[c0:c0 + args.max_batch - 1]
            rows = np.stack([
                dirs[it] * np.float32(k_grid[ik] / k_ref) for ik, it in chunk])
            pulse = Pulse(layer=eng.pulse_layer, directions=rows,
                          magnitude=k_ref * median_norm)
            tr = eng.capture_batch(p["text"], pulse, gen_tokens=args.T, seed=0)
            clean = tr.resid[0]
            for j, (ik, it) in enumerate(chunk):
                delta = delta_matrix(clean, tr.resid[1 + j])
                e_beh = behavioral_extent(tr.tokens[0], tr.tokens[1 + j])
                div = tr.diverged_at(1 + j)
                n_div += div is not None
                records[(pid, ik, it)] = (delta, e_beh, div)
        print(f"[{label}] prompt {pid} ({p['register']}): "
              f"{time.time() - t_p:.1f}s, diverged rows: "
              f"{n_div}/{len(pairs)}", flush=True)

    # --- null threshold: lowest-k rows pooled over prompts (sham) ---
    null_deltas = np.stack([
        records[(p["id"], 0, it)][0]
        for p in prompts for it in range(n_trials)])
    theta = null_threshold(null_deltas, q=99.0)
    print(f"[{label}] null threshold from {len(null_deltas)} sham rows "
          f"(k={k_grid[0]:.3g})", flush=True)

    # --- binarize + extents + latency ---
    rows = []
    for p in prompts:
        pid = p["id"]
        for ik, k in enumerate(k_grid):
            for it in range(n_trials):
                delta, e_beh, div = records[(pid, ik, it)]
                B = binarize(delta, theta)
                rows.append(dict(
                    model=label, hf_id=hf_id, condition=condition,
                    chat_template=chat,
                    prompt_id=pid, register=p["register"], trial=it,
                    ik=ik, k=float(k),
                    E=broadcast_extent(B, mask),
                    E_beh=e_beh,
                    E_all=float(B.mean()),
                    latency=ignition_latency(B, layer_min),
                    delta_mean=float(delta.mean()),
                    diverged_at=-1 if div is None else div,
                    pulse_layer=eng.pulse_layer, n_layers=eng.n_layers,
                    distal_layer_min=layer_min,
                    distal_fallback=bool(fallback),
                    tau_min=args.tau_min,
                    d_model=eng.d_model, T=args.T,
                    direction_mode=args.direction_mode,
                    median_norm=median_norm,
                ))

    wall = time.time() - t0
    print(f"[{label}] done in {wall:.0f}s", flush=True)
    # free the model before the next one loads: del alone leaves the
    # weights resident (reference cycles in the module graph) -- collect
    # cycles first, then release cached blocks. Without this, back-to-back
    # 7B models OOM a 24GB card at the second load.
    eng.model = eng.layers = None
    del eng
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        print(f"[{label}] freed; cuda allocated now "
              f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    return rows, {"label": label, "wall_s": wall}


def summarize_model(g, k_grid, args):
    """Per-model fits + bootstrap CIs over prompts, for E and E_beh."""
    from candle.isi import bootstrap_isi, isi_from_curve

    out = {"n_rows": int(len(g))}
    for col in ("E", "E_beh"):
        mean_curve = g.groupby("ik")[col].mean().reindex(
            range(len(k_grid))).values
        per_prompt = g.pivot_table(
            index="prompt_id", columns="ik", values=col, aggfunc="mean"
        ).reindex(columns=range(len(k_grid))).values
        fit = isi_from_curve(k_grid, mean_curve)
        boot = bootstrap_isi(per_prompt, k_grid,
                             n_boot=args.n_boot, seed=0)
        out[col] = {
            "curve_k": [float(v) for v in k_grid],
            "curve_mean": [float(v) for v in mean_curve],
            "fit": fit,
            "bootstrap": boot,
        }
    # ignition latency for supra-threshold k (k > fitted midpoint of E)
    k_mid = out["E"]["fit"].get("k_mid", float("nan"))
    lat = g[g["latency"] >= 0]
    lat_by_k = lat.groupby("ik")["latency"].mean()
    out["latency"] = {
        "mean_by_k": [float(lat_by_k.get(ik, float("nan")))
                      for ik in range(len(k_grid))],
        "frac_ignited_by_k": [
            float((g[g["ik"] == ik]["latency"] >= 0).mean())
            for ik in range(len(k_grid))],
        "supra_threshold_mean": float(
            lat[lat["k"] > k_mid]["latency"].mean())
            if np.isfinite(k_mid) and (lat["k"] > k_mid).any() else float("nan"),
        "k_mid_used": float(k_mid),
    }
    return out


def main():
    argv = sys.argv[1:]
    fetch_code()
    args = parse_args(argv)
    k_grid = get_k_grid(args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bfloat16, not float16: pythia in fp16 overflows to NaN on GPU
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device} torch={torch.__version__}", flush=True)
    print(f"k_grid ({len(k_grid)}): "
          + ", ".join(f"{k:.3g}" for k in k_grid), flush=True)

    code_path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    with open(os.path.join(code_path, "prompts.json")) as f:
        battery = json.load(f)
    prompts = battery["prompts"][: args.n_prompts]
    print(f"{len(prompts)} prompts, {args.n_trials} trials, T={args.T}, "
          f"max_batch={args.max_batch}", flush=True)

    all_rows, timings = [], []
    for spec in args.models.split(","):
        spec = spec.strip()
        if not spec:
            continue
        rows, tinfo = run_model(spec, prompts, k_grid, args, device, dtype)
        all_rows.extend(rows)
        timings.append(tinfo)
        # incremental save so partial results survive late failures
        _save_and_maybe_upload(all_rows, timings, k_grid, args, final=False)

    _save_and_maybe_upload(all_rows, timings, k_grid, args, final=True)
    print("ALL DONE", flush=True)


def _save_and_maybe_upload(all_rows, timings, k_grid, args, final):
    outdir = "/tmp/candle_out"
    os.makedirs(outdir, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(outdir, "isi.parquet"), index=False)

    summary = {"run_name": args.run_name, "config": vars(args),
               "k_grid": [float(v) for v in k_grid],
               "timings": timings, "models": {}}
    for label, g in df.groupby("model"):
        summary["models"][label] = summarize_model(g, k_grid, args)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    brief = {
        label: {
            "isi": m["E"]["bootstrap"]["isi"],
            "delta_aic": m["E"]["bootstrap"]["delta_aic"],
            "k_mid": m["E"]["fit"].get("k_mid"),
            "amp": m["E"]["fit"].get("amp"),
            "E_curve": [round(v, 4) for v in m["E"]["curve_mean"]],
        }
        for label, m in summary["models"].items()
    }
    print("SUMMARY:", json.dumps(brief, indent=2), flush=True)

    if args.no_upload:
        return
    api = HfApi()
    api.create_repo(args.results_repo, repo_type="dataset", private=True,
                    exist_ok=True)
    api.upload_folder(folder_path=outdir, path_in_repo=args.run_name,
                      repo_id=args.results_repo, repo_type="dataset")
    print(f"uploaded to {args.results_repo}/{args.run_name} "
          f"(final={final})", flush=True)


if __name__ == "__main__":
    main()
