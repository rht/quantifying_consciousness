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
"""CANDLE Phase 1: LLM-PCI battery, runs on HF Jobs.

Downloads the candle package from the su3su2u1/candle-code dataset repo,
runs the perturbation engine + PCI head over models x prompts x trials, and
uploads parquet + summary.json to su3su2u1/candle-results/<run-name>/.

Model specs: plain HF ids, or "random:<hf_id>" for a random-init control.

Example (smoke):
  hf jobs uv run --flavor cpu-upgrade --secrets HF_TOKEN jobs/run_pci.py \
    --models EleutherAI/pythia-70m --n-prompts 3 --n-trials 5 --T 32 \
    --run-name smoke-1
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
    p.add_argument("--models", required=True,
                   help="comma-separated HF ids; prefix 'random:' for random-init")
    p.add_argument("--n-prompts", type=int, default=20)
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument("--n-sham", type=int, default=20)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--sham-k", type=float, default=0.05)
    p.add_argument("--direction-mode", default="cov", choices=["cov", "iso"])
    p.add_argument("--pulse-layer-frac", type=float, default=0.4)
    p.add_argument("--run-name", required=True)
    p.add_argument("--results-repo", default=RESULTS_REPO)
    p.add_argument("--no-upload", action="store_true")
    return p.parse_args(argv)


def run_model(spec, prompts, args, device, dtype):
    from candle.engine import PerturbationEngine, Pulse
    from candle.pci import delta_matrix, null_threshold, pci_from_traces

    random_init = spec.startswith("random:")
    hf_id = spec.split(":", 1)[1] if random_init else spec
    condition = "random_init" if random_init else "trained"
    label = f"random-init-{hf_id.split('/')[-1]}" if random_init else hf_id

    t0 = time.time()
    print(f"[{label}] loading (device={device}, dtype={dtype}) ...", flush=True)
    eng = PerturbationEngine(
        hf_id, device=device, dtype=dtype, random_init=random_init,
        pulse_layer_frac=args.pulse_layer_frac,
    )
    print(f"[{label}] n_layers={eng.n_layers} d_model={eng.d_model} "
          f"pulse_layer={eng.pulse_layer}", flush=True)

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
    print(f"[{label}] median residual norm @ pulse layer = "
          f"{eng.median_norm:.3f}", flush=True)

    # --- per prompt: one batch [clean | sham*n_sham | pert*n_trials] ---
    all_sham, per_prompt = [], []
    for p in prompts:
        pid = p["id"]
        dirs_sham = eng.sample_directions(
            args.n_sham, seed=10_000 + pid, mode=args.direction_mode)
        dirs_pert = eng.sample_directions(
            args.n_trials, seed=20_000 + pid, mode=args.direction_mode)
        # single batch, scaled per-row: encode sham rows at sham_k relative
        # magnitude by pre-scaling their unit directions.
        scale = np.concatenate([
            np.full(args.n_sham, args.sham_k / args.k, dtype=np.float32),
            np.ones(args.n_trials, dtype=np.float32),
        ])[:, None]
        dirs = np.concatenate([dirs_sham, dirs_pert], axis=0) * scale
        pulse = Pulse(layer=eng.pulse_layer, directions=dirs,
                      magnitude=args.k * eng.median_norm)
        t_p = time.time()
        tr = eng.capture_batch(p["text"], pulse, gen_tokens=args.T, seed=0)
        clean = tr.resid[0]
        sham_deltas = np.stack([
            delta_matrix(clean, tr.resid[1 + i]) for i in range(args.n_sham)])
        pert = tr.resid[1 + args.n_sham:]
        pert_deltas = np.stack([delta_matrix(clean, x) for x in pert])
        div = [tr.diverged_at(1 + args.n_sham + i) for i in range(args.n_trials)]
        all_sham.append(sham_deltas)
        per_prompt.append((p, pert_deltas, div, clean.shape))
        print(f"[{label}] prompt {pid} ({p['register']}): "
              f"{time.time() - t_p:.1f}s, diverged trials: "
              f"{sum(d is not None for d in div)}/{args.n_trials}", flush=True)

    # --- pooled null threshold: 99th pct per (layer, offset) cell ---
    theta = null_threshold(np.concatenate(all_sham, axis=0), q=99.0)

    # --- persist raw per-trial Delta matrices + null for offline re-analysis
    # (size-robust PCI variants, B-matrix heatmaps). float16 deltas:
    # [n_prompts, n_trials, L, T] is a few MB per model.
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez_compressed(
        os.path.join(OUTDIR, f"matrices_{label.replace('/', '_')}.npz"),
        deltas=np.stack([pd_ for _, pd_, _, _ in per_prompt]).astype(np.float16),
        sham_deltas=np.stack(all_sham).astype(np.float16),
        theta=theta.astype(np.float32),
        prompt_ids=np.array([p["id"] for p, _, _, _ in per_prompt]),
        diverged_at=np.array(
            [[-1 if d is None else d for d in div] for _, _, div, _ in per_prompt],
            dtype=np.int32),
        n_layers=eng.n_layers, d_model=eng.d_model,
        pulse_layer=eng.pulse_layer, median_norm=eng.median_norm,
        label=label, condition=condition,
    )

    rows = []
    for p, pert_deltas, div, _ in per_prompt:
        for i in range(args.n_trials):
            from candle.pci import binarize, casali_pci
            B = binarize(pert_deltas[i], theta)
            pci, extent = casali_pci(B)
            d_at = div[i]
            if d_at is not None and d_at >= 2:
                pci_pre, ext_pre = casali_pci(B[:, :d_at])
            elif d_at is None:  # never diverged: full window is pre-div
                pci_pre, ext_pre = pci, extent
            else:
                pci_pre, ext_pre = float("nan"), float("nan")
            rows.append(dict(
                model=label, hf_id=hf_id, condition=condition,
                prompt_id=p["id"], register=p["register"], trial=i,
                k=args.k, pci=pci, pci_prediv=pci_pre, mean_B=extent,
                mean_B_prediv=ext_pre,
                delta_mean=float(pert_deltas[i].mean()),
                diverged_at=-1 if d_at is None else d_at,
                pulse_layer=eng.pulse_layer, n_layers=eng.n_layers,
                d_model=eng.d_model, T=args.T,
                direction_mode=args.direction_mode,
                median_norm=eng.median_norm,
            ))

    wall = time.time() - t0
    print(f"[{label}] done in {wall:.0f}s", flush=True)
    del eng
    if device == "cuda":
        torch.cuda.empty_cache()
    return rows, {"label": label, "wall_s": wall}


def main():
    argv = sys.argv[1:]
    fetch_code()
    args = parse_args(argv)
    from candle.stats import bootstrap_ci

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bfloat16, not float16: pythia in fp16 overflows to NaN on GPU
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device} torch={torch.__version__}", flush=True)

    code_path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    with open(os.path.join(code_path, "prompts.json")) as f:
        battery = json.load(f)
    prompts = battery["prompts"][: args.n_prompts]
    print(f"{len(prompts)} prompts, {args.n_trials} trials, T={args.T}",
          flush=True)

    all_rows, timings = [], []
    for spec in args.models.split(","):
        spec = spec.strip()
        if not spec:
            continue
        rows, tinfo = run_model(spec, prompts, args, device, dtype)
        all_rows.extend(rows)
        timings.append(tinfo)
        # incremental save so partial results survive late failures
        _save_and_maybe_upload(all_rows, timings, args, final=False)

    _save_and_maybe_upload(all_rows, timings, args, final=True)
    print("ALL DONE", flush=True)


def _save_and_maybe_upload(all_rows, timings, args, final):
    from candle.stats import bootstrap_ci

    outdir = OUTDIR
    os.makedirs(outdir, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(outdir, "pci.parquet"), index=False)

    summary = {"run_name": args.run_name, "config": vars(args),
               "timings": timings, "models": {}}
    for label, g in df.groupby("model"):
        per_prompt = g.groupby("prompt_id")["pci"].mean().values
        mean, lo, hi = bootstrap_ci(per_prompt, seed=0)
        per_prompt_ext = g.groupby("prompt_id")["mean_B"].mean().values
        emean, elo, ehi = bootstrap_ci(per_prompt_ext, seed=0)
        summary["models"][label] = {
            "pci": [mean, lo, hi],
            "mean_B": [emean, elo, ehi],
            "pci_prediv_mean": float(np.nanmean(g["pci_prediv"].values)),
            "n_rows": int(len(g)),
        }
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("SUMMARY:", json.dumps(summary["models"], indent=2), flush=True)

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
