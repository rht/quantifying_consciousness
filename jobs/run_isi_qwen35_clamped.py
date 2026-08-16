# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=5,<6",
#   "accelerate",
#   "numpy",
#   "scipy",
#   "pandas",
#   "pyarrow",
#   "huggingface_hub",
# ]
# ///
"""CANDLE P5 extension: CLAMPED ISI k-sweep for the Qwen3.5-9B base/instruct
pair.

Clamped counterpart of run_isi_qwen35.py (run `isi-qwen35-1`), i.e. the
run_isi_clamped.py protocol carried over to Qwen3.5: transformers v5
(qwen3_5 arch support) and its own code repo su3su2u1/candle-code-qwen35 so
concurrent runs against su3su2u1/candle-code are not disturbed. Qwen3.5 is a
multimodal wrapper (Qwen3_5ForConditionalGeneration) with the text decoder at
model.model.language_model.layers and a hybrid attention stack: 24/32 layers
are gated-DeltaNet linear attention, every 4th layer (3, 7, ..., 31) is full
softmax attention. The engine handles both via _load_pretrained fallbacks and
the extended _get_layers path list.

The unclamped ISI dose-response is contaminated by the autoregressive
token-cascade route: one flipped argmax cascades into total divergence, an
ignition-shaped nonlinearity that exists even in models with no workspace
dynamics, and post-divergence deltas measure "processing different tokens"
rather than internal broadcast. This job reruns the k-sweep under the
KV-clamp protocol (engine.capture_ext, mode="clamp"): the pulse enters the
KV cache at the pulse position, but every generation step teacher-forces
the clean token stream into all rows, so the visible context is identical
to clean and the ONLY carrier of the perturbation is internal state.
Any nonlinearity of E(k) that survives clamping is genuinely internal.

Measures per (prompt, k, trial), all row-vs-row-0 within one batch:
  E       : broadcast extent of the binarized delta matrix in the
            late-and-distal region (same definition as run_isi_qwen35.py,
            but on clamped traces; threshold from the clamped lowest-k
            sham rows)
  E_vbeh  : "virtual behavioral" extent = fraction of steps whose OWN
            greedy argmax differs from clean's, under identical clean
            context -- the behavioral broadcast measure with the cascade
            route severed (uses ExtTrace.own_argmax)
  kl_late : mean KL(row || clean) of next-token distributions over the
            late region tau > tau_min -- a fully graded behavioral
            broadcast measure with no argmax discretisation at all
plus E_all, latency, kl_mean, delta_mean. Per-trial rows go to parquet
(feeds the local bimodality analysis); per-trial KL curves to npz.

In-job gates (hard asserts, per model):
  1. determinism: two clean runs bitwise-identical (engine gate);
  2. clamp==free for the zero-pulse row: capture_ext row 0 (zero pulse,
     teacher-forced by its own argmax) must reproduce the free-mode row 0
     trace bitwise at equal batch shape;
  3. free-mode own_argmax[0, :-1] == tokens[0, 1:] (argmax recording is
     consistent with the emitted stream);
  4. zero-direction perturbed row == clean row under clamp.

Model specs: plain HF ids, "random:<hf_id>" for a random-init control, or
"chat:<hf_id>" to wrap each prompt with the tokenizer's chat template
(user role + generation prompt) -- required for instruct models so base
vs instruct comparisons are not confounded (PLAN section 9). The pulse
site stays "last prompt token", i.e. the final token of the templated
assistant header.

Prompts, seeds, cov directions, trials and the k-grid [0.003, 2] match
isi-qwen35-1 (unclamped, same pair), so clamped-vs-unclamped is a matched
within-model comparison and isi-clamped-qwen-1 (the Qwen2.5 pair) is a
matched cross-generation reference.

Full run:
  hf jobs uv run --flavor l40sx1 --secrets HF_TOKEN --timeout 4h -d \
    jobs/run_isi_qwen35_clamped.py \
    --models Qwen/Qwen3.5-9B-Base,chat:Qwen/Qwen3.5-9B \
    --n-prompts 20 --n-trials 20 --T 64 --k-min 0.003 --k-max 2.0 \
    --n-k 16 --max-batch 16 --run-name isi-qwen35-clamped-1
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

CODE_REPO = "su3su2u1/candle-code-qwen35"
RESULTS_REPO = "su3su2u1/candle-results"


def fetch_code():
    path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    sys.path.insert(0, path)
    return path


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--models",
                   default="Qwen/Qwen3.5-9B-Base,chat:Qwen/Qwen3.5-9B",
                   help="comma-separated HF ids; 'random:' random-init, "
                        "'chat:' wraps prompts in the chat template")
    p.add_argument("--n-prompts", type=int, default=20)
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--k-grid", default="",
                   help="comma-separated magnitudes; empty = log-spaced "
                        "n-k points from k-min to k-max")
    p.add_argument("--k-min", type=float, default=0.003)
    p.add_argument("--k-max", type=float, default=2.0)
    p.add_argument("--n-k", type=int, default=16)
    p.add_argument("--tau-min", type=int, default=8)
    p.add_argument("--max-batch", type=int, default=16,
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
    from candle.isi import broadcast_extent, ignition_latency, late_distal_mask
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

    # --- gate 1: determinism (PLAN section 9) ---
    eng.assert_deterministic(prompts[0]["text"], gen_tokens=min(16, args.T))
    print(f"[{label}] gate 1 passed: deterministic traces", flush=True)

    # --- direction statistics (identical seeds/mode to isi-qwen35-1) ---
    eng.fit_directions([p["text"] for p in prompts])
    print(f"[{label}] median residual norm @ pulse layer = "
          f"{eng.median_norm:.3f}", flush=True)

    # --- gates 2-4: clamp-mode correctness on prompt 0 ---
    gate_T = min(16, args.T)
    gd = eng.sample_directions(1, seed=99, mode=args.direction_mode)
    gp = Pulse(layer=eng.pulse_layer, directions=gd,
               magnitude=1.0 * eng.median_norm)
    free = eng.capture_ext(prompts[0]["text"], gp, gen_tokens=gate_T,
                           mode="free")
    clamp = eng.capture_ext(prompts[0]["text"], gp, gen_tokens=gate_T,
                            mode="clamp")
    assert np.array_equal(clamp.resid[0], free.resid[0]), \
        "clamped zero-pulse row != free clean row (bitwise)"
    assert np.array_equal(clamp.tokens[0], free.tokens[0]), \
        "clamped zero-pulse tokens != free clean tokens"
    print(f"[{label}] gate 2 passed: clamp row0 == free row0 bitwise",
          flush=True)
    assert np.array_equal(free.own_argmax[0, :-1], free.tokens[0, 1:]), \
        "free-mode own_argmax inconsistent with emitted stream"
    print(f"[{label}] gate 3 passed: own_argmax matches emitted stream",
          flush=True)
    zp = Pulse(layer=eng.pulse_layer,
               directions=np.zeros((1, eng.d_model), dtype=np.float32),
               magnitude=0.0)
    zc = eng.capture_ext(prompts[0]["text"], zp, gen_tokens=gate_T,
                         mode="clamp")
    assert np.array_equal(zc.resid[1], zc.resid[0]), \
        "zero-direction clamped row != clean row"
    print(f"[{label}] gate 4 passed: zero pulse == clean under clamp",
          flush=True)

    n_k, n_trials = len(k_grid), args.n_trials
    k_ref = float(k_grid[-1])  # per-row magnitudes via direction pre-scaling
    late_sl = slice(args.tau_min + 1, args.T)  # tau > tau_min

    # --- capture: per prompt, all (k, trial) pairs, clamp mode ---
    # records[(pid, ik, it)] = (delta [L,T], e_vbeh, kl_curve [T])
    records = {}
    for p in prompts:
        pid = p["id"]
        dirs = eng.sample_directions(
            n_trials, seed=20_000 + pid, mode=args.direction_mode)
        pairs = [(ik, it) for ik in range(n_k) for it in range(n_trials)]
        t_p = time.time()
        for c0 in range(0, len(pairs), args.max_batch - 1):
            chunk = pairs[c0:c0 + args.max_batch - 1]
            rows = np.stack([
                dirs[it] * np.float32(k_grid[ik] / k_ref) for ik, it in chunk])
            pulse = Pulse(layer=eng.pulse_layer, directions=rows,
                          magnitude=k_ref * eng.median_norm)
            tr = eng.capture_ext(p["text"], pulse, gen_tokens=args.T,
                                 seed=0, mode="clamp")
            clean = tr.resid[0]
            for j, (ik, it) in enumerate(chunk):
                b = 1 + j
                delta = delta_matrix(clean, tr.resid[b])
                # virtual behavioral extent: would-be token flips over the
                # same support as E_beh (tokens tau=1..T-1)
                e_vbeh = float(
                    (tr.own_argmax[b, :-1] != tr.own_argmax[0, :-1]).mean())
                records[(pid, ik, it)] = (
                    delta, e_vbeh, tr.kl_to_ref[b].astype(np.float32))
        print(f"[{label}] prompt {pid} ({p['register']}): "
              f"{time.time() - t_p:.1f}s", flush=True)

    # --- null threshold: lowest-k clamped rows pooled (sham) ---
    null_deltas = np.stack([
        records[(p["id"], 0, it)][0]
        for p in prompts for it in range(n_trials)])
    theta = null_threshold(null_deltas, q=99.0)
    print(f"[{label}] null threshold from {len(null_deltas)} clamped sham "
          f"rows (k={k_grid[0]:.3g})", flush=True)

    # --- binarize + extents + latency ---
    rows, kl_store = [], np.full(
        (len(prompts), n_k, n_trials, args.T), np.nan, np.float32)
    for pi, p in enumerate(prompts):
        pid = p["id"]
        for ik, k in enumerate(k_grid):
            for it in range(n_trials):
                delta, e_vbeh, kl_curve = records[(pid, ik, it)]
                kl_store[pi, ik, it] = kl_curve
                B = binarize(delta, theta)
                rows.append(dict(
                    model=label, hf_id=hf_id, condition=condition,
                    chat_template=chat, protocol="clamp",
                    prompt_id=pid, register=p["register"], trial=it,
                    ik=ik, k=float(k),
                    E=broadcast_extent(B, mask),
                    E_vbeh=e_vbeh,
                    E_all=float(B.mean()),
                    latency=ignition_latency(B, layer_min),
                    kl_late=float(np.mean(kl_curve[late_sl])),
                    kl_mean=float(np.mean(kl_curve[1:])),
                    delta_mean=float(delta.mean()),
                    pulse_layer=eng.pulse_layer, n_layers=eng.n_layers,
                    distal_layer_min=layer_min,
                    distal_fallback=bool(fallback),
                    tau_min=args.tau_min,
                    d_model=eng.d_model, T=args.T,
                    direction_mode=args.direction_mode,
                    median_norm=eng.median_norm,
                ))

    wall = time.time() - t0
    print(f"[{label}] done in {wall:.0f}s", flush=True)
    # free the model before the next one loads: del alone leaves the
    # weights resident (reference cycles in the module graph) -- collect
    # cycles first, then release cached blocks.
    eng.model = eng.layers = None
    del eng
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        print(f"[{label}] freed; cuda allocated now "
              f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    return rows, kl_store, {"label": label, "wall_s": wall}


def summarize_model(g, k_grid, args):
    """Per-model fits + bootstrap CIs over prompts for the clamped
    extents. kl_late is fitted on a max-normalized curve (KL is not a
    fraction; the normalizer is reported)."""
    from candle.isi import bootstrap_isi, isi_from_curve

    out = {"n_rows": int(len(g))}
    for col in ("E", "E_vbeh", "kl_late"):
        mean_curve = g.groupby("ik")[col].mean().reindex(
            range(len(k_grid))).values.astype(float)
        per_prompt = g.pivot_table(
            index="prompt_id", columns="ik", values=col, aggfunc="mean"
        ).reindex(columns=range(len(k_grid))).values.astype(float)
        norm = 1.0
        if col == "kl_late":
            norm = float(np.nanmax(mean_curve))
            if not np.isfinite(norm) or norm <= 0:
                norm = 1.0
            mean_curve = mean_curve / norm
            per_prompt = per_prompt / norm
        fit = isi_from_curve(k_grid, mean_curve)
        boot = bootstrap_isi(per_prompt, k_grid, n_boot=args.n_boot, seed=0)
        out[col] = {
            "curve_k": [float(v) for v in k_grid],
            "curve_mean": [float(v) for v in mean_curve],
            "normalizer": norm,
            "fit": fit,
            "bootstrap": boot,
        }
    return out


def main():
    argv = sys.argv[1:]
    fetch_code()
    args = parse_args(argv)
    k_grid = get_k_grid(args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    all_rows, timings, kl_stores = [], [], {}
    for spec in args.models.split(","):
        spec = spec.strip()
        if not spec:
            continue
        rows, kl_store, tinfo = run_model(
            spec, prompts, k_grid, args, device, dtype)
        all_rows.extend(rows)
        kl_stores[tinfo["label"]] = kl_store
        timings.append(tinfo)
        # incremental save so partial results survive late failures
        _save_and_maybe_upload(all_rows, kl_stores, timings, k_grid, args,
                               final=False)

    _save_and_maybe_upload(all_rows, kl_stores, timings, k_grid, args,
                           final=True)
    print("ALL DONE", flush=True)


def _save_and_maybe_upload(all_rows, kl_stores, timings, k_grid, args, final):
    outdir = "/tmp/candle_out"
    os.makedirs(outdir, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(outdir, "isi_clamped.parquet"), index=False)
    np.savez_compressed(
        os.path.join(outdir, "kl_curves.npz"),
        **{label.replace("/", "__"): arr for label, arr in kl_stores.items()})

    summary = {"run_name": args.run_name, "config": vars(args),
               "protocol": "clamp",
               "k_grid": [float(v) for v in k_grid],
               "timings": timings, "models": {}}
    for label, g in df.groupby("model"):
        summary["models"][label] = summarize_model(g, k_grid, args)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    brief = {
        label: {
            col: {
                "isi": m[col]["bootstrap"]["isi"],
                "delta_aic": m[col]["bootstrap"]["delta_aic"],
                "k_mid": m[col]["fit"].get("k_mid"),
                "amp": m[col]["fit"].get("amp"),
                "curve": [round(v, 4) for v in m[col]["curve_mean"]],
            }
            for col in ("E", "E_vbeh", "kl_late")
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
