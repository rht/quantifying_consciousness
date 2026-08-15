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
"""CANDLE Phase 3: TIH (Temporal Integration Horizon) KV-clamp battery.

Downloads the candle package from the su3su2u1/candle-code dataset repo and
runs, per (model, prompt), three protocols sharing one pulse (k=1.0,
covariance-matched directions):

  unclamped : free-running perturbed generation (capture_ext mode="free");
              decay here includes memory laundered through emitted tokens.
  clamped   : KV-clamp (mode="clamp") -- pulse enters the KV cache at the
              pulse position, but every generation step teacher-forces the
              clean token stream, so the ONLY carrier of the perturbation
              is internal KV state. The *clamped* lam is the TIH index.
  lobotomy  : P7 sanity check (--lobotomy-models): same as clamped but
              generation-step attention to positions <= pulse position is
              masked, severing the internal route; TIH must collapse to ~0.

CRITICAL in-job gate (PLAN sections 6+8): for every prompt, the zero-pulse
clamped row must reproduce the free-run clean trace BITWISE (hard assert).

Outputs per model: per-trial D(tau) and KL(tau) curves (npz, refittable
locally), per-trial fit rows (tih.parquet), per-model bootstrap summaries
(summary.json) -> su3su2u1/candle-results/<run-name>/.

Example (smoke):
  hf jobs uv run --flavor l4x1 --secrets HF_TOKEN jobs/run_tih.py \
    --models EleutherAI/pythia-70m,EleutherAI/pythia-410m \
    --n-prompts 3 --n-trials 5 --T 32 --run-name tih-smoke-1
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
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--direction-mode", default="cov", choices=["cov", "iso"])
    p.add_argument("--pulse-layer-frac", type=float, default=0.4)
    p.add_argument("--lobotomy-models", default="EleutherAI/pythia-410m",
                   help="comma-separated model specs that also get the P7 "
                        "KV-lobotomy condition")
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--run-name", required=True)
    p.add_argument("--results-repo", default=RESULTS_REPO)
    p.add_argument("--no-upload", action="store_true")
    return p.parse_args(argv)


def run_model(spec, prompts, args, device, dtype):
    from candle.engine import PerturbationEngine, Pulse
    from candle.tih import fit_decay, normalized_distance, tih50

    random_init = spec.startswith("random:")
    hf_id = spec.split(":", 1)[1] if random_init else spec
    condition = "random_init" if random_init else "trained"
    label = f"random-init-{hf_id.split('/')[-1]}" if random_init else hf_id
    lobotomy = spec in {s.strip() for s in args.lobotomy_models.split(",") if s}

    t0 = time.time()
    print(f"[{label}] loading (device={device}, dtype={dtype}) ...", flush=True)
    eng = PerturbationEngine(
        hf_id, device=device, dtype=dtype, random_init=random_init,
        pulse_layer_frac=args.pulse_layer_frac,
    )
    print(f"[{label}] n_layers={eng.n_layers} d_model={eng.d_model} "
          f"pulse_layer={eng.pulse_layer} lobotomy={lobotomy}", flush=True)

    # --- determinism gate (PLAN section 9) ---
    eng.assert_deterministic(prompts[0]["text"], gen_tokens=min(16, args.T))
    print(f"[{label}] determinism check passed (bitwise-identical traces)",
          flush=True)

    # --- direction statistics from the clean prompt battery ---
    eng.fit_directions([p["text"] for p in prompts])
    print(f"[{label}] median residual norm @ pulse layer = "
          f"{eng.median_norm:.3f}", flush=True)

    T, n_t, n_p = args.T, args.n_trials, len(prompts)
    final_l = eng.n_layers - 1
    tau = np.arange(T, dtype=np.float64)
    protos = ["unclamped", "clamped"] + (["lobotomy"] if lobotomy else [])
    D = {pr: np.full((n_p, n_t, T), np.nan, np.float32) for pr in protos}
    KL = {pr: np.full((n_p, n_t, T), np.nan, np.float32) for pr in protos}
    clean_norms = np.zeros((n_p, T), np.float32)
    baselines = np.zeros(n_p, np.float32)
    div_at = np.full((n_p, n_t), -1, np.int32)

    rows = []
    for ip, p in enumerate(prompts):
        pid = p["id"]
        t_p = time.time()
        dirs = eng.sample_directions(
            n_t, seed=30_000 + pid, mode=args.direction_mode)
        pulse = Pulse(layer=eng.pulse_layer, directions=dirs,
                      magnitude=args.k * eng.median_norm)

        trA = eng.capture_ext(p["text"], pulse, gen_tokens=T, seed=0,
                              mode="free")
        trB = eng.capture_ext(p["text"], pulse, gen_tokens=T, seed=0,
                              mode="clamp")

        # --- CRITICAL correctness gate (PLAN sections 6+8, step 4):
        # the zero-pulse clamped row (row 0 of the clamp batch) must
        # reproduce the free-run clean trace bitwise, every prompt.
        assert np.array_equal(trB.resid[0], trA.resid[0]), (
            f"[{label}] zero-pulse clamped != clean BITWISE (prompt {pid}): "
            "KV-clamp protocol is not trace-preserving")
        assert np.array_equal(trB.tokens[0], trA.tokens[0]), (
            f"[{label}] zero-pulse clamped tokens != y_clean (prompt {pid})")
        # teacher forcing: every clamped row's visible context == y_clean
        assert np.array_equal(
            trB.tokens, np.broadcast_to(trB.tokens[0], trB.tokens.shape)), (
            f"[{label}] clamped rows saw diverging contexts (prompt {pid})")
        assert float(np.abs(trB.kl_to_ref[0]).max()) == 0.0

        caps = {"unclamped": trA, "clamped": trB}
        if lobotomy:
            caps["lobotomy"] = eng.capture_ext(
                p["text"], pulse, gen_tokens=T, seed=0, mode="clamp",
                forced_tokens=trA.tokens[0], lobotomize=True)

        h_clean = trA.resid[0, final_l].astype(np.float32)
        baseline = float(np.median(np.linalg.norm(
            h_clean.astype(np.float64), axis=-1)))
        clean_norms[ip] = np.linalg.norm(h_clean, axis=-1)
        baselines[ip] = baseline
        for i in range(n_t):
            d = trA.diverged_at(1 + i)
            div_at[ip, i] = -1 if d is None else d

        for pr, tr in caps.items():
            ref = tr.resid[0, final_l]
            for i in range(n_t):
                D[pr][ip, i] = normalized_distance(
                    ref, tr.resid[1 + i, final_l], baseline=baseline)
                KL[pr][ip, i] = tr.kl_to_ref[1 + i]
                fit = fit_decay(tau[1:], D[pr][ip, i, 1:].astype(np.float64))
                t50 = tih50(tau, KL[pr][ip, i].astype(np.float64), ref_tau=1.0)
                rows.append(dict(
                    model=label, hf_id=hf_id, condition=condition,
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
                    diverged_at=int(div_at[ip, i]) if pr == "unclamped" else -1,
                    pulse_layer=eng.pulse_layer, n_layers=eng.n_layers,
                    d_model=eng.d_model, T=T,
                    direction_mode=args.direction_mode,
                    median_norm=eng.median_norm, baseline=baseline,
                ))

        msg = ", ".join(
            f"{pr}: D1={np.nanmean(D[pr][ip, :, 1]):.4f} "
            f"KL1={np.nanmean(KL[pr][ip, :, 1]):.4f} "
            f"KLend={np.nanmean(KL[pr][ip, :, -1]):.4f}"
            for pr in caps)
        print(f"[{label}] prompt {pid} ({p['register']}): "
              f"{time.time() - t_p:.1f}s, clamp gate OK, "
              f"diverged {int((div_at[ip] >= 0).sum())}/{n_t} | {msg}",
              flush=True)

    # --- persist raw per-trial curves for local refits ---
    os.makedirs(OUTDIR, exist_ok=True)
    npz = dict(
        prompt_ids=np.array([p["id"] for p in prompts]),
        diverged_at=div_at, clean_norms=clean_norms, baselines=baselines,
        n_layers=eng.n_layers, d_model=eng.d_model,
        pulse_layer=eng.pulse_layer, median_norm=eng.median_norm,
        k=args.k, T=T, label=label, condition=condition,
    )
    for pr in protos:
        npz[f"D_{pr}"] = D[pr]
        npz[f"KL_{pr}"] = KL[pr]
    np.savez_compressed(
        os.path.join(OUTDIR, f"curves_{label.replace('/', '_')}.npz"), **npz)

    wall = time.time() - t0
    print(f"[{label}] done in {wall:.0f}s", flush=True)
    del eng
    if device == "cuda":
        torch.cuda.empty_cache()
    curves = {pr: (np.nanmean(D[pr], axis=1), np.nanmean(KL[pr], axis=1))
              for pr in protos}  # per-prompt mean curves [n_p, T]
    return rows, curves, {"label": label, "wall_s": wall}


def summarize_model(curves, T, args):
    """Per-protocol bootstrap-over-prompts summaries from mean curves."""
    from candle.tih import bootstrap_curve_stat, fit_decay, lam_stat, tih50, tih50_stat

    tau = np.arange(T, dtype=np.float64)
    out = {}
    for pr, (Dc, KLc) in curves.items():
        mean_D = np.nanmean(Dc, axis=0)
        mean_KL = np.nanmean(KLc, axis=0)
        fit = fit_decay(tau[1:], mean_D[1:])
        t50 = tih50(tau, mean_KL, ref_tau=1.0)
        out[pr] = {
            "lam": bootstrap_curve_stat(
                Dc[:, 1:], tau[1:], lam_stat,
                n_boot=args.n_boot, seed=0)["value"],
            "tih50": bootstrap_curve_stat(
                KLc, tau, tih50_stat, n_boot=args.n_boot, seed=0)["value"],
            "fit_mean_curve": {key: (bool(fit[key]) if key in ("flat", "censored")
                                     else float(fit[key]))
                               for key in ("A", "lam", "c", "r2", "delta_aic",
                                           "flat", "censored")},
            "tih50_mean_curve": float(t50["tih50"]),
            "tih50_censored": bool(t50["censored"]),
            "kl1_mean": float(t50["ref_value"]),
            "D_curve": [round(float(v), 5) for v in mean_D],
            "KL_curve": [round(float(v), 5) for v in mean_KL],
        }
    return out


def main():
    argv = sys.argv[1:]
    fetch_code()
    args = parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bfloat16, not float16: pythia in fp16 overflows to NaN on GPU
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device} torch={torch.__version__}", flush=True)

    code_path = snapshot_download(repo_id=CODE_REPO, repo_type="dataset")
    with open(os.path.join(code_path, "prompts.json")) as f:
        battery = json.load(f)
    prompts = battery["prompts"][: args.n_prompts]
    print(f"{len(prompts)} prompts, {args.n_trials} trials, T={args.T}, "
          f"k={args.k}, lobotomy_models={args.lobotomy_models}", flush=True)

    all_rows, timings, model_curves = [], [], {}
    for spec in args.models.split(","):
        spec = spec.strip()
        if not spec:
            continue
        rows, curves, tinfo = run_model(spec, prompts, args, device, dtype)
        all_rows.extend(rows)
        model_curves[tinfo["label"]] = curves
        timings.append(tinfo)
        # incremental save so partial results survive late failures
        _save_and_maybe_upload(all_rows, model_curves, timings, args, final=False)

    _save_and_maybe_upload(all_rows, model_curves, timings, args, final=True)
    print("ALL DONE", flush=True)


def _save_and_maybe_upload(all_rows, model_curves, timings, args, final):
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(OUTDIR, "tih.parquet"), index=False)

    summary = {"run_name": args.run_name, "config": vars(args),
               "timings": timings, "models": {}}
    for label, curves in model_curves.items():
        summary["models"][label] = summarize_model(curves, args.T, args)
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    brief = {
        label: {pr: {"lam": [None if not np.isfinite(v) else round(v, 2)
                             for v in m[pr]["lam"]],
                     "tih50": [None if not np.isfinite(v) else round(v, 2)
                               for v in m[pr]["tih50"]],
                     "kl1": round(m[pr]["kl1_mean"], 4)}
                for pr in m}
        for label, m in summary["models"].items()
    }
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
