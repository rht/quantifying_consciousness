# CANDLE

**Consciousness-Adjacent Numerical Diagnostics for Language-model Evaluation.**

Consciousness-*relevant* structural indices for open-weight LMs, computed by
causal perturbation of internal activations (never "consciousness detected").
See `PLAN.md` for the full spec.

Phase 1 (this code): shared perturbation engine + **LLM-PCI** (a faithful port
of Casali et al. 2013's Perturbational Complexity Index to transformer
residual streams). ISI / TIH / anesthesia are later analysis heads on the same
engine.

## Layout

- `candle/lz76.py` — Lempel-Ziv 1976 complexity (Kaspar-Schuster), unit-tested.
- `candle/pci.py` — Δ → per-cell null threshold → binarize → LZ76 → Casali normalization (numpy-only).
- `candle/stats.py` — bootstrap CIs over prompts.
- `candle/engine.py` — `PerturbationEngine`: forward-hook pulse injection, greedy decode, batched trials, determinism gate (torch; runs on HF Jobs).
- `prompts.json` — 20-prompt battery, mixed register.
- `jobs/run_pci.py` — single-file UV job script for `hf jobs uv run`.

## Local tests (numpy-only; no torch installed locally)

```
uv run --with numpy --with pytest --with scipy pytest tests/ -q
```

Torch-dependent tests are `importorskip`-guarded and exercised inside jobs.

## Running on HF Jobs

Code is delivered via the `su3su2u1/candle-code` dataset repo:

```
hf upload su3su2u1/candle-code . . --repo-type dataset \
  --include "candle/*.py" --include "prompts.json" --include "tests/*.py"
```

Smoke test (CPU):

```
hf jobs uv run --flavor cpu-upgrade --secrets HF_TOKEN --timeout 45m -d \
  jobs/run_pci.py --models EleutherAI/pythia-70m \
  --n-prompts 3 --n-trials 5 --T 32 --run-name smoke-1
```

Full Phase-1 run (GPU):

```
hf jobs uv run --flavor l4x1 --secrets HF_TOKEN --timeout 4h -d \
  jobs/run_pci.py \
  --models EleutherAI/pythia-70m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b,EleutherAI/pythia-2.8b,random:EleutherAI/pythia-410m \
  --n-prompts 20 --n-trials 20 --T 64 --run-name phase1-full
```

Results land in the `su3su2u1/candle-results` dataset repo under
`<run-name>/pci.parquet` + `<run-name>/summary.json` + per-model
`matrices_*.npz` (per-trial Δ matrices + null threshold — everything
needed for offline re-analysis):

```
hf download su3su2u1/candle-results --repo-type dataset --local-dir results/
```

## Local re-analysis (size-robust PCI, no GPU)

Raw Casali-normalized PCI is not comparable across models with different
layer counts (finite-size LZ76 bias). `scripts/analyze_phase1.py`
recomputes every trial from the saved npz with shuffle-surrogate
normalization (`candle.pci.shuffle_pci`, noise ≡ 1.0 at any size) and the
fixed 6-layer common grid (`candle.pci.common_grid_pci`), then writes
`results/phase1_robust_summary.json` and
`results/figures/pci_scale_curve.png`:

```
python3 scripts/analyze_phase1.py --run results/phase1-full-3
```

Findings and interpretation: `results/phase1_analysis.md`.

## Phase 2: ISI (Ignition Sharpness Index)

`candle/isi.py` (numpy/scipy-only) + `jobs/run_isi.py`. Sweeps pulse
magnitude k over 16 log-spaced values in [0.05, 8.0]; broadcast extent E(k)
= fraction of significant cells in the late-and-distal region (tau > 8,
layer >= pulse_layer + 4; shallow-model fallback flagged), plus behavioral
variant E_beh(k) = 1 - clean/perturbed token agreement. Fits 4-param
logistic vs linear in ln(k): ISI = 1/s (Hill coefficient),
delta_aic = AIC(linear) - AIC(logistic) (positive = ignition), plus
ignition latency. The k=0.05 rows double as the sham null.

Smoke test (CPU):

```
hf jobs uv run --flavor cpu-upgrade --secrets HF_TOKEN --timeout 45m -d \
  jobs/run_isi.py --models EleutherAI/pythia-70m \
  --n-prompts 3 --n-trials 5 --T 32 --run-name isi-smoke-1
```

Full ISI run (GPU):

```
hf jobs uv run --flavor l4x1 --secrets HF_TOKEN --timeout 2h -d \
  jobs/run_isi.py \
  --models EleutherAI/pythia-70m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b,EleutherAI/pythia-2.8b,random:EleutherAI/pythia-410m \
  --n-prompts 20 --n-trials 20 --T 64 --run-name isi-full
```

Outputs: `<run-name>/isi.parquet` (per-(model,prompt,trial,k) rows: E,
E_beh, latency — raw curves, refittable locally without GPU) and
`<run-name>/summary.json` (per-model fits, ISI + delta_aic with
prompt-bootstrap CIs, latency-by-k).
