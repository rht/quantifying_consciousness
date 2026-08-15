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
`<run-name>/pci.parquet` + `<run-name>/summary.json`:

```
hf download su3su2u1/candle-results --repo-type dataset --local-dir results/
```
