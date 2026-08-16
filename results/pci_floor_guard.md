# PCI floor guard — soundness control (PLAN_soundness_review item 3)

Casali-normalized PCI divides by `L·T·H(p)/log₂(L·T)`. As the response
extent `p → 0` that denominator collapses faster than `c_LZ` does, so a
matrix with a handful of suprathreshold cells scores *higher* than an
awake one instead of flooring — the failure mode that would spuriously
falsify P2 ("random-init floors the index"). Casali et al. 2013 avoided
it by computing PCI only for sessions with a **significant evoked
response**; `candle/pci.py` now ports that precondition.

## The guard

`casali_pci(B)` returns the `undefined` value (default `0.0`) when the
number of suprathreshold cells `S = p·L·T` falls below `s_crit`:

> `s_crit(n)` = smallest `s` with `P(Binomial(n, α) ≥ s) < level`,
> with `α = 0.01` and `level = 0.01`.

`α = 0.01` is not a free parameter: it is the per-cell false-positive
rate implied by the binarization threshold every job in this repo uses
(`null_threshold(..., q=99.0)` in `jobs/run_pci.py` and
`jobs/run_anesthesia.py`), so under "no evoked response" each cell of B
fires with probability 0.01 by construction. `level = 0.01` is the
matrix-level false-positive rate of the gate itself.

| matrix | n | `s_crit` | `p_min` |
|---|---|---|---|
| 6×64 (pythia-70m, common grid) | 384 | 10 | 0.0260 |
| 24×64 (pythia-410m/1.4b, all anesthesia) | 1536 | 26 | 0.0169 |
| 32×64 (pythia-2.8b) | 2048 | 33 | 0.0161 |

The gate is sized on the matrix *actually scored*, so `common_grid_pci`
(6×64) and the pre-divergence window get their own, smaller, gates.

**Why this threshold also fixes the arithmetic.** Measured on 24×64
matrices with active cells placed at random, raw PCI = 3.17 at 1 active
cell, 2.24 at 2, 1.40 at 5, 1.13 at 15, and only settles at ≈1.0 for
≥20–30 cells. The statistical gate (26) and the numerical
stability point (~20–30) coincide, so one constant serves both purposes.

`shuffle_pci` (PCI_ss) is **not** gated by default: its surrogate shares
`n` and `p` with the numerator exactly, so it stays bounded near 1 at any
sparsity and there is no blow-up to guard. `p_min=None` opts it in as a
sensitivity check.

## Does the blow-up actually occur in the stored runs?

**Only in pythia-70m.** Minimum active-cell counts per run:

| run / label | min active cells | mean p | mean raw PCI of *gated* trials | max |
|---|---|---|---|---|
| phase1 / pythia-70m (n=384) | **3** | 0.026 | **1.151** | **1.873** |
| phase1 / pythia-410m | 12 | 0.026 | 0.500 | 0.747 |
| phase1 / pythia-1.4b | 14 | 0.035 | 0.483 | 0.712 |
| phase1 / pythia-2.8b | 19 | 0.048 | 0.380 | 0.601 |
| phase1 / random-init-410m | 14 | **0.062** | 0.466 | 0.764 |
| anes / all 8 conditions | 10–14 | 0.025–0.048 | 0.42–0.54 | 0.86 |

For every 24/32-layer matrix the sub-gate trials score *below* the run
mean — no inflation. Only the 6×64 pythia-70m matrices reach the
pathological regime, and there they average 1.15 and peak at 1.87. This
is the mechanical explanation of the anomalous headline `raw PCI = 1.087`
for the smallest model (already flagged in `phase1_analysis.md` as
finite-size bias on near-noise content; the guard localizes it precisely).

## Gate trigger rates

| run / label | trials gated (PCI) | prompts with ≥1 gated | prompts fully gated | common-grid gated | pre-divergence gated |
|---|---|---|---|---|---|
| pythia-70m | 284/400 (71.0%) | 20/20 | 4 | 71.0% | 4.8% |
| pythia-410m | 128/400 (32.0%) | 17/20 | 0 | 57.2% | 7.0% |
| pythia-1.4b | 115/400 (28.7%) | 17/20 | 1 | 45.0% | 8.2% |
| pythia-2.8b | 97/400 (24.2%) | 14/20 | 0 | 40.2% | 10.5% |
| random-init-410m | 39/400 (**9.8%**) | 9/20 | 0 | 22.2% | 2.0% |
| anes baseline | 61/200 (30.5%) | 12/20 | 0 | 56.5% | 6.0% |
| anes dropout p=0.1 / 0.3 / 0.5 / 0.7 | 22.0 / 53.5 / 48.5 / 51.0% | 12 / 16 / 19 / 16 | 0 / 7 / 4 / 4 | 54.0–71.0% | 8.0 / 24.5 / 26.0 / 6.0% |
| anes amnesia w=32 / 8 / 2 | 46.5 / 33.0 / 57.0% | 18 / 17 / 18 | 1 / 0 / 2 | 55.5–76.0% | 2.5 / 0.0 / 28.0% |

Per-prompt trigger fractions are in `results/pci_floor_guard.json`
(`gate_fired.pci.per_prompt_frac`, indexed by the npz `prompt_ids`).

## Impact on reported numbers

Two aggregation variants (mean over trials per prompt → 95% bootstrap CI
over prompts, seed 0, identical to `scripts/analyze_phase1.py`):

* **`gated_zero`** — shipped default: gated trials scored 0.0.
* **`gated_nan`** — strict Casali reading: gated trials *excluded* from
  the trial mean, gate-pass rate reported alongside.

Ungated columns reproduce `results/phase1_robust_summary.json` exactly
(parity confirmed), so the differences below are entirely the guard.

### Phase 1 — raw PCI / PCI_cg / PCI_ss

| model | raw ungated | raw gated_zero | raw gated_nan | cg ungated | cg gated_zero | cg gated_nan | ss ungated | ss gated_nan |
|---|---|---|---|---|---|---|---|---|
| pythia-70m | 1.087 | 0.269 | 0.911 | 1.087 | 0.269 | 0.911 | 0.791 | 0.772 |
| pythia-410m | 0.554 | 0.394 | 0.581 | 1.267 | 0.474 | 1.108 | 0.536 | 0.570 |
| pythia-1.4b | 0.509 | 0.371 | 0.514 | 1.212 | 0.619 | 1.120 | 0.494 | 0.505 |
| pythia-2.8b | 0.430 | 0.338 | 0.449 | 1.199 | 0.660 | 1.126 | 0.426 | 0.449 |
| random-init-410m | 0.517 | 0.471 | 0.514 | 1.093 | 0.803 | 1.044 | 0.507 | 0.506 |

### Anesthesia — PCI_ss (headline) and raw PCI

| condition | ss ungated | ss gated_nan | raw ungated | raw gated_zero | raw gated_nan |
|---|---|---|---|---|---|
| baseline | 0.557 | 0.589 | 0.575 | 0.421 | 0.601 |
| dropout p=0.1 | 0.555 | 0.582 | 0.572 | 0.463 | 0.594 |
| dropout p=0.3 | 0.448 | 0.485 | 0.474 | 0.238 | 0.494 |
| dropout p=0.5 | 0.466 | 0.518 | 0.490 | 0.271 | 0.528 |
| dropout p=0.7 | 0.414 | 0.401 | 0.439 | 0.199 | 0.408 |
| amnesia w=32 | 0.519 | 0.539 | 0.544 | 0.304 | 0.550 |
| amnesia w=8 | 0.488 | 0.488 | 0.508 | 0.331 | 0.500 |
| amnesia w=2 | 0.390 | 0.394 | 0.418 | 0.177 | 0.402 |

(Anesthesia ungated values sit ~0.01–0.02 above `anesthesia_analysis.md`;
that gap predates the guard — float16 storage of the deltas plus a
different per-trial shuffle seed than the in-job scoring used.)

## Verdicts

**P2 (random-init floors the index) — unaffected, and never was at
risk.** The feared mechanism requires the control to be the sparsest
condition; it is the *densest* (extent 0.062, 2.4× trained-410m, lowest
gate rate at 9.8%). Under `gated_nan` the P2 contrast is preserved:
trained-410m 0.581 [0.549, 0.610] vs random 0.514 [0.488, 0.536] on raw
PCI, and PCI_ss is untouched (0.570 vs 0.506). The published conclusion —
random-init is *not* floored in normalized complexity — stands.

**One material change: the P2 common-grid claim weakens.** Under
`gated_nan`, PCI_cg for trained-410m is 1.108 [1.055, 1.160] vs
random-init 1.044 [1.002, 1.085] — CIs now **overlap**, where the
published numbers (1.267 [1.208, 1.328] vs 1.093 [1.040, 1.146]) were
disjoint. The 6×64 grid keeps only a quarter of the cells, so it gates
22–57% of trials and loses power. "Training adds between-depth
differentiation" survives as a point-estimate ordering but no longer as a
CI-disjoint result.

**P1 (scale ladder) — unaffected.** `gated_nan` PCI_ss: 0.772 → 0.570 →
0.505 → 0.449, the same monotone decrease across the trained ladder as
published (0.791 → 0.536 → 0.494 → 0.426).

**P3 (anesthesia dose-response) — unaffected under `gated_nan`.**
Dropout 0.589 → 0.582 → 0.485 → 0.518 → 0.401; amnesia 0.589 → 0.539 →
0.488 → 0.394. Same shape, same verdict.

**pythia-70m's `raw PCI = 1.087` is now attributable.** 71% of its trials
fail the gate and those trials average PCI 1.15 (max 1.87). Excluding
them gives 0.911 [0.837, 0.986] — below 1 and consistent with the rest of
the ladder. The report's "70m is mostly floor, not signal" reading is
confirmed with a mechanism.

## Two cautions on the default

1. **Flooring at 0.0 re-couples extent and complexity.** A condition with
   lower `p` floors more often and therefore gets a lower mean PCI *by
   construction* — the exact confound the extent/complexity dissociation
   exists to avoid. Under `gated_zero` this **inverts P2** (random-init
   0.471 > trained-410m 0.394 on raw PCI; 0.803 > 0.474 on PCI_cg, purely
   because random-init is denser) and roughly doubles the apparent
   anesthesia dose-response (baseline 0.421 → w=2 0.177, −58%, versus the
   honest −33%). The `undefined=0.0` default is kept for API safety (NaN
   would silently delete whole prompts from non-NaN-aware aggregations),
   but **any group-level analysis should use `undefined=float("nan")`
   with NaN-aware averaging and report the gate-pass rate alongside**,
   which is what Casali et al. actually do.

2. **The binomial null is anticonservative.** It assumes independent
   cells; B's cells are strongly correlated across adjacent layers and
   offsets. Measured on the stored sham nulls, the suprathreshold-cell
   count is over-dispersed by 4–7×:

   | model | sham mean | sham sd | sham q99 | binomial sd | `s_crit` |
   |---|---|---|---|---|---|
   | pythia-70m (n=384) | 4.5 | 8.3 | 38 | 1.9 | 10 |
   | pythia-410m (n=1536) | 16.9 | 16.2 | 69 | 3.9 | 26 |
   | pythia-1.4b (n=1536) | 17.4 | 19.4 | 88 | 3.9 | 26 |
   | pythia-2.8b (n=2048) | 24.8 | 30.5 | 138 | 4.5 | 33 |
   | random-init-410m (n=1536) | 17.9 | 28.5 | 127 | 4.5 | 26 |

   So this is a **floor guard, not a calibrated significance test**. A
   correlation-aware version would use the empirical sham quantile
   (69–138 cells) and would reject the large majority of trials in every
   condition of the current protocol — i.e. the protocol's evoked
   responses are only marginally above their own sham null. That is a
   separate and larger soundness question; logging it here rather than
   acting on it.

## Reproduce

```
python3 scripts/analyze_pci_floor_guard.py        # 12-way multiprocessing
```
→ `results/pci_floor_guard.json` (per-run gate rates, per-prompt trigger
fractions, all three aggregation variants, sham calibration).
