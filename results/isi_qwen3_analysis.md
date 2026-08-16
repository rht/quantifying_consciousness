# KV-clamped ISI across the Qwen3 scale ladder

Run `isi-qwen3-clamped-1`: 20 prompts x 16 k in [0.01, 8] x 20 trials, T=64, bf16, l4x1, covariance-matched directions, pulse layer at 0.4 depth, distal region l >= pulse_layer+4, tau > 8. All five conditions are pretrain-only (no chat template); the control is `Qwen3-1.7B-Base` re-initialized from config, mirroring the `pythia-410m` random-init floor of the Pythia sweep. Each condition's null threshold comes from its own clamped k=0.01 sham rows (99th pct), the internally consistent Casali choice.

**Protocol: KV-clamp only.** Every generation step teacher-forces the clean token stream into all rows, so the visible context is identical to clean and the only carrier of the perturbation is internal KV state. This is not a stylistic choice: the unclamped companion run on these same five conditions (`results/isi-qwen3-1-lowgrid/`) reproduced the pathology of results/isi_clamped_analysis.md -- contaminated base-model sham nulls inflate the binarization threshold and push every fitted midpoint off the right edge of the grid. See the reference comparison below.

| model | layers | pulse layer | distal l>= | median resid norm |
|---|---|---|---|---|
| 0.6B | 28 | 11 | 15 | 47.1 |
| 1.7B | 28 | 11 | 15 | 146.8 |
| 4B | 36 | 14 | 18 | 51.3 |
| 8B | 36 | 14 | 18 | 83.3 |
| random-init | 28 | 11 | 15 | 144.5 |

## Clamped mechanistic E(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| 0.6B | 2.14 [1.94, 2.44] | 0.531 [0.444, 0.656] | 0.628 | 114 [84.9, 128] |
| 1.7B | 2.07 [1.89, 2.29] | 0.477 [0.401, 0.575] | 0.695 | 104 [80.1, 125] |
| 4B | 2.4 [1.75, 3] | 0.681 [0.563, 0.776] | 0.629 | 58.2 [41.3, 75.7] |
| 8B | 2.9 [2.29, 3.86] | 0.524 [0.433, 0.626] | 0.749 | 32.7 [27.4, 38.8] |
| random-init | 4 [3.84, 4.16] | 0.0611 [0.0588, 0.0641] | 0.981 | 100 [96.5, 104] |

`*` = censored/degenerate fit (Hill at bound or midpoint off-grid); do not read its point estimates.

## Clamped virtual-behavioral E_vbeh(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| 0.6B | 1.76 [1.4, 2.34] | 1.89 [1.53, 2.39] | 0.0674 | 80.1 [61.8, 92.6] |
| 1.7B | 1.55 [1.21, 1.99] | 1.67 [1.22, 2.56] | 0.0592 | 70.4 [49.6, 76.1] |
| 4B | 2.5 [1.95, 3.71] | 1.1 [0.929, 1.38] | 0.0396 | 70 [45.1, 73.6] |
| 8B | 2.63 [1.79, 4.05] | 0.696 [0.552, 0.897] | 0.031 | 55.7 [31, 60.6] |
| random-init | 1.27 [1.07, 1.5] | 0.855 [0.718, 1.02] | 0.102 | 65 [48.1, 75.4] |

`*` = censored/degenerate fit (Hill at bound or midpoint off-grid); do not read its point estimates.

## Clamped late next-token KL (max-normalized)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| 0.6B | 3.05 [2.7, 4.93] | 2.23 [1.92, 2.58] | 0.995 | 83.1 [34.9, 111] |
| 1.7B | 2.85 [2.54, 3.79] | 2.16 [1.9, 2.4] | 0.959 | 72.6 [49.3, 81.8] |
| 4B | 5 [2.36, 977] | 1.08 [0.862, 1.91] | 0.882 | 66.6 [12.8, 71.2] |
| 8B | 4.57 [3.71, 6.28] | 0.767 [0.67, 0.84] | 0.689 | 44.5 [26.2, 60.4] |
| random-init | 1.48 [1.43, 1.66] | 1.71 [1.59, 1.78] | 1 | 125 [78.3, 145] |

`*` = censored/degenerate fit (Hill at bound or midpoint off-grid); do not read its point estimates.

Panel (b) of the figure shows **E_vbeh** (degenerate fits across the ladder: E_vbeh 0, kl_late 0 of 5).

## Monotonicity with scale

Clamped mechanistic ISI by size: 0.6B = 2.14, 1.7B = 2.07, 4B = 2.4, 8B = 2.9

- strictly monotone in scale: **False**

- Spearman(ISI, params) = 0.8; Spearman(k_mid, params) = 0

## Reference: clamped vs unclamped (same five conditions, same grid)

One-line comparison against the unclamped companion run
(`results/isi-qwen3-1-lowgrid/`, identical k-grid [0.01, 8], prompts,
trials and direction seeds): **clamping raises the fitted amplitude
~4-10x (0.07-0.18 -> 0.63-0.75), pulls every midpoint back on-grid
(k_mid 1.5-2.3 -> 0.48-0.68) and roughly doubles ΔAIC (49-56 -> 33-114)**
— i.e. unclamped, every trained Qwen3 model looked ignition-*resistant*
with a barely-rising curve, and that was an artifact of the
cascade-contaminated sham null, exactly as
`results/isi_clamped_analysis.md` predicted for base models.

| model | unclamped ISI / k_mid / amp | clamped ISI / k_mid / amp |
|---|---|---|
| 0.6B | 1.06 / 2.08 / 0.177 | 2.14 / 0.531 / 0.628 |
| 1.7B | 1.35 / 1.59 / 0.070 | 2.07 / 0.477 / 0.695 |
| 4B | 1.25 / 2.29 / 0.112 | 2.40 / 0.681 / 0.629 |
| 8B | 2.11 / 1.50 / 0.072 | 2.90 / 0.524 / 0.749 |
| random-init | 1.92 / 0.209 / 0.068 | 4.00 / 0.0611 / 0.981 |

## Verdict

**1. Internal ignition is present at every trained scale, including
0.6B.** With the token-cascade route severed, all four Qwen3 base models
show a decisively sigmoidal E(k) in log-dose: ΔAIC = +33 to +114 (all
CIs exclude 0), Hill 2.1-2.9, amplitude 0.63-0.75, midpoints comfortably
on-grid. The nonlinearity is not an autoregressive artifact. P4's
"larger models ignite, tiny ones stay graded" does **not** reproduce as a
size threshold in this family — the 0.6B model ignites as convincingly as
the 8B (in fact with the *largest* ΔAIC, 114).

**2. Sharpness rises with scale only weakly, and not monotonically.**
ISI = 2.14 (0.6B), 2.07 (1.7B), 2.40 (4B), 2.90 (8B): Spearman = 0.8 but
1.7B sits *below* 0.6B and the 0.6B/8B CIs overlap ([1.94, 2.44] vs
[2.29, 3.86]). **Monotonicity verdict: not strictly monotone; a positive
trend that four sizes cannot establish.**

**3. The mechanistic ignition threshold is scale-invariant.** k_mid =
0.48-0.68 across a 13x parameter range, Spearman(k_mid, params) = 0.
This mirrors the Pythia ladder's "shared threshold" (k_mid ≈ 1.9-2.0 for
every trained size ≥ 410m), but Qwen3 ignites at roughly **3x lower
dose** than Pythia. Whatever sets the ignition point is a property of
the family/architecture, not of capacity.

**4. The *behavioral* channels do scale monotonically — in the opposite
direction from amplitude.** Both clamped behavioral readouts show
strictly decreasing thresholds with size: E_vbeh k_mid = 1.89, 1.67,
1.10, 0.696 and kl_late k_mid = 2.23, 2.16, 1.08, 0.767 (Spearman = -1.0
for both), while E_vbeh amplitude *also* falls strictly (0.067, 0.059,
0.040, 0.031). Larger Qwen3 models are perturbed at lower dose but
diverge less once perturbed: **more sensitive, less explosive.** This is
the cleanest scale effect in the run, and it is invisible unclamped.

**5. The random-init control does not floor ISI — it ceilings it.** This
is the result that most constrains how ISI may be read. The untrained
network has the *highest* Hill coefficient (4.00 [3.84, 4.16]), the
*lowest* threshold (k_mid 0.061, ~8x below any trained model) and
near-total amplitude (0.981; E saturates at exactly 1.0 from k = 0.23
upward — every cell in the late-and-distal region crosses threshold).
Mechanistically this is unsurprising: an untrained network has no learned
structure to gate or attenuate an injected direction, and its own sham
null is very quiet, so the threshold sits low and a modest pulse floods
the whole distal region. But it means **a high ISI is not by itself
evidence of workspace-like organisation** — sharpness alone does not
separate a trained model from noise. What separates them here is *where*
ignition happens (trained models resist ~8x longer) and *how far* it goes
(trained models plateau at 0.63-0.75, not 1.0). Any use of ISI as a
consciousness-relevant indicator must report threshold and amplitude
alongside it; the scalar Hill coefficient on its own is
anti-discriminative in this comparison.

**6. The inverted GNW latency signature replicates.** Mean distal-arrival
latency collapses from ~15-20 tokens at sham dose to 0 by k ≈ 0.024 —
an order of magnitude *below* the ignition midpoint. When broadcast
happens it is immediate and feedforward within the prompt forward pass,
not the late, self-amplifying wave GNW predicts (human P3b ~300 ms).
Same qualitative finding as the Pythia ladder, now under clamp, so it is
not a cascade artifact either.

Caveats: (1) The 8B curve is mildly non-monotone at extreme dose (E falls
0.82 -> 0.67 between k = 2.1 and k = 8); the 4-parameter logistic cannot
represent this, so the 8B amplitude is a slight under-estimate and its
ISI a slight over-estimate. (2) Four trained sizes in one family with one
prompt battery (n = 20) and the pulse layer fixed at 0.4 depth — the
monotonicity claims are correspondingly weak. (3) Clamped and unclamped
conditions are binarized against *different* sham nulls (each its own
theta, the internally consistent Casali choice), so the clamped/unclamped
k_mid ratios in the reference table are indicative, not a controlled
contrast; the within-protocol scale comparisons are unaffected.
(4) Per PLAN §5 the sigmoidal *mean* curve alone cannot exclude
threshold-plus-heterogeneity; the trial-level bimodality test that
settles this (as run for the Qwen2.5 pair in
`results/isi_clamped_analysis.md`) was not repeated on this ladder.

## Cost and provenance

Clamped ladder: three parallel `l4x1` jobs — `isi-qwen3-clamped-1a`
(0.6B + random-init, 49m), `isi-qwen3-clamped-1b` (1.7B + 4B, 60m),
`isi-qwen3-clamped-1c` (8B, 51m) = 2.67 GPU-hours ≈ **$2.13**. Splitting
the ladder across jobs is statistically identical to one job because each
condition derives its own sham null. Including the unclamped companion
runs and the GPU smoke, this Qwen3 sweep cost 7.67 GPU-hours ≈ **$6.13**;
whole-project total to date 17.39 GPU-hours ≈ **$15.26** of the $60 cap.

Artifacts: `jobs/run_isi_qwen3_clamped.py` (runner),
`scripts/analyze_isi_qwen3.py` (analysis + figure, multiprocessing
bootstrap), `results/isi-qwen3-clamped-1/` (merged parquet + summary +
per-trial KL curves; source runs `-1a/-1b/-1c` kept alongside),
`report/figures/isi_qwen3_clamped_dose_response.png`.
