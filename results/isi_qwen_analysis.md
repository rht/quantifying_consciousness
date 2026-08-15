# P5: base vs instruct ignition — Qwen2.5-7B pair

Run `isi-qwen-1`: 20 prompts x 16 k in [0.01, 8] x 20 trials, T=64, bf16, l4x1, cov-matched directions, pulse layer 11/28 (0.4 depth), distal region l>=15, tau>8. Instruct prompts wrapped with `tokenizer.apply_chat_template` (user turn + generation prompt); pulse site = last templated prompt token. Base uses raw prompts. Null threshold per model from its own k=0.01 sham rows (99th pct).

## Mechanistic E(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen2.5-7B | 1.6 [1.03, 2.39] | 38.5 [16.1, 59.1] | 1 | 41 [20.6, 61.7] |
| Qwen2.5-7B-Instruct | 0.844 [0.664, 1.34] | 1.03 [0.426, 3.99] | 0.426 | 19.1 [5.55, 31] |

Paired bootstrap (instruct - base, 500/500 resamples): dISI = -0.743 [-1.56, -0.0603]; k_mid ratio = 0.0291 [0.00796, 0.16]; damp = -0.502 [-0.648, 0.0319].

## Behavioral E_beh(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen2.5-7B | 0.968 [0.71, 1.57] | 6.85 [1.74, 10.4] | 1 | 37.4 [18, 48] |
| Qwen2.5-7B-Instruct | 1.08 [0.829, 1.69] | 0.511 [0.309, 0.898] | 0.893 | 18.7 [8.41, 29.8] |

Paired bootstrap (instruct - base, 500/500 resamples): dISI = 0.118 [-0.489, 0.754]; k_mid ratio = 0.0838 [0.0389, 0.294]; damp = -0.0745 [-0.224, 0.283].

## Verdict

**P5 supported: instruct tuning shifts the ignition threshold sharply
downward — the RLHF'd model ignites far easier.** The paired prompt
bootstrap puts the instruct/base threshold ratio at **0.029 [0.008, 0.16]**
(mechanistic E) and **0.084 [0.039, 0.294]** (behavioral E_beh); both CIs
exclude 1 by an order of magnitude. In k units: instruct ignites at
k_mid ≈ 0.5–1.0 × residual norm, while the base model's behavioral midpoint
sits at k ≈ 6.9 and its mechanistic broadcast has barely begun at the grid
edge (E = 0.09 at k = 8, still rising).

Secondary observations:

- **Amplitude.** Within the sampled grid the instruct model's mechanistic
  broadcast reaches E ≈ 0.38 vs 0.09 for base at k = 8 (~4x). The fitted
  damp CI ([-0.65, 0.03]) is not meaningful because the base amp is pinned
  at the bound by censoring (see caveats).
- **Sharpness (ISI proper) does not clearly differ.** Behavioral dISI =
  0.12 [-0.49, 0.75] (null); mechanistic dISI = -0.74 [-1.56, -0.06] is
  nominally lower for instruct but inherits the base fit's censoring bias.
  The pair differs in *where* ignition happens, not measurably in *how
  abruptly*.
- **Both models still ignite sigmoidally**, not linearly: delta_AIC is
  positive in all four fits (19–41), consistent with P4 at 7B scale.
- **A GNW-flavored dissociation.** At sham-level pulses (k = 0.01) the base
  model already flips 39% of continuation tokens (near-tie decoding) yet
  resists global broadcast to far beyond k = 8; the instruct model is
  locally stable at sub-threshold (E_beh baseline 0.12) but commits to
  global, self-amplifying divergence at ~13x lower magnitude. Instruct
  tuning appears to trade token-level lability for a hair-trigger global
  workspace — plausibly the signature of RLHF sharpening a low-dimensional
  behavioral policy direction that small pushes can flip wholesale.
- **Versus the Pythia ladder (isi-full-1):** trained pythia-1.4b/2.8b sit at
  k_mid ≈ 1.9–2.0 with ISI ≈ 3.3–3.6. Qwen2.5-7B-Instruct ignites at half
  that threshold with a shallower slope; base Qwen2.5-7B is by far the most
  ignition-resistant trained model measured so far.

Caveats: (1) the base model's mechanistic E(k) is **right-censored** — its
midpoint lies beyond the sampled grid (fit k_mid 38.5 with amp pinned at
1.0), so its point estimates of k_mid/ISI/amp are unreliable; the
threshold *ordering* is unaffected (the instruct upper CI, 4.0, is far
below where base has visibly begun to rise), but a follow-up run extending
the grid to k ≈ 64 for the base model would pin its true midpoint. (2) The
instruct prompts include the ChatML system/header tokens by design
(deployment-matched, per PLAN section 9); pulse site is the last templated
prompt token. (3) One model pair, one prompt battery (n = 20), pulse layer
fixed at 0.4 depth.
