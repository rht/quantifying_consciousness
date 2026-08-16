# P5: base vs instruct ignition — Granite-4.1-8B pair

Run `isi-granite-1`: 20 prompts x 16 k in [0.01, 32] x 20 trials, T=64, bf16, l4x1, cov-matched directions, pulse layer 16/40 (0.4 depth), distal region l>=20, tau>8. Instruct prompts wrapped with `tokenizer.apply_chat_template` (user turn + generation prompt); pulse site = last templated prompt token. Base uses raw prompts. Null threshold per model from its own k=0.01 sham rows (99th pct).

## Mechanistic E(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| granite-4.1-8b-base | 1.6 [1.18, 3.66] | 3.68 [2.21, 6.72] | 0.13 | 52.6 [23.1, 67.3] |
| granite-4.1-8b | 1.12 [0.877, 1.55] | 0.644 [0.409, 1.11] | 0.315 | 25.6 [9.98, 39.2] |

Paired bootstrap (instruct - base, 500/500 resamples): dISI = -0.663 [-2.46, 0.198]; k_mid ratio = 0.18 [0.0756, 0.358]; damp = 0.184 [0.122, 0.237].

## Behavioral E_beh(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| granite-4.1-8b-base | 1.75 [1.21, 3.1] | 2.32 [1.6, 3.21] | 0.759 | 46.7 [26.4, 61.5] |
| granite-4.1-8b | 1.39 [1.05, 2.15] | 0.641 [0.449, 1.03] | 0.889 | 39.3 [17.8, 62] |

Paired bootstrap (instruct - base, 500/500 resamples): dISI = -0.4 [-1.62, 0.543]; k_mid ratio = 0.281 [0.155, 0.52]; damp = 0.133 [0.018, 0.239].

## Verdict

**The Qwen P5 finding replicates on a 2026-era pair: instruct tuning
shifts the ignition threshold down, here by ~4-6x.** The paired prompt
bootstrap puts the instruct/base threshold ratio at **0.18 [0.076, 0.36]**
(mechanistic E) and **0.28 [0.155, 0.52]** (behavioral E_beh); both CIs
exclude 1. In k units: instruct ignites at k_mid ~ 0.64 x residual norm on
both readouts, base at 3.7 (mechanistic) / 2.3 (behavioral). Unlike the
Qwen run, the base fit is **not right-censored** — the extended grid
(k_max 32 vs 8) brackets both sigmoids fully, so the ratio is a clean
interior estimate rather than a bound.

Secondary observations:

- **Sharpness again does not differ.** dISI = -0.66 [-2.46, 0.20]
  (mechanistic) and -0.40 [-1.62, 0.54] (behavioral), both null —
  same as Qwen: post-training moves *where* ignition happens, not *how
  abruptly*.
- **Amplitude is genuinely higher for instruct here.** damp = +0.18
  [0.12, 0.24] (mechanistic): the instruct model's late-and-distal
  broadcast saturates at E ~ 0.32 vs 0.13 for base, and this time the
  contrast is uncensored. Post-training both lowers the gate and widens
  what passes through it.
- **The token-lability dissociation replicates in direction.** At sham
  pulses the base model flips 22% of continuation tokens vs 11% for
  instruct, yet the base workspace ignites only at ~4x higher magnitude —
  base is locally labile but globally resistant; instruct locally stable
  but with a hair-trigger workspace (weaker than Qwen's 39% vs 12%).
- **Effect size is family-dependent.** Qwen2.5's ratio was 0.03-0.08
  (order of magnitude+); Granite 4.1's is 0.18-0.28. The direction is now
  supported in two architecture families and two training eras (2024
  RLHF-era Qwen; 2026 Granite), but the magnitude of the threshold shift
  is not a universal constant.
- **Both models ignite sigmoidally** (delta_AIC +26 to +53, all four
  fits), extending P4 to a 2026 dense 8B architecture with
  residual/embedding multipliers (pulse calibration to measured median
  residual norm ~ 23 handled this transparently).

Caveats: (1) one prompt battery (n=20), pulse layer fixed at 0.4 depth;
(2) grid differs from the Qwen run at the top end (k_max 32 vs 8) — this
removes censoring but means the two pairs' point estimates come from
slightly different grids; ratio comparisons are within-pair, so
unaffected; (3) Granite base's mechanistic amplitude (0.13) is low — its
"full ignition" broadcasts to ~13% of the distal region, so the base
threshold estimate describes a smaller-amplitude transition.
