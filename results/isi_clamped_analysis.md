# Clamped ISI: ignition with the token-cascade route severed

Run `isi-clamped-qwen-1`: identical config/directions to `isi-qwen-1` (20 prompts x 16 k in [0.01, 8] x 20 trials, T=64, bf16, l4x1, cov-matched directions, seeds shared) but run under the KV-clamp: every generation step teacher-forces the clean token stream, so the pulse propagates only through internal KV state. E: binarized-delta extent in the late-and-distal region (threshold from clamped k=0.01 sham rows). E_vbeh: fraction of steps whose own argmax differs from clean under identical context. kl_late: mean next-token KL over tau>8 (max-normalized for fitting).

## Clamped mechanistic E(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen2.5-7B | 1.71 [1.35, 2.21] | 0.618 [0.469, 0.83] | 0.725 | 90.8 [64.4, 99.3] |
| Qwen2.5-7B-Instruct | 2.52 [2.31, 2.81] | 0.2 [0.171, 0.229] | 0.91 | 126 [104, 135] |

## Clamped virtual-behavioral E_vbeh(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen2.5-7B | 1.06 [0.715, 1.56] | 59.1 [52.6, 59.1] | 0.443 | 25.1 [12.7, 38.5] |
| Qwen2.5-7B-Instruct | 1.43 [1.14, 1.86] | 0.578 [0.426, 0.758] | 0.0556 | 31 [18.4, 41.2] |

## Clamped KL broadcast kl_late(k), normalized

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen2.5-7B | 18.1 [8.91, 1e+03] | 6.24 [5.14, 7.75] | 1 | 124 [28.1, 133] |
| Qwen2.5-7B-Instruct | 1.05 [0.741, 2.21] | 1.41 [0.71, 2.67] | 1 | 27.3 [8.07, 34.6] |

## Paired comparisons (joint prompt bootstrap)

| comparison | k_mid ratio | dISI | damp |
|---|---|---|---|
| instruct/base, clamped E | 0.323 [0.242, 0.422] (n_ok=500) | 0.798 [0.239, 1.33] (n_ok=500) | 0.182 [0.129, 0.235] (n_ok=500) |
| instruct/base, clamped E_vbeh | 0.00984 [0.00726, 0.0133] (n_ok=500) | 0.393 [-0.265, 0.976] (n_ok=500) | -0.446 [-0.949, -0.164] (n_ok=500) |
| instruct/base, unclamped E (ref) | 0.0291 [0.00796, 0.16] (n_ok=500) | -0.743 [-1.56, -0.0603] (n_ok=500) | -0.502 [-0.648, 0.0319] (n_ok=500) |
| clamped/unclamped, base E | 0.0164 [0.00856, 0.0438] (n_ok=500) | 0.115 [-0.774, 0.848] (n_ok=500) | -0.216 [-0.324, 0.394] (n_ok=500) |
| clamped/unclamped, instruct E | 0.182 [0.05, 0.466] (n_ok=500) | 1.66 [1.19, 1.98] (n_ok=500) | 0.469 [0.298, 0.573] (n_ok=500) |

## Trial-level bimodality (Hartigan dip + GMM delta-BIC; results/bimodality_*.json)

The GNW ignition signature is single-trial all-or-none behavior at
near-threshold doses, not a sigmoidal trial average (a linear system seen
through a per-cell threshold with heterogeneous gains also averages to a
sigmoid). Per-trial E distributions at each dose, pooled over prompts
(n=400) and per prompt (n=20):

- **Unclamped instruct E, at its midpoint (k = 0.55-1.35):** strongly
  bimodal — pooled dip p < 1e-4, GMM modes at E ~ 0.03 vs ~ 0.34 (~amp),
  68-70% of prompts individually significant. Unimodal at both dose
  extremes (dip p = 0.96-0.98).
- **Clamped instruct E, at its midpoint (k = 0.145-0.35):** the
  bimodality DISAPPEARS — dip p = 0.19-0.46, per-prompt significant
  fraction <= 0.5, GMM modes poorly separated. The internal transition is
  steep (Hill 2.5) but graded trial-by-trial.
- **Clamped base E, at its midpoint (k = 0.55-2.1):** bimodal — dip
  p <= 0.013 pooled, 65-90% of prompts individually significant, widely
  separated modes (e.g. 0.28 vs 0.91 at k = 0.55). The base model's
  *internal* transition is closer to all-or-none than the instruct
  model's.
- Low-k "bimodality" in several tables (dip p ~ 0 with both GMM modes
  < 0.07) is zero-inflation at the binarization threshold, not ignition;
  only mid-dose bimodality with separated modes counts.

## Verdict

**1. Ignition-shaped dose-response survives severing the token-cascade
route.** Under the KV-clamp both models keep a sigmoidal E(k) in log-dose
(delta_AIC 91 and 126; Hill 1.7 and 2.5) with in-grid midpoints. The
nonlinearity of the mean curve is not an artifact of autoregressive
divergence. (Standing caveat from the soundness review: a sigmoidal
*mean* curve alone cannot rule out threshold-plus-heterogeneity; the
trial-level tests below are the sharper instrument.)

**2. P5 survives clamping in direction, but the magnitude was inflated
~10x by the cascade.** The instruct/base ignition-threshold ratio is
**0.32 [0.24, 0.42]** clamped vs 0.029 [0.008, 0.16] unclamped: the
genuinely internal effect of instruct tuning is a ~3x threshold
reduction (CI excludes 1 decisively), not the ~30x the unclamped run
suggested. Under clamp instruct is also *sharper* (dISI +0.80
[+0.24, +1.33]) and broadcasts wider (damp +0.18 [+0.13, +0.23]) — the
unclamped run had the sharpness sign reversed because the base fit was
right-censored.

**3. The base model's apparent ignition resistance was largely a null
artifact.** Unclamped, base E(k) had not reached midpoint by k = 8
(fitted k_mid ~ 38): at sham dose the base model already flips 39% of
continuation tokens (near-tie greedy decoding), so its cascade-
contaminated sham null inflated the binarization threshold and
suppressed E. Clamped, its sham null is clean and its midpoint lands
on-grid at k_mid = 0.62 [0.47, 0.83], amp 0.73.

**4. Trial-level all-or-none dissociates by model — and the unclamped
bimodality was cascade-driven.** Clamped, the *base* model shows the
Dehaene-style all-or-none signature at its midpoint (bimodal, 65-90% of
prompts); the *instruct* model transitions gradedly despite its steeper
mean curve. The instruct model's unclamped trial-level bimodality was
inherited from the argmax avalanche, not from internal workspace
dynamics. Sharper-on-average is not all-or-none-per-trial; the two
models achieve "ignition" differently.

**5. Behavioral broadcast is almost entirely self-feeding.** With the
cascade severed, a pulse at k = 8 flips only ~5.6% of the instruct
model's would-be tokens (E_vbeh amp 0.056) vs ~89-98% divergence
unclamped: **>= 90% of the behavioral "broadcast" measured unclamped is
the model reading its own outputs**, not persistent internal influence.
The internal influence is real but graded and mostly sub-argmax: next-
token KL rises smoothly ~17x over baseline by k = 8 (absolute scale
~ 0.03 nats).

Caveats: (1) clamped-vs-unclamped k_mid ratios (rows 4-5 of the paired
table) compare conditions binarized against *different* sham nulls
(each condition's own theta, the internally consistent Casali choice);
within-condition base-vs-instruct comparisons are unaffected. (2) The
base E_vbeh fit is right-censored (k_mid 59 extrapolated), so the
clamped E_vbeh threshold ratio (0.0098) is unreliable — use the E row.
(3) Base kl_late fit is driven by a jump at the grid edge (ISI 18 with
a degenerate upper CI); treat as censored. (4) One model pair, one
prompt battery, pulse layer fixed at 0.4 depth. (5) Pooled dip tests can
reflect prompt heterogeneity; the per-prompt significant fractions are
the guard, and they agree with the pooled calls in every case above.
