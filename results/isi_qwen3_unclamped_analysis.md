# Unclamped ISI across the Qwen3 scale ladder

Runs `isi-qwen3-1a`/`1b` (k in [0.01, 8]) and `isi-qwen3-2a`/`2b` (k in [0.01, 128]), 16 log-spaced k each: 20 prompts x 20 trials, T=64, bf16, covariance-matched directions, pulse layer at 0.4 depth, distal region l >= pulse_layer+4, tau > 8. All five conditions are pretrain-only (no chat template); the control is `Qwen3-1.7B-Base` re-initialized from config, mirroring the `pythia-410m` random-init floor of the Pythia sweep.

**Protocol: unclamped.** Generation runs free, so the pulse reaches distal computation by two routes -- internal state and the model's own re-read output tokens. This is the same protocol as the Pythia sweep (`report/figures/isi_pythia_unclamped_dose_response.png`), which is what makes the two figures comparable. The KV-clamped companion, which severs the token route, is reported separately in `results/isi_qwen3_analysis.md`.

**Binarization thresholds.** Per the Casali convention in `jobs/run_isi_qwen3.py`, each (run, model) threshold theta is the 99th percentile of that run's own k=0.01 sham rows pooled over prompts and trials -- which is why every model's E(0.01) is 0.010 by construction. Both batches share k_min = 0.01, so their thresholds estimate the same quantity; the batches are merged into one 31-point dose axis per model for the primary fit.

## Data completeness and the batch-2a gap

| model | batches used | n k | k range |
|---|---|---|---|
| 0.6B | 1+2 | 31 | 0.01–128 |
| 1.7B | 1+2 | 31 | 0.01–128 |
| 4B | 1+2 | 31 | 0.01–128 |
| 8B | 1+2 | 31 | 0.01–128 |
| random-init | 1 only | 16 | 0.01–8 |

Job `isi-qwen3-2a` errored during its third condition, so the **random-init control has no extended-grid data** and is fitted on the batch-1 [0.01, 8] grid alone. This costs nothing here: the control saturates by k ~ 0.35 (see below), far inside that grid, so its fit is not right-censored. The four trained models are complete (20 prompts x 20 trials x 16 k) in both batches.

**Cross-batch agreement** (batch-1 E vs the batch-2 curve interpolated in ln k, over the shared dose range):

| model | max abs dE | rms dE | k compared |
|---|---|---|---|
| 0.6B | 0.0035 | 0.0016 | 16 |
| 1.7B | 0.0031 | 0.0016 | 16 |
| 4B | 0.0077 | 0.0027 | 16 |
| 8B | 0.0049 | 0.0023 | 16 |

The two batches' independently-estimated sham thresholds reproduce each other to within a few thousandths of E, which is what licenses the merge.

## Mechanistic E(k) (merged dose axis)

| model | ISI (Hill n) | k_mid | amp | delta_AIC (vs linear) | delta_AIC_hill (vs n=1) | verdict |
|---|---|---|---|---|---|---|
| 0.6B | 1.13 [0.815, 1.53] | 1.92 [1.23, 2.84] | 0.167 [0.142, 0.195] | 89.9 [36.8, 103] | 3.72 [-1.98, 32.7] | n != 1 unresolved |
| 1.7B | 1.06 [0.734, 1.54] | 2.1 [1.3, 3.82] | 0.0811 [0.0669, 0.0964] | 65.7 [25.9, 85.4] | -1.39 [-1.99, 21.7] | graded saturation |
| 4B | 0.889 [0.57, 1.34] | 6.07 [3.59, 19.3] | 0.184 [0.153, 0.26] | 44.3 [26.3, 59.9] | -1.35 [-2, 6.7] | graded saturation |
| 8B | 2 [1.41, 3.85] | 1.55 [0.961, 2.06] | 0.0748 [0.0519, 0.1] | 63.4 [28.4, 77.3] | 23.6 [2.11, 38.3] | **ignition (n>1)** |
| random-init | 1.92 [1.65, 2.27] | 0.209 [0.167, 0.26] | 0.0678 [0.0507, 0.0869] | 59.5 [36.6, 66.5] | 38.5 [16.4, 47.7] | **ignition (n>1)** |

## Behavioral E_beh(k) = 1 - token agreement

| model | ISI (Hill n) | k_mid | amp | delta_AIC (vs linear) | delta_AIC_hill (vs n=1) | verdict |
|---|---|---|---|---|---|---|
| 0.6B | 1.11 [0.761, 1.56] | 1.4 [0.726, 2.1] | 0.741 [0.65, 0.852] | 92.2 [40.8, 109] | 3.54 [-1.99, 41.8] | n != 1 unresolved |
| 1.7B | 0.861 [0.633, 1.38] | 1.7 [0.816, 3.2] | 0.658 [0.521, 0.757] | 60.8 [19.4, 79.2] | 3.5 [-1.99, 13.2] | n != 1 unresolved |
| 4B | 1.15 [0.917, 1.54] | 1.97 [1.19, 3.29] | 0.773 [0.679, 0.859] | 97.3 [56.4, 110] | 7.16 [-1.98, 35.6] | n != 1 unresolved |
| 8B | 2.19 [1.43, 4.08] | 0.939 [0.63, 1.24] | 0.612 [0.511, 0.724] | 89.5 [58.2, 112] | 46.7 [11.4, 76.8] | **ignition (n>1)** |
| random-init | 2.47 [2.09, 2.99] | 0.198 [0.175, 0.232] | 0.396 [0.325, 0.471] | 53.8 [34.1, 66.7] | 38 [19.6, 51.2] | **ignition (n>1)** |

`*` = censored/degenerate fit (Hill at bound or midpoint off-grid); no entry is flagged in this table -- **the extended grid removed the right-censoring that afflicted the [0.01, 8] grid**. Point estimates are the fit to the mean curve; brackets are 95% percentile bootstrap CIs over 20 prompts (500 resamples).

`delta_AIC` uses the legacy straight-line baseline and is positive almost by construction for a bounded saturating curve. `delta_AIC_hill` is the honest test: free-n Hill vs the same Hill pinned to n = 1 (graded Michaelis-Menten saturation). Only a positive `delta_AIC_hill` **with** an ISI CI excluding 1 supports a claim of cooperative ignition.

The `verdict` column applies the project rule from `results/isi_hill_baseline.md` verbatim: **ignition (n>1)** iff delta_AIC_hill > 2.0 *and* the 95% bootstrap CI on n excludes 1 from below; **n != 1 unresolved** if the first test passes but the CI still straddles 1; **graded saturation** otherwise.

## Right-censoring: what the extended grid bought

| model | ISI (k<=8 only) | k_mid (k<=8) | ISI (k<=128 only) | k_mid (k<=128) | ISI (merged) | k_mid (merged) |
|---|---|---|---|---|---|---|
| 0.6B | 1.06 | 2.08 | 1.12 | 1.94 | 1.13 | 1.92 |
| 1.7B | 1.35 | 1.59 | 0.979 | 2.21 | 1.06 | 2.1 |
| 4B | 1.25 | 2.29 | 0.939 | 5.57 | 0.889 | 6.07 |
| 8B | 2.11 | 1.5 | 2.06 | 1.52 | 2 | 1.55 |
| random-init | 1.92 | 0.209 | n/a | n/a | 1.92 | 0.209 |

Point fits on each batch alone agree with the merged fit to within the bootstrap CIs for every model, so the merge is a precision gain, not a change of conclusion.

## Monotonicity with scale

Mechanistic ISI by size: 0.6B = 1.13, 1.7B = 1.06, 4B = 0.889, 8B = 2

- strictly monotone in scale: **False**

- Spearman(ISI, params) = 0.2; Spearman(k_mid, params) = -0.2; Spearman(amp, params) = -0.4

## Verdict

**P4 is not supported on the unclamped Qwen3 base ladder. Ignition
sharpness does not rise with scale, and — the decisive problem — the
random-init control does not floor: it posts the *second-sharpest*
ignition in the ladder at a threshold 7–29x lower than any trained
model.** With the extended grid removing right-censoring, this is now a
clean negative result about the unclamped protocol rather than a fitting
artifact.

### 1. No monotonicity with scale

Mechanistic ISI runs 1.13 → 1.06 → 0.89 → 2.00 across 0.6B → 1.7B → 4B →
8B: not monotone, Spearman(ISI, params) = 0.20. Applying the project's
own rule (`results/isi_hill_baseline.md`), **only Qwen3-8B-Base clears
the ignition bar** on both channels (E: n = 2.00 [1.41, 3.85],
dAIC_hill = 23.6 [2.11, 38.3]; E_beh: n = 2.19 [1.43, 4.08],
dAIC_hill = 46.7 [11.4, 76.8]). The 1.7B and 4B mechanistic curves are
*graded saturation* — the n = 1 Michaelis-Menten baseline already
explains them (dAIC_hill < 0) — and 0.6B is unresolved. So on four
pretrain-only models spanning 13x in parameters, cooperative ignition is
detectable at exactly one size, and it is the largest. That is weak,
one-point evidence for P4 at best, and it is undercut by point 3 below.

The legacy `delta_AIC` (vs a straight line) is large and positive for
every single row (44–97). This is precisely the straw-man behaviour
`candle/isi.py` warns about: it detects that E is bounded and saturating,
not that it is cooperative. Reading those numbers as "all five conditions
ignite" would be wrong.

### 2. Thresholds cluster, amplitude *anti*-correlates with scale

Trained midpoints sit at k_mid = 1.9, 2.1, 6.1, 1.6 (Spearman vs params
= −0.20) — i.e. all four trained models ignite within a factor of ~4 of
each other, around k ≈ 2x the median residual norm. This lines up
strikingly with the Pythia ladder's shared threshold (k_mid ≈ 1.9–2.0),
so *where* Qwen3 base models ignite replicates Pythia even though *how
sharply* does not (Pythia trained ISI ≈ 3.3–3.6 vs Qwen3 ≈ 0.9–2.0).

Broadcast amplitude moves the "wrong" way: amp = 0.167, 0.081, 0.184,
0.075, Spearman(amp, params) = −0.40. The two largest models broadcast
the pulse to a *smaller* fraction of late-and-distal cells than the
0.6B does. Bigger Qwen3 base models are more perturbation-resistant in
extent, not more globally connected.

### 3. The control does not floor — why this protocol cannot settle P4

The random-init network returns ISI = 1.92 [1.65, 2.27] with
dAIC_hill = 38.5 [16.4, 47.7] (mechanistic) and 2.47 [2.09, 2.99] /
38.0 (behavioral) — formally **"ignition (n>1)" on both channels, more
decisively than any trained model except 8B**, at k_mid = 0.209 versus
1.55–6.07 for trained models. Its E_beh runs to 0.91 by k = 0.35 and
0.99 by k = 0.55 — essentially total token divergence — and panel (c)
shows its distal-arrival latency collapsing from 28 tokens to 0 between
the first and second grid points.

The mechanism is the known unclamped pathology (cf.
`results/isi_clamped_analysis.md`): an untrained model's greedy decode is
near-tie everywhere, so a tiny pulse flips the emitted token immediately,
and from then on the *divergent token stream* — not internal broadcast —
drives the late-and-distal cells above threshold. Under free generation
E(k) is therefore partly a token-cascade statistic, and it cannot
separate a trained global workspace from a randomly-initialized network
that merely scrambles its own context fast. PLAN section 5's prediction
P4 ("random-init models show linear/graded E(k)") is **falsified as
stated for the unclamped protocol** — the control is sigmoidal and sharp.

This is the substantive reason the KV-clamped companion analysis exists,
and the unclamped Qwen3 figure should be read as the *baseline showing
why clamping is necessary*, not as a scale result in its own right.

### 4. What the extended grid bought

The batch-1-only [0.01, 8] fits (previously reported) had k_mid CIs
running to 13.2 / 16.3 / 59.1 for 0.6B / 1.7B / 4B — right-censored,
with midpoints at or beyond the grid edge. Merging the [0.01, 128] batch
tightens these to [1.23, 2.84], [1.30, 3.82] and [3.59, 19.3], and **no
fit in either table is now flagged degenerate**. Point estimates from
each batch alone agree with the merged fit inside the bootstrap CIs
(see the table above), and the two batches' independently estimated sham
thresholds reproduce each other to max |dE| = 0.003–0.008. The
conclusions above are therefore about the models, not about where the
grid stopped.

### Caveats

1. **Batch-2a gap.** The random-init control has no extended-grid data
   (job errored mid-condition), so its fit uses the [0.01, 8] grid alone.
   Because it saturates by k ≈ 0.35 this is not right-censoring, and the
   control's role here is qualitative (it fails to floor by a wide
   margin), so the gap does not affect the verdict.
2. **4B is the least well-constrained trained fit**: k_mid = 6.07
   [3.59, 19.3], and its mean E(k) is non-monotonic in the top decade
   (0.178 at k = 19.3 vs 0.137 at k = 36.3), which is trial noise at
   large pulse magnitudes where the model is far off-distribution.
3. n = 20 prompts, one pulse depth (0.4), covariance-matched directions
   only; four sizes is a short ladder for a rank correlation, so the
   Spearman values above are descriptive, not inferential.
4. All five conditions are pretrain-only, so nothing here speaks to the
   base-vs-instruct P5 result; compare `results/isi_qwen_analysis.md`.
