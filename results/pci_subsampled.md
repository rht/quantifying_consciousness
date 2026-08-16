# PCI fixed-matrix-size control (soundness item #5)

Run `results/phase1-full-3`, regenerated 2026-08-16 13:29:24 by `scripts/analyze_pci_subsampled.py` (94s, 12 processes).

**Question.** P1 predicts PCI rises with model scale. But B is `L x T` with `L = n_layers` (6 for pythia-70m, 24 for 410m/1.4b, 32 for 2.8b), and normalized Lempel-Ziv carries a large size-dependent finite-sample bias, so the raw cross-model comparison confounds "more complex response" with "bigger matrix". **Control.** Score every model on identical matrix shapes by subsampling the layer axis to a fixed number of rows at matched fractional depths (`candle.pci.common_grid`, endpoints included), for grids [3, 4, 5, 6] (the ceiling is 6 = pythia-70m's layer count). Everything else -- per-cell sham threshold, binarization, normalization, prompt-level bootstrap -- is unchanged.

## How big is the size bias? (iid matrices, content held constant)

Expected Casali PCI of a *pure-noise* matrix with the given extent, as only `L` changes (T = 64, mean of 20 draws):

| extent p | L=3 | L=4 | L=5 | L=6 | L=12 | L=24 | L=32 |
|---|---|---|---|---|---|---|---|
| p=0.01 | 2.104 | 1.716 | 1.680 | 1.592 | 1.322 | 1.091 | 1.017 |
| p=0.03 | 1.359 | 1.301 | 1.193 | 1.231 | 1.093 | 1.015 | 1.003 |
| p=0.05 | 1.271 | 1.240 | 1.194 | 1.137 | 1.050 | 1.005 | 0.992 |
| p=0.1 | 1.205 | 1.167 | 1.140 | 1.087 | 1.067 | 1.007 | 1.007 |

The bias is not a nuisance term, it is the dominant term: at p = 0.03 an iid matrix scores ~1.36 at L = 3 and ~1.00 at L = 32 with *identical* statistical content. Any raw-PCI ordering across models of different depth is therefore uninterpretable before this control.

## Original (native L) vs fixed-grid PCI

Mean [95% bootstrap CI over 20 prompts]; per trial first, trials averaged within prompt.


### Casali PCI (unguarded, as originally reported)

`pci` at grid `full` reproduces the published raw numbers.

| model | L | grid 3 | grid 4 | grid 5 | grid 6 | native L |
|---|---|---|---|---|---|---|
| pythia-70m | 6 | 1.713 [1.621, 1.789] | 1.329 [1.277, 1.374] | 1.293 [1.232, 1.350] | 1.087 [1.043, 1.129] | 1.087 [1.043, 1.129] |
| pythia-410m | 24 | 1.809 [1.684, 1.943] | 1.671 [1.547, 1.814] | 1.317 [1.263, 1.374] | 1.267 [1.208, 1.328] | 0.554 [0.519, 0.588] |
| pythia-1.4b | 24 | 1.587 [1.536, 1.638] | 1.516 [1.452, 1.583] | 1.253 [1.218, 1.290] | 1.212 [1.169, 1.257] | 0.509 [0.485, 0.535] |
| pythia-2.8b | 32 | 1.468 [1.380, 1.553] | 1.473 [1.389, 1.555] | 1.220 [1.167, 1.273] | 1.199 [1.143, 1.256] | 0.430 [0.412, 0.448] |
| random-init-410m | 24 | 1.460 [1.383, 1.542] | 1.361 [1.278, 1.452] | 1.158 [1.106, 1.211] | 1.093 [1.040, 1.146] | 0.517 [0.496, 0.536] |

### Casali PCI, H(p)->0 guard applied

trials with <4 active (or inactive) cells dropped -- see flag rates below.

| model | L | grid 3 | grid 4 | grid 5 | grid 6 | native L |
|---|---|---|---|---|---|---|
| pythia-70m | 6 | 1.490 [1.409, 1.564] | 1.341 [1.271, 1.407] | 1.274 [1.204, 1.343] | 1.080 [1.040, 1.118] | 1.080 [1.040, 1.118] |
| pythia-410m | 24 | 1.518 [1.441, 1.593] | 1.415 [1.316, 1.505] | 1.257 [1.207, 1.307] | 1.199 [1.147, 1.250] | 0.554 [0.519, 0.588] |
| pythia-1.4b | 24 | 1.478 [1.410, 1.545] | 1.412 [1.338, 1.491] | 1.230 [1.186, 1.273] | 1.178 [1.126, 1.233] | 0.509 [0.485, 0.535] |
| pythia-2.8b | 32 | 1.348 [1.277, 1.423] | 1.373 [1.303, 1.448] | 1.202 [1.147, 1.260] | 1.181 [1.122, 1.244] | 0.430 [0.412, 0.448] |
| random-init-410m | 24 | 1.399 [1.333, 1.466] | 1.296 [1.227, 1.366] | 1.155 [1.099, 1.213] | 1.085 [1.032, 1.141] | 0.517 [0.496, 0.536] |

### Shuffle-surrogate PCI on the same fixed grid

cancels both matrix size and extent; 1.0 = indistinguishable from noise.

| model | L | grid 3 | grid 4 | grid 5 | grid 6 | native L |
|---|---|---|---|---|---|---|
| pythia-70m | 6 | 1.009 [0.986, 1.030] | 0.886 [0.865, 0.907] | 0.872 [0.847, 0.897] | 0.791 [0.766, 0.816] | 0.791 [0.766, 0.816] |
| pythia-410m | 24 | 1.068 [1.033, 1.105] | 1.048 [1.016, 1.082] | 0.935 [0.909, 0.962] | 0.917 [0.887, 0.946] | 0.536 [0.499, 0.571] |
| pythia-1.4b | 24 | 1.063 [1.027, 1.099] | 1.052 [1.013, 1.099] | 0.950 [0.917, 0.985] | 0.932 [0.894, 0.972] | 0.494 [0.467, 0.520] |
| pythia-2.8b | 32 | 1.017 [0.984, 1.051] | 1.036 [1.006, 1.067] | 0.946 [0.914, 0.981] | 0.937 [0.905, 0.972] | 0.426 [0.408, 0.445] |
| random-init-410m | 24 | 1.066 [1.039, 1.091] | 1.024 [0.996, 1.050] | 0.935 [0.907, 0.961] | 0.901 [0.874, 0.926] | 0.507 [0.485, 0.527] |

### Guard flag rate and extent per grid

Fraction of trials failing the H(p) guard (too few active/inactive cells), and mean active-cell count k:

| model | grid 3 | grid 4 | grid 5 | grid 6 | native L |
|---|---|---|---|---|---|
| pythia-70m | 59% (k=5.0) | 31% (k=7.0) | 30% (k=7.9) | 1% (k=9.9) | 1% (k=9.9) |
| pythia-410m | 42% (k=5.2) | 33% (k=6.4) | 17% (k=8.3) | 17% (k=9.4) | 0% (k=39.9) |
| pythia-1.4b | 25% (k=7.0) | 20% (k=8.7) | 11% (k=11.4) | 12% (k=12.8) | 0% (k=53.7) |
| pythia-2.8b | 23% (k=10.8) | 20% (k=10.3) | 12% (k=16.1) | 12% (k=16.0) | 0% (k=97.3) |
| random-init-410m | 12% (k=12.0) | 10% (k=14.6) | 6% (k=19.6) | 7% (k=23.1) | 0% (k=95.8) |

## Does the scale trend survive at fixed matrix size?

Paired bootstrap over the 20 shared prompts across the four trained models (70m -> 410m -> 1.4b -> 2.8b): Spearman rho of the four model means, probability the ladder is strictly monotone, and the 2.8b - 70m contrast. Also the trained-410m minus random-init-410m contrast (identical architecture, identical L -- no size confound even before subsampling).


**pci**

| grid | rho (mean ranks) | P(rho>0) | P(strictly increasing) | P(strictly decreasing) | 2.8b - 70m | trained410m - random-init |
|---|---|---|---|---|---|---|
| 3 | -0.80 [-1.00, -0.80] | 0.000 | 0.000 | 0.115 | -0.244 [-0.363, -0.118] | +0.349 [0.216, 0.504], P>0=1.000 |
| 4 | +0.20 [+0.20, +0.40] | 0.998 | 0.000 | 0.000 | +0.143 [0.050, 0.237] | +0.310 [0.166, 0.485], P>0=1.000 |
| 5 | -0.80 [-1.00, -0.40] | 0.015 | 0.000 | 0.262 | -0.073 [-0.145, -0.005] | +0.159 [0.090, 0.241], P>0=1.000 |
| 6 | +0.20 [+0.20, +0.80] | 0.999 | 0.008 | 0.000 | +0.113 [0.045, 0.177] | +0.174 [0.096, 0.263], P>0=1.000 |
| native L | -1.00 [-1.00, -1.00] | 0.000 | 0.000 | 0.997 | -0.657 [-0.704, -0.610] | +0.037 [-0.000, 0.075], P>0=0.974 |

**pci_guarded**

| grid | rho (mean ranks) | P(rho>0) | P(strictly increasing) | P(strictly decreasing) | 2.8b - 70m | trained410m - random-init |
|---|---|---|---|---|---|---|
| 3 | -0.80 [-1.00, -0.20] | 0.000 | 0.000 | 0.212 | -0.142 [-0.226, -0.066] | +0.118 [0.041, 0.192], P>0=0.999 |
| 4 | +0.20 [-0.80, +1.00] | 0.757 | 0.051 | 0.005 | +0.032 [-0.057, 0.118] | +0.119 [0.034, 0.202], P>0=0.997 |
| 5 | -1.00 [-1.00, +0.20] | 0.040 | 0.001 | 0.463 | -0.071 [-0.160, 0.010] | +0.102 [0.038, 0.168], P>0=0.999 |
| 6 | +0.40 [+0.20, +1.00] | 0.998 | 0.087 | 0.000 | +0.102 [0.032, 0.168] | +0.114 [0.050, 0.182], P>0=1.000 |
| native L | -1.00 [-1.00, -1.00] | 0.000 | 0.000 | 0.997 | -0.650 [-0.692, -0.607] | +0.037 [-0.000, 0.075], P>0=0.974 |

**pci_ss**

| grid | rho (mean ranks) | P(rho>0) | P(strictly increasing) | P(strictly decreasing) | 2.8b - 70m | trained410m - random-init |
|---|---|---|---|---|---|---|
| 3 | +0.20 [-0.40, +0.40] | 0.665 | 0.000 | 0.000 | +0.009 [-0.033, 0.048] | +0.002 [-0.037, 0.041], P>0=0.558 |
| 4 | +0.40 [+0.20, +1.00] | 1.000 | 0.040 | 0.000 | +0.149 [0.110, 0.187] | +0.024 [-0.010, 0.058], P>0=0.917 |
| 5 | +0.80 [+0.20, +1.00] | 1.000 | 0.267 | 0.000 | +0.074 [0.032, 0.116] | +0.001 [-0.034, 0.036], P>0=0.517 |
| 6 | +1.00 [+0.40, +1.00] | 1.000 | 0.354 | 0.000 | +0.146 [0.103, 0.190] | +0.017 [-0.020, 0.054], P>0=0.813 |
| native L | -1.00 [-1.00, -1.00] | 0.000 | 0.000 | 0.994 | -0.364 [-0.396, -0.331] | +0.030 [-0.009, 0.067], P>0=0.935 |

### Per-model noise floor `pci_iid`

Casali PCI of the matched iid surrogate (same n, same active-cell count) for each model/grid -- i.e. the score that cell would get with zero real structure. Note the identity `pci / pci_iid == pci_ss`, so `pci_ss` *is* the floor-corrected Casali PCI.

| model | grid 3 | grid 4 | grid 5 | grid 6 | native L |
|---|---|---|---|---|---|
| pythia-70m | 1.704 | 1.508 | 1.488 | 1.379 | 1.379 |
| pythia-410m | 1.690 | 1.589 | 1.415 | 1.388 | 1.038 |
| pythia-1.4b | 1.507 | 1.451 | 1.332 | 1.312 | 1.035 |
| pythia-2.8b | 1.446 | 1.430 | 1.302 | 1.290 | 1.011 |
| random-init-410m | 1.375 | 1.329 | 1.243 | 1.215 | 1.022 |

## Verdict

**The P1 scaling claim does not survive the fixed-size control, and neither does the published reversal of it.**

1. *At native L the ladder is monotone decreasing* — raw PCI 1.087 -> 0.554 -> 0.509 -> 0.430, rho = -1.00, P(strictly decreasing) = 0.997. But the matched iid floor moves almost as far over the same range (1.38 at L=6 vs 1.01 at L=32), so most of that slope is estimator bias, not response content.

2. *On the common 6-layer grid the sign flips* — raw PCI 1.087 -> 1.267 -> 1.212 -> 1.199 (rho = +0.20, 2.8b - 70m = +0.113 [0.045, 0.177]). The trained models above 70m are, however, *flat within CI* — the only reliable step is 70m -> everything-else. So at matched matrix size there is a 'has the model learned anything at all' step, not a monotone scaling curve.

3. *The floor-corrected score reverses too* — `pci_ss` at native L falls with scale (0.791 -> 0.426, rho = -1.00) but on the 6-layer grid it *rises* (0.791 -> 0.917 -> 0.932 -> 0.937, rho = +1.00). Mechanistically this is informative rather than contradictory: the structure that drives deep models far below 1.0 at native L is **contiguous-layer redundancy** — adjacent layers repeating the same significance pattern — and subsampling to matched *relative* depths deletes it. A 32-layer model simply has more adjacent layers available to be redundant across, which is a size effect on the content as well as on the estimator. Once distant depths are compared like-for-like, the deep models' responses are close to noise-like (0.94 vs 1.0) while 70m's is the most compressible. Neither reading of P1 in `results/phase1_analysis.md` (the 'stereotyped-wave' reading or the 'distance-from-noise rises' reading) is robust to this control; both are statements about how many layers the model has.

4. *The one comparison that is clean at every grid is training* — trained-410m vs random-init-410m share architecture, depth and matrix shape, so no size confound exists in either direction. Casali PCI: 1.267 vs 1.093 on the 6-grid (diff +0.174 [0.096, 0.263], P>0 = 1.000), versus a near-null +0.037 [-0.000, 0.075] at native L. Subsampling *strengthens* the training signal, because it isolates differentiation between distant depths — which training builds — from adjacent-layer smoothness, which random propagation also has. In the subsampled ranking random-init-410m places 5/5 at grid 3, 4/5 at grid 4, 5/5 at grid 5, 4/5 at grid 6 (1 = highest of the five); it is last or second-last everywhere, trading places only with pythia-70m, which is itself near its own detection floor.

5. *Grid sensitivity* — the conclusion above is read off grid 6 (the largest common grid). Grids 3-5 agree that the native-L decreasing trend is not real, but disagree among themselves on the residual sign for raw PCI (rho = -0.80 at grid 3, +0.20 at grid 4, -0.80 at grid 5, +0.20 at grid 6). That instability is expected and is itself a caveat: at 3-5 rows the matrices hold a median of only ~5-15 active cells and 59% of trials fail the H(p) guard, so those cells are not measuring much. The floor-corrected `pci_ss` is stable in sign across all four grids (rho >= 0 everywhere), which is why the reversal in (3) is stated with more confidence than any particular ordering.

**Bottom line for the report:** cross-model PCI comparisons in this setup should be presented as *not size-controllable in a fully satisfying way* — the fixed-grid control removes the estimator bias but cannot remove the fact that deeper models have more layers over which to be redundant. The within-architecture contrasts (trained vs random-init at matched L; the anesthesia ladder within one model) are the sound comparisons; the scaling ladder should be reported with both the native-L and fixed-grid numbers side by side and no directional claim.


## Layer rows used per grid

| model | grid 3 | grid 4 | grid 5 | grid 6 |
|---|---|---|---|---|
| pythia-70m (L=6) | [0, 2, 5] | [0, 2, 3, 5] | [0, 1, 2, 4, 5] | [0, 1, 2, 3, 4, 5] |
| pythia-410m (L=24) | [0, 12, 23] | [0, 8, 15, 23] | [0, 6, 12, 17, 23] | [0, 5, 9, 14, 18, 23] |
| pythia-1.4b (L=24) | [0, 12, 23] | [0, 8, 15, 23] | [0, 6, 12, 17, 23] | [0, 5, 9, 14, 18, 23] |
| pythia-2.8b (L=32) | [0, 16, 31] | [0, 10, 21, 31] | [0, 8, 16, 23, 31] | [0, 6, 12, 19, 25, 31] |
| random-init-410m (L=24) | [0, 12, 23] | [0, 8, 15, 23] | [0, 6, 12, 17, 23] | [0, 5, 9, 14, 18, 23] |
