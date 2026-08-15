# Phase 1 analysis: LLM-PCI across Pythia scale, size-robust

Run: `phase1-full-3` (HF Jobs, l4x1, 327 s). 5 models × 20 prompts × 20
trials, T = 64, covariance-matched pulses at k = 1.0, layer ≈ 0.4·depth,
99th-percentile sham null. Re-analysis is fully local
(`scripts/analyze_phase1.py`) from the saved per-trial Δ matrices
(`results/phase1-full-3/matrices_*.npz`); recomputed raw PCI matches the
job's parquet to < 0.01 (float16 storage rounding).

## Why the raw numbers were not comparable

Raw Casali-normalized PCI uses the asymptotic bound `L·T·H(p)/log₂(L·T)`
as denominator. LZ76 sits far below that bound for small matrices
(strong finite-size bias), so models with different `n_layers` (6 vs 32)
are scored on different effective scales — pythia-70m's "1.089" was an
artifact of its 6×64 matrix, not of a complex response. Two size-robust
variants fix this:

- **PCI_ss** (headline): `c_LZ(B) / mean(c_LZ(shuffled B))` over 20 full
  permutations of B. Numerator and surrogate share n and p exactly, so
  finite-size bias cancels; iid-noise-like B scores ≈ 1.0 by
  construction at any matrix size (verified: synthetic noise scores
  0.99–1.01 at L = 6 and L = 32; unit-tested). Values < 1 mean the
  response is *more spatiotemporally structured* (compressible) than
  chance. Precedent: Schartner et al. 2015 normalize multichannel LZ the
  same way.
- **PCI_cg**: Casali PCI after subsampling every model's layer axis to
  the smallest model's 6-layer grid (evenly spaced depths, endpoints
  included), so all models are scored on identical 6×64 matrices and the
  size bias is equal by construction.

## Results (mean [95% bootstrap CI over prompts])

| model | L | raw PCI | **PCI_ss** | **PCI_cg** | extent mean(B) |
|---|---|---|---|---|---|
| pythia-70m | 6 | 1.087 [1.043, 1.129] | 0.791 [0.766, 0.816] | 1.087 [1.043, 1.129] | 0.026 [0.018, 0.036] |
| pythia-410m | 24 | 0.554 [0.519, 0.588] | 0.536 [0.499, 0.571] | 1.267 [1.208, 1.328] | 0.026 [0.022, 0.031] |
| pythia-1.4b | 24 | 0.509 [0.485, 0.535] | 0.494 [0.467, 0.520] | 1.212 [1.169, 1.257] | 0.035 [0.029, 0.042] |
| pythia-2.8b | 32 | 0.430 [0.412, 0.448] | 0.426 [0.408, 0.445] | 1.199 [1.143, 1.256] | 0.048 [0.037, 0.060] |
| random-init-410m | 24 | 0.517 [0.496, 0.536] | 0.507 [0.485, 0.527] | 1.093 [1.040, 1.146] | 0.062 [0.049, 0.076] |

Figure: `results/figures/pci_scale_curve.png`. Full numbers incl.
marginal-shuffle diagnostics: `results/phase1_robust_summary.json`.

## P1 — "PCI increases monotonically with scale": **fails, informatively**

The decreasing trend survives size correction. PCI_ss falls
monotonically across the trained ladder (0.536 → 0.494 → 0.426 from 410m
to 2.8b; 410m vs 2.8b CIs are disjoint), and since PCI_ss ≈ 1 is pinned
to noise at *any* matrix size, this is no longer a normalization
artifact: **larger Pythia models produce evoked responses that are
progressively more structured — further from noise — not more
"complex" in the raw-LZ sense.** The B-matrix maps show why: 2.8b has a
dense early broadcast plus a persistent band (layers ~14–19) that echoes
across the entire 64-token window; that repetition compresses well.

Two readings, both honest:

1. *Against the naive port:* in TMS-EEG, wakefulness = high PCI
   (differentiated echo) and anesthesia = low PCI (stereotyped global
   wave). Taking the analogy literally, bigger Pythia responds *more*
   like the stereotyped-wave regime. Transformers may buy integration
   (global, sustained propagation) at the price of differentiation, at
   least under this pulse protocol.
2. *Against the noise floor:* distance-from-noise |1 − PCI_ss| rises
   monotonically with scale (0.21 → 0.46 → 0.51 → 0.57). If one treats
   "structured causal propagation" rather than "incompressibility" as
   the consciousness-relevant signature, the ladder is monotone in the
   *predicted* direction. The report should present PCI_ss raw and let
   both readings stand; picking (2) post hoc would be outcome-switching
   on a pre-registered prediction.

The 70m data point is mostly floor, not signal: its overall extent
(0.026) barely clears the ~0.01 false-positive rate implied by the
99th-percentile threshold, so a large share of its B cells are threshold
noise — which is exactly why its PCI_ss (0.79) is the closest to the
noise value 1.0. Raw "PCI = 1.089 for the smallest model" is fully
explained as finite-size bias on top of near-noise content.

PCI_cg tells a complementary story: on the common 6×64 grid the trained
models from 410m up score clearly above both 70m and random-init
(1.199–1.267 vs ~1.09), with a mild non-monotone peak at 410m. Note
common-grid subsampling deliberately removes adjacent-layer redundancy —
the persistent multi-layer bands that drive PCI_ss down survive as only
one or two grid rows — so cg measures differentiation *between distant
depths*, where trained > untrained ≈ tiny, while ss measures structure
of the full response. The two variants disagreeing in ordering is itself
evidence that "complexity" is not one number (PLAN's multidimensionality
stance).

## P2 — "random-init floors the index": **fails for complexity, holds for nothing-else**

Random-init-410m: PCI_ss = 0.507 [0.485, 0.527] vs trained-410m 0.536
[0.499, 0.571] — statistically indistinguishable, and *far* from the
noise value 1.0. The shuffle-surrogate test therefore answers the
question directly: **random-init's evoked response is genuinely
structured, not noise-like.** An untrained transformer is not a
"brain-dead" control for response *organization*: a random deep network
still propagates a perturbation through contiguous layer ranges and
coherent token spans (the mechanism is architectural — residual streams
and attention mixing — not learned).

Where random-init does dissociate:

- **Extent**: 0.062 vs 0.026 for trained-410m — the random net responds
  2.4× more broadly (no trained dynamics to absorb/renormalize the
  pulse). Complexity-per-extent dissociates exactly as the PLAN's sanity
  trap demands: highest-extent model is nowhere near highest complexity.
- **Persistence**: extent in τ ∈ [33, 64) vs τ ∈ [1, 8]: trained models
  retain ~0.38–0.44 of their early response; random-init 0.56 of a much
  larger early burst — its map (figure, rightmost) is a dense global
  transient with strong whole-column events, versus 2.8b's selective,
  layer-specific sustained band.
- **Common grid (the cleanest matched comparison, same architecture,
  same L)**: trained 1.267 [1.208, 1.328] vs random 1.093 [1.040,
  1.146] — disjoint CIs. Training adds between-depth differentiation
  that random propagation lacks.

So the corrected P2 claim for the report: random-init is *not* floored
in normalized complexity (negative result, worth stating plainly), but
it is separated from its trained twin on extent, persistence profile,
and common-grid differentiation — the *pattern* of the tuple
distinguishes trained from untrained even where a single scalar does
not.

## Marginal-shuffle diagnostics

Row-preserving shuffles (per-layer rates kept) give values within 0.005
of the full shuffle for every model — the structure PCI_ss detects is
not merely "some layers respond more than others". Column-preserving
shuffles (per-τ activity kept) move scores substantially toward 1
(e.g. 2.8b 0.43 → 0.53, random 0.51 → 0.66): a large share of the
detected structure lives in the *temporal envelope* — coherent
whole-column broadcast events — with the remainder in within-column
spatial contiguity. Both diagnostics are reported in the JSON; neither
is the index (they condition the null on real signal).

## Takeaways for the report

1. Report PCI_ss as the primary cross-model index; retire raw Casali
   normalization for cross-architecture comparison (keep it within-model
   for anesthesia dose-response, where L is fixed).
2. P1 as pre-registered fails; the size-robust trend is monotone
   *decreasing*, i.e. scale → more structured, more compressible, more
   persistent evoked responses. A negative/inverted result under a
   faithful Casali port is a publishable claim (PLAN §10.4).
3. P2 fails as stated: untrained ≠ noise. Propose the sharper
   replacement control for Phase 2: sham-architecture nulls (shuffled
   surrogates) *are* the complexity floor; random-init serves instead as
   the "structure without function" control, separated on extent,
   persistence, and common-grid differentiation.
4. Extent-vs-complexity dissociation is clean and should be a headline
   figure panel (random-init: max extent, middling complexity; 2.8b:
   rising extent, lowest PCI_ss).
