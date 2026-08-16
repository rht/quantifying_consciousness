# Soundness review of the three CANDLE methods (PLAN.md)

**Reviewer:** Claude (Fable 5), 2026-08-16. **Updated same day** after the two critical ISI controls were run (see §5 follow-up note, §6 status column, and `results/isi_clamped_analysis.md`).

**Scope:** methodological soundness of LLM-PCI (§4), ISI (§5), TIH (§6) as specified in `PLAN.md`. This reviews the *plan as written*, not the implementation; where results already exist (see git log: P5 base-vs-instruct ISI runs on Qwen2.5, Granite-4.1, Qwen3.5 pairs), implications are noted at the end.

**Overall verdict (as originally written):** TIH is the soundest design. PCI is a defensible port of Casali et al. with two fixable technical holes and one confound in the headline scaling claim. ISI — billed as the novel headline — has a real validity problem at its core: **the analysis as specified can produce a "sigmoid ignition" result from a system with no ignition dynamics at all.**

**Status after the 2026-08-16 controls:** the two critical ISI holes (§1.1, §1.2) were closed empirically for the Qwen2.5-7B pair — the clamped k-sweep (run `isi-clamped-qwen-1`) and trial-level bimodality tests both ran, and both critiques turned out to have *teeth*: the unclamped run's headline numbers were materially distorted (threshold shift inflated ~10×, sharpness ordering reversed, instruct-model bimodality cascade-driven), while the core P5 direction survived. The remaining open items are PCI fixes (#3, #5, #6), the Hill-baseline swap (#4), TIH reporting items (#7, #8), and propagating the corrected numbers into the report — see §6.

---

## 1. ISI — the sigmoid can be a thresholding artifact, not evidence of ignition

### 1.1 Threshold + heterogeneity produces sigmoids in linear systems (critical)

E(k) counts (layer, token) cells whose response exceeds a fixed threshold θ. In a *purely linear* system where cell *i* responds with gain gᵢ·k, each cell crosses θ at kᵢ = θᵢ/gᵢ, so E(k) traces the CDF of the kᵢ distribution — sigmoidal for essentially any unimodal gain distribution. Therefore a positive ΔAIC(logistic − linear) does **not** discriminate "global nonlinear self-amplification" (GNW ignition) from "linear propagation viewed through a threshold." This is the exact statistical trap the GNW EEG literature had to fight; Dehaene's ignition evidence rests on **single-trial all-or-none bimodality**, not on a sigmoidal trial-averaged dose–response.

### 1.2 Greedy decoding is itself an ignition-shaped nonlinearity (critical)

E_beh is essentially P(first argmax flip by dose k) followed by a built-in avalanche: argmax is winner-take-all, and autoregression makes one flipped token cascade into total divergence. E_beh(k) is sigmoidal *by construction* and would look identical on a model with zero workspace dynamics. The activation-based E(k) is contaminated by the same route once continuations diverge, because post-divergence Δ reflects "processing different tokens" — broadcast via the page, not the network.

### 1.3 Mild circularity in the low tail

θ is defined as the 99th percentile of the k=0.05 sham response, so E(k) is pinned near zero at the low end by construction; the lower tail of the fitted sigmoid is partly an artifact of where the null was defined.

### 1.4 Misspecified baseline model

E is bounded in [0,1], so the linear comparison model is misspecified at the tails and the logistic will nearly always win — the ΔAIC as specified is close to guaranteed positive. The meaningful comparison is Hill coefficient n > 1 (cooperative/ignition-like) vs n = 1 (graded Michaelis–Menten saturation), not logistic vs line.

### Fixes (mostly reuse existing machinery)

1. **Run the k-sweep under the TIH-style KV-clamp** (teacher-force clean tokens). This ablates the argmax-cascade route entirely; any nonlinearity surviving clamping is genuinely internal. Single highest-value change in the whole plan — it converts ISI from "probably artifact" to "interpretable," and the clamped-vs-unclamped gap is itself a result.
   **✅ DONE (2026-08-16):** `jobs/run_isi_clamped.py`, run `isi-clamped-qwen-1`, direction-matched to `isi-qwen-1`. Sigmoidal E(k) *survives* clamping (ΔAIC 91/126, Hill 1.7/2.5) — the mean-curve nonlinearity is not the cascade. But the cascade *was* distorting the numbers: the clamped-vs-unclamped gap showed ≥90% of behavioral broadcast is self-feeding (clamped E_vbeh amp 0.056 vs ~0.9–1.0 unclamped), and the base model's unclamped sham null was cascade-contaminated (39% token flips at k=0.01), which had inflated its threshold θ and right-censored its fit.
2. **Test trial-level bimodality at near-threshold k** (e.g., Hartigan's dip test on single-trial E at the fitted midpoint). This is the actual GNW signature.
   **✅ DONE (2026-08-16):** `scripts/analyze_bimodality.py` (Hartigan dip + 1-vs-2-component GMM ΔBIC, pooled n=400 and per-prompt n=20), run on both conditions (`results/bimodality_unclamped.json`, `results/bimodality_clamped.json`). Outcome: the §1.2 critique confirmed — the instruct model's unclamped midpoint bimodality (dip p < 10⁻⁴) *vanishes* under clamp (dip p = 0.19–0.46): it was the argmax avalanche. Unexpected dissociation: the clamped **base** model IS bimodal at its midpoint (dip p ≤ 0.013, 65–90% of prompts, modes 0.28 vs 0.91) while the clamped **instruct** model transitions gradedly despite the steeper mean curve. "Sharper on average" ≠ "all-or-none per trial."
3. **Replace the linear baseline with Hill n=1**; report fitted Hill coefficient with CI instead of (or alongside) ΔAIC. **⬜ OPEN** (analysis-only; the fitted Hill coefficients are already reported with CIs, but the ΔAIC comparison model is still linear).

---

## 2. LLM-PCI — faithful port; two technical holes, one confound

### 2.1 Normalization instability at the floor (must fix)

PCI = c_LZ / (L·T·H(p)/log₂(L·T)) with p = mean(B). For random-init and heavy-anesthesia conditions p → 0, so H(p) → 0 and the ratio goes 0/0 — the "brain-dead" control can yield an *unstable or inflated* PCI rather than a floor, spuriously falsifying P2. Casali required a significant evoked response before computing PCI at all; add the same guard (PCI := 0 or undefined when p < p_min).

### 2.2 The null isn't a null

In a deterministic system, a k=0.05 sham pulse is a small *dose*, not noise — there is no trial-to-trial variability for it to estimate. θ is therefore a function of an arbitrary constant, and every downstream binary matrix (for both PCI and ISI) inherits it. Minimum: sensitivity-sweep the sham magnitude and show model rankings are stable. Better: lean on the clean-run bootstrap over prompts, which is a true variability estimate.

### 2.3 Cross-model comparability confound in P1 (scaling claim)

The binary matrix is L×T with L = n_layers: ~6 for pythia-70m vs ~32 for pythia-6.9B. Normalized LZ on small binary matrices has size-dependent finite-sample bias, so "PCI rises with scale" is partly confounded with "the matrix got bigger." Control: recompute PCI on a fixed number of layers subsampled to a common grid across models and show the trend survives. Without this, P1 has a one-line rebuttal. Note also that clinical PCI compares *states within one brain*; the anesthesia ladder (§7) is the direct analog and the sound part — cross-model comparison is the speculative extension and should be weighted accordingly in the report.

### 2.4 Post-divergence contamination (acknowledged in §9, one interaction to note)

Pre-divergence-only PCI is the right mitigation, but at k=1.0 divergence may occur within a few tokens, leaving a very short window. The clamped variant again rescues this if needed.

---

## 3. TIH — soundest of the three; three notes

The KV-clamp isolation of internal (KV) vs external (emitted-token) routes is well-conceived, and "clamped-zero-pulse ≡ clean, bitwise" is the right correctness anchor.

### 3.1 Implementation ambiguity in step 3

"Inject the pulse into the KV cache" must mean: run the perturbed forward pass at the pulse position and retain the resulting K,V at all layers ≥ ℓ — i.e., the *same* perturbation as PCI, propagated into cache. Directly adding a vector to KV entries is a different perturbation and breaks comparability across indices. Make this explicit in the spec.

### 3.2 The exponential form is probably wrong; the floor may be the interesting part

The perturbed KV entry never decays — it sits in context, attendable forever. D(τ) plausibly has a transient plus a persistent nonzero floor, possibly with non-monotone revivals when induction-style heads attend back. Fitting A·exp(−τ/λ) + c is fine as a summary, but report goodness-of-fit; the floor height c may be as index-worthy as λ. Keep TIH₅₀ primary if the exponential fits poorly.

### 3.3 Softmax-dilution confound

Attention mass on any fixed position mechanically shrinks as context grows, so part of the decay is generic softmax dilution, not temporal integration. The random-init control shares this dilution — present TIH relative to that baseline, not raw.

### 3.4 P7 is a correctness check, not a finding

After clamping, attention to positions ≤ pulse is the *only* causal route, so the KV lobotomy collapses TIH by construction. Valid sanity check; don't present it as evidence in the report.

---

## 4. Cross-cutting issues

- **PCI and ISI share the B matrix and θ**, so they are correlated by construction. Any claimed PCI↔ISI dissociation must be argued *despite* shared machinery; the TIH-vs-PCI double dissociation (context_amnesia vs activation_quant) is the clean one, since TIH does not use B.
- **"Trials" are direction draws, not noisy repeats.** Under determinism, all variance at fixed prompt comes from pulse direction. Fine, but CIs should be described as direction+prompt variability, not measurement noise.
- **Theory-mapping honesty gradient:** PCI's mapping is strong (actual clinical recipe); ISI's is strong *only if* the clamp + bimodality fixes go in; TIH's link to "temporal binding / specious present" is the loosest — KV persistence is a memory-trace measure, and no consciousness theory makes a quantitative prediction about it. The limitations section should rank the three mappings explicitly rather than presenting them as equally grounded.

---

## 5. Implications for results already collected (P5 runs)

The committed P5 base-vs-instruct ISI results (Qwen2.5-7B, Granite-4.1-8b, Qwen3.5-9B pairs) presumably used unclamped E with the logistic-vs-linear test. Under the critiques above:

- The **"ignition exists" framing** (sigmoidal E(k) ⇒ GNW-like ignition) needs the §1 caveats; it is not established by the current analysis.
- The **threshold-shift comparisons** between base and instruct (midpoint location moving 10–30× / 4–6× / ~1.8×) are likely still meaningful, because both members of a pair pass through the same thresholding machinery — the artifact affects the *shape* claim more than the *relative midpoint* claim. State this explicitly rather than leaving it implicit.
  *Hindsight correction (post-controls): this paragraph was too generous. The direction of the shift survived, but its magnitude was inflated ~10× (0.029 → 0.32 for Qwen2.5), because the cascade contaminated the two models' sham nulls asymmetrically — the base model's near-tie decoding inflated its θ and right-censored its fit. Unclamped threshold ratios where either member's fit is censored should be treated as direction-only. This presumably also applies to the Granite (4–6×) and Qwen3.5 (~1.8×) unclamped ratios, which have not been re-run clamped.*
- The single highest-value follow-up experiment, if compute remains: **one clamped k-sweep on one base/instruct pair** to show whether the threshold shift survives removal of the token-cascade route.

> **Follow-up executed (2026-08-16, run `isi-clamped-qwen-1` + local bimodality tests):** sigmoidal E(k) survives clamping in both Qwen2.5-7B models; the P5 threshold shift survives in direction but shrinks from ~30x to ~3x (0.32 [0.24, 0.42]); the unclamped base censoring was sham-null inflation; trial-level all-or-none is present in the clamped *base* model but graded in the clamped *instruct* model (the unclamped instruct bimodality was cascade-driven); >=90% of unclamped behavioral broadcast is cascade (clamped E_vbeh amp 0.056). Full analysis: `results/isi_clamped_analysis.md`.

## 6. Priority summary (status as of 2026-08-16, post-controls)

| # | Item | Severity | Cost | Status |
|---|---|---|---|---|
| 1 | ISI: clamped (teacher-forced) k-sweep control | Critical | Medium (reuses TIH code) | ✅ done — run `isi-clamped-qwen-1`, ~$1.2 |
| 2 | ISI: trial-level bimodality test at midpoint k | Critical | Low (analysis only) | ✅ done — `scripts/analyze_bimodality.py`, both conditions |
| 3 | PCI: guard against p→0 normalization blow-up | High | Trivial | ⬜ open |
| 4 | ISI: Hill n=1 baseline instead of linear | High | Low | ⬜ open (Hill coefficients reported; ΔAIC baseline still linear) |
| 5 | PCI: layer-subsampled recompute for scaling claim | High | Low (analysis only) | ⬜ open |
| 6 | PCI/ISI: sham-magnitude sensitivity sweep for θ | Medium | Medium | ⬜ open — **upgraded in importance**: null inflation is now *demonstrated*, not hypothetical (base sham flips 39% of tokens unclamped) |
| 7 | TIH: report floor c + goodness-of-fit; baseline vs random-init | Medium | Low | ⬜ open |
| 8 | Spec: clarify TIH pulse-into-KV = propagated residual pulse | Medium | Trivial | ⬜ open (spec text; the implementation already does the right thing) |
| 9 | Report: rank theory mappings; reframe P7 as sanity check | Medium | Report-only | ⬜ open |

### New items raised by the controls themselves

| # | Item | Severity | Cost |
|---|---|---|---|
| 10 | Report: correct the P5 sections — the 10–30× Qwen2.5 threshold shift is direction-only; the internal (clamped) shift is ~3× (0.32 [0.24, 0.42]); the unclamped sharpness ordering (base > instruct) reverses under clamp | High | Report-only |
| 11 | Report: add the trial-level dissociation as a finding — clamped base is all-or-none at midpoint, clamped instruct is graded; unclamped bimodality was cascade-driven | High | Report-only |
| 12 | Replicate the clamped k-sweep on a second pair (Granite-4.1 or Qwen3.5) to test whether the ~3× internal shift and the base-bimodal/instruct-graded dissociation generalize; until then their unclamped ratios (4–6×, ~1.8×) inherit the direction-only caveat | Medium | ~$1.2–2 GPU |
| 13 | Cross-condition caveat: clamped-vs-unclamped k_mid ratios mix in each condition's own sham θ; only within-condition comparisons are clean (documented in `results/isi_clamped_analysis.md` caveats) | Low | Report-only |
