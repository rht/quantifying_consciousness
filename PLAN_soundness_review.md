# Soundness review of the three CANDLE methods (PLAN.md)

**Reviewer:** Claude (Fable 5), 2026-08-16. **Updated same day** after the two critical ISI controls were run (see §5 follow-up note, §6 status column, and `results/isi_clamped_analysis.md`).

**Scope:** methodological soundness of LLM-PCI (§4), ISI (§5), TIH (§6) as specified in `PLAN.md`. This reviews the *plan as written*, not the implementation; where results already exist (see git log: P5 base-vs-instruct ISI runs on Qwen2.5, Granite-4.1, Qwen3.5 pairs), implications are noted at the end.

**Overall verdict (as originally written):** TIH is the soundest design. PCI is a defensible port of Casali et al. with two fixable technical holes and one confound in the headline scaling claim. ISI — billed as the novel headline — has a real validity problem at its core: **the analysis as specified can produce a "sigmoid ignition" result from a system with no ignition dynamics at all.**

**Status after the 2026-08-16 controls:** the two critical ISI holes (§1.1, §1.2) were closed empirically for the Qwen2.5-7B pair — the clamped k-sweep (run `isi-clamped-qwen-1`) and trial-level bimodality tests both ran, and both critiques turned out to have *teeth*: the unclamped run's headline numbers were materially distorted (threshold shift inflated ~10×, sharpness ordering reversed, instruct-model bimodality cascade-driven), while the core P5 direction survived. The remaining open items are PCI fixes (#3, #5, #6), the Hill-baseline swap (#4), TIH reporting items (#7, #8), and propagating the corrected numbers into the report — see §6.

**Second update (same day):** the three open High-severity technical items (#3 p→0 guard, #4 Hill n=1 baseline, #5 layer-subsampled PCI) are now also done. Headlines: the p→0 blow-up was real but confined to pythia-70m and P2's floor was never at risk; the honest Hill baseline cuts ignition verdicts from 35/36 to 21/36 cells (clamped Qwen2.5 survives decisively, unclamped instruct flips to graded); and **P1's cross-scale claim is dead in both directions** — it is a layer-count artifact, with the trained-vs-random-init contrast the part that strengthens under control. New items #14–#18 added below; remaining open: #6–#18 minus done rows.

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
3. **Replace the linear baseline with Hill n=1**; report fitted Hill coefficient with CI instead of (or alongside) ΔAIC.
   **✅ DONE (2026-08-16):** `candle/isi.py` now fits a nested Hill n=1 baseline alongside the legacy linear one (`delta_aic_hill`, bootstrapped, with free-n refit reseeded at the n=1 optimum to guarantee nesting); all six result sets re-analyzed in `scripts/analyze_isi_hill_baseline.py` → `results/isi_hill_baseline.{md,json}`. Outcome: the critique had teeth — the linear baseline called 35/36 cells "ignition", the honest baseline keeps 21/36, with every flip going toward graded saturation. **The clamped Qwen2.5 control survives decisively** (base n = 1.71 [1.30, 2.13], ΔAIC_hill 64; instruct n = 2.52 [2.32, 2.85], ΔAIC_hill 117), but the *unclamped* Qwen2.5 instruct E-channel flips to graded (n = 0.84 [0.64, 1.29]) — the P5 ignition claim on that pair now rests entirely on the clamped protocol. Granite instruct-E flips to graded; Qwen3 ladder: only 8B clears the bar. New caveat: random-init controls also clear the honest bar (n ≈ 1.9–2.1), so Hill sharpness alone does not evidence a trained broadcast mechanism — k_mid and amplitude are the separating quantities (see item #16).

---

## 2. LLM-PCI — faithful port; two technical holes, one confound

### 2.1 Normalization instability at the floor (must fix)

PCI = c_LZ / (L·T·H(p)/log₂(L·T)) with p = mean(B). For random-init and heavy-anesthesia conditions p → 0, so H(p) → 0 and the ratio goes 0/0 — the "brain-dead" control can yield an *unstable or inflated* PCI rather than a floor, spuriously falsifying P2. Casali required a significant evoked response before computing PCI at all; add the same guard (PCI := 0 or undefined when p < p_min).

**✅ DONE (2026-08-16):** `candle/pci.py` now gates on a binomial-tail suprathreshold-cell count matched to the q99 binarization (α = 0.01), inherited by all PCI entry points; 9 new tests, all runs re-scored (`scripts/analyze_pci_floor_guard.py` → `results/pci_floor_guard.{md,json}`). Outcome: the blow-up was real but confined to **pythia-70m** (71% of trials fail the gate; raw PCI 1.087 → 0.911 excluding them). **P2 was never at risk** — random-init-410m is the *densest* condition, not the sparsest — though the common-grid P2 CIs now overlap. Two logged cautions: flooring undefined at 0.0 re-couples extent and complexity (would invert P2); use NaN-aware aggregation + gate-pass rates in the report. And the binomial gate is anticonservative (B's cells are 4–7× over-dispersed vs binomial) — it is a floor guard, not a calibrated test (see item #15).

### 2.2 The null isn't a null

In a deterministic system, a k=0.05 sham pulse is a small *dose*, not noise — there is no trial-to-trial variability for it to estimate. θ is therefore a function of an arbitrary constant, and every downstream binary matrix (for both PCI and ISI) inherits it. Minimum: sensitivity-sweep the sham magnitude and show model rankings are stable. Better: lean on the clean-run bootstrap over prompts, which is a true variability estimate.

### 2.3 Cross-model comparability confound in P1 (scaling claim)

The binary matrix is L×T with L = n_layers: ~6 for pythia-70m vs ~32 for pythia-6.9B. Normalized LZ on small binary matrices has size-dependent finite-sample bias, so "PCI rises with scale" is partly confounded with "the matrix got bigger." Control: recompute PCI on a fixed number of layers subsampled to a common grid across models and show the trend survives. Without this, P1 has a one-line rebuttal.

**✅ DONE (2026-08-16):** `scripts/analyze_pci_subsampled.py` → `results/pci_subsampled.{md,json}`, grids {3,4,5,6} at matched fractional depths, parity-checked against the published parquet. Outcome: **P1 does not survive — in either direction.** A pure-noise matrix scores 1.36 at L=3 vs 1.00 at L=32, so the published monotone raw-PCI *decrease* with scale is largely finite-sample floor movement; on the common 6-layer grid the ordering flips sign and the only reliable step is 70m-vs-everything-else. Floor-corrected pci_ss reverses too (contiguous-layer redundancy is deleted by depth-matched subsampling). The comparison that *strengthens* under the control is trained-410m vs random-init-410m (+0.174 [0.096, 0.263]). Report native-L and fixed-grid side by side with **no directional cross-scale claim**; the sound comparisons are within-architecture (training effect, anesthesia ladder). Note also that clinical PCI compares *states within one brain*; the anesthesia ladder (§7) is the direct analog and the sound part — cross-model comparison is the speculative extension and should be weighted accordingly in the report.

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
| 3 | PCI: guard against p→0 normalization blow-up | High | Trivial | ✅ done — binomial-tail gate in `candle/pci.py`; only pythia-70m affected (1.087 → 0.911); P2 floor safe; see §2.1 |
| 4 | ISI: Hill n=1 baseline instead of linear | High | Low | ✅ done — `results/isi_hill_baseline.md`; 35/36 → 21/36 ignition verdicts; clamped Qwen2.5 survives, unclamped instruct flips to graded; see §1 fix 3 |
| 5 | PCI: layer-subsampled recompute for scaling claim | High | Low (analysis only) | ✅ done — `results/pci_subsampled.md`; **P1 does not survive** (either direction — layer-count artifact); trained-vs-random strengthens; see §2.3 |
| 6 | PCI/ISI: sham-magnitude sensitivity sweep for θ | Medium | Medium | ⬜ open — **upgraded in importance**: null inflation is now *demonstrated*, not hypothetical (base sham flips 39% of tokens unclamped) |
| 7 | TIH: report floor c + goodness-of-fit; baseline vs random-init | Medium | Low | ⬜ open |
| 8 | Spec: clarify TIH pulse-into-KV = propagated residual pulse | Medium | Trivial | ⬜ open (spec text; the implementation already does the right thing) |
| 9 | Report: rank theory mappings; reframe P7 as sanity check | Medium | Report-only | ✅ done (2026-08-16) — §7 now ranks PCI > ISI-via-clamp > TIH; §5.3.4 reframed as correctness check |

### New items raised by the controls themselves

| # | Item | Severity | Cost | Status |
|---|---|---|---|---|
| 10 | Report: correct the P5 sections — the 10–30× Qwen2.5 threshold shift is direction-only; the internal (clamped) shift is ~3× (0.32 [0.24, 0.42]); the unclamped sharpness ordering (base > instruct) reverses under clamp | High | Report-only | ✅ done (2026-08-16) — §5.5 rewritten, new unnumbered clamp-control subsection; Granite/Qwen3.5 ratios kept but labelled direction-only pending #12 |
| 11 | Report: add the trial-level dissociation as a finding — clamped base is all-or-none at midpoint, clamped instruct is graded; unclamped bimodality was cascade-driven | High | Report-only | ✅ done (2026-08-16) — new §5.5.2 + abstract finding (7) |
| 12 | Replicate the clamped k-sweep on a second pair (Granite-4.1 or Qwen3.5) to test whether the ~3× internal shift and the base-bimodal/instruct-graded dissociation generalize; until then their unclamped ratios (4–6×, ~1.8×) inherit the direction-only caveat | Medium | ~$1.2–2 GPU | ⬜ open |
| 13 | Cross-condition caveat: clamped-vs-unclamped k_mid ratios mix in each condition's own sham θ; only within-condition comparisons are clean (documented in `results/isi_clamped_analysis.md` caveats) | Low | Report-only | ✅ done (2026-08-16) — caveat stated in the §5.5 clamp-control subsection |

### New items raised by the 2026-08-16 High-severity fixes (#3–#5)

| # | Item | Severity | Cost | Status |
|---|---|---|---|---|
| 14 | Report: retract/reframe P1 — cross-scale PCI ordering is a layer-count artifact in both directions (`results/pci_subsampled.md`); present native-L and fixed-grid side by side, lead with within-architecture claims (trained vs random-init +0.174 [0.096, 0.263] on the 6-grid, anesthesia ladder) | High | Report-only | ✅ done (2026-08-16) — §5.1/§5.1.1 rewritten with both grids side by side; new §5.1.4 for the floor guard; §4 verdicts corrected |
| 15 | PCI gate calibration: the binomial significance gate is anticonservative — B's cells are 4–7× over-dispersed vs iid (sham q99 = 69 cells vs s_crit = 26 for pythia-410m). Current gate is a floor guard, not a calibrated test; a correlation-aware (e.g. sham-calibrated) gate would reject most trials in every condition and is a larger open soundness question | Medium | Medium | ⬜ open (caveat is now stated in report §3.2/§5.1.4) |
| 16 | Report: ignition-verdict corrections from the Hill n=1 baseline — unclamped Qwen2.5 instruct E is graded (n = 0.84), so P5 "ignition" rests on the clamped protocol; Granite instruct-E flips to graded; and random-init controls reach n ≈ 1.9–2.1, so Hill sharpness alone is not evidence of trained broadcast (k_mid ~10× lower for random-init and amplitude are the separating quantities) | High | Report-only | ✅ done (2026-08-16) — §3.3 test spec replaced, §5.2 tables gained ΔAIC_hill + honest verdicts, §5.2.1 rewritten, P4 verdict now "partly supported" |
| 17 | Aggregation decision for gated PCI: default `undefined=0.0` re-couples extent and complexity (inverts P2, doubles apparent anesthesia dose–response); switch group means in `analyze_phase1.py`/`analyze_anesthesia.py` to NaN-aware averaging with gate-pass rates reported alongside, Casali-style | Medium | Low | ⬜ open (report now quotes NaN-aware re-scored series with the warning; analysis scripts not yet switched) |
| 18 | When the clamped Qwen3 ladder run lands, push it through `scripts/analyze_isi_hill_baseline.py` (unclamped is the protocol shown pathological for base models; only 8B clears the honest bar unclamped) | Low | Analysis-only | ⬜ open |

### Report propagation (2026-08-16, later same day)

All open Report-only items (#9, #10, #11, #13, #14, #16) were folded into `report/report.md` by a three-agent pass (rewrite → adversarial number-check → residual fixes); `report.pdf` re-rendered (38 pp). The fact-check traced every corrected table cell to its source file; two transcription errors were caught and fixed (stale $9.70 cost; PCI_ss trend p 0.997 → 0.994). Remaining open items: #6, #7, #8, #12, #15, #17, #18.
