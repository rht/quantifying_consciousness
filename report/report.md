# CANDLE: Quantifying Degrees of Consciousness-Relevant Structure in Open-Weight Language Models

**Consciousness-Adjacent Numerical Diagnostics for Language-model Evaluation**

*Apart Research Digital Minds Sprint, August 14-16, 2026. Tracks 3 (Introspection & internal states, via mechanistic ground truth) and 6 (Open/Novel).*

Code: `candle/` in this repository. Every number reproduces from ≈ $15.30 of total GPU time (Section 3.5).

---

## Abstract

Interpretability work has shown that consciousness-relevant structures *exist* inside large language models (e.g. Anthropic's 2026 J-space) but not how they scale. It turns out they largely don't — what moves is post-training. Clinicians solve the same problem in unresponsive patients by perturbation: pulse the brain, record the echo, score it. CANDLE does that to transformers: we pulse the residual stream with a single shared engine and trace the echo against sham pulses, and three indices read those traces — **LLM-PCI** (response complexity, ported from Casali et al.), **ISI** (how abruptly broadcast switches on — the global-workspace signature), and **TIH** (how long the pulse keeps mattering). We run it on the Pythia ladder (70M–2.8B), an untrained control, and three base/instruct pairs, against seven pre-registered predictions.
Our 3 main findings: (1) LLM-PCI does not order models by scale — the apparent trend is a layer-count artifact. (2) ISI: trained models do ignite — below a threshold pulse strength almost nothing spreads, above it the response goes global — but an untrained network switches just as sharply, only at a far lower threshold and indiscriminately. So training installs *where* the gate sits, not how sharp it is — and instruct tuning lowers that gate ~3× (a tenth of what our uncontrolled first protocol showed). (3) TIH: a pulse's purely internal influence fades within ~4–7 tokens at every scale — a transformer's long-range memory lives on the page it writes, not in the mind.

---

## 1. Introduction and motivation

We make no claim that current large language models are conscious. We start from a credence: the possibility is not negligible, and the measurement apparatus must exist before the question becomes urgent — the clinician's stance toward an unresponsive patient. Every index below is a necessary-condition probe for dynamical structure that consciousness theories require, licensing no claim about phenomenality (Section 7).

The gap we target: interpretability work has shown such structure *exists* — Anthropic's July 2026 J-space work found a broadcast-like workspace in one closed frontier model — but **nobody has measured how it scales with model parameter sizes**. We did this via EleutherAI's Pythia family of models, from 70M to 2.8B, plus an untrained control.

Our approach turns the Butlin, Long et al. (2023) *checklist* of qualitative consciousness indicators into a *dashboard* of continuous, causally measured quantities: integration-plus-differentiation (LLM-PCI), nonlinear global broadcast (ISI), and temporal binding (TIH). All are measured by perturbing internal activations, never by behavior or self-report — a residual-stream pulse cannot be gamed by the model's persona, because the persona never sees it. We deliberately do **not** collapse the three numbers into one score: "levels of consciousness" may not be well-ordered (Bayne et al.), and the *pattern* of the tuple carries information a scalar cannot.

---

## 2. Prior art and novelty

- **Casali et al. 2013** — the original PCI: TMS pulse → EEG → binarize against a null → Lempel-Ziv complexity, validated across wake/sleep/anesthesia/vegetative states. We port the *recipe*, not the vibe; to our knowledge no one has run the faithful pipeline on transformer residual streams as a cross-model index.
- **Ugail & Howard 2026 (arXiv:2601.11622)** — the closest prior art: a metastability metric on spontaneous activations under persistent weight damage in GPT-2-medium. We differ on all load-bearing choices: transient *activation* perturbation (the true TMS analog), *evoked-response* statistics against a matched null, and cross-model indices with a validation ladder.
- **Gurnee et al. 2026 (arXiv:2607.15495, J-space)** — motivation, not competition: workspace **existence** in one closed model, with no dose-response, threshold, or scaling. Dose-response ignition sharpness in LLMs has no prior art as of August 2026.
- **Butlin, Long et al. 2023** — the checklist we quantify. **Schartner et al. 2015** — precedent for our shuffle-surrogate LZ normalization. **Tononi/IIT** — purists assign feedforward systems φ ≈ 0 a priori; we take the clinician's route (PCI as the empirical proxy), and the autoregressive loop is a genuine recurrence (Section 7).

---

## 3. Methods

### 3.1 One perturbation engine, three analysis heads

All three indices share a single perturbation engine (`candle/engine.py`), so cross-index comparisons are never confounded by protocol differences. **Pulse:** an additive, transient vector injection into the residual stream at layer ℓ = round(0.4 · n_layers), last prompt token, applied during the prompt forward only — it persists downstream solely through the network's own computation and the KV cache. Directions are covariance-matched (sampled from N(0, C), C estimated from clean activations at the pulse layer, unit-normalized); magnitude is k × (median residual L2 norm at the pulse layer), so k is dimensionless and comparable across models. **Traces:** residual stream after every block for the pulse token plus 63 generated tokens (`[n_layers, 64, d_model]`), greedy decoding, clean and perturbed alike. Determinism is hard-gated: two identical clean runs must produce bitwise-identical traces before any Δ is trusted (Appendix E collects this and every other correctness gate). **Null:** per Casali, significance is judged against sham pulses at sub-threshold magnitude; the response threshold θ(ℓ, τ) is the 99th percentile of sham |Δ| per (layer, offset) cell.

### 3.2 LLM-PCI

Per trial: Δ[ℓ, τ] = ‖h_pert − h_clean‖₂; binarize B = 1 iff Δ > θ(ℓ, τ); LZ76 complexity on B; normalize. Two normalizations carry the results: **PCI_ss** (complexity relative to shuffled surrogates matched in size and density, so estimator bias cancels; iid noise ≈ 1.0 at any size) and **PCI_cg** (Casali's normalization after subsampling every model to a common 6-row layer grid at matched relative depths). Extent mean(B) is always reported alongside, per the pre-registered sanity trap that PCI must not track response magnitude. Full estimator details — the raw-PCI variant, surrogate construction, and the significant-response gate that leaves PCI undefined when too few cells clear threshold — are in Appendix A.

### 3.3 ISI — Ignition Sharpness Index — the novel index

GNW's empirical signature is *ignition*: sub-threshold stimuli fade; supra-threshold stimuli trigger sudden, global broadcast. ISI measures dose-response nonlinearity: **E(k)** = fraction of significant cells in the late-and-distal region (τ > 8 and ℓ ≥ pulse layer + 4); **E_beh(k)** = 1 − token agreement between clean and perturbed continuations; 16 log-spaced k ∈ [0.01, 8], 20 trials each. E vs. ln k is fit with a 4-parameter logistic — exactly the Hill equation; **ISI = the Hill coefficient n**, **k_mid** = the ignition threshold. Two corrections were forced post-hoc and are used throughout. First, the pre-registered logistic-vs-linear ΔAIC is a straw man — E is bounded, so it detects boundedness, not cooperativity; the honest test is against the strictly nested **Hill n = 1** model (graded saturation): ignition requires **ΔAIC_hill > 2 and a bootstrap CI on n excluding 1 from below** (Appendix F quantifies the corpus-wide flip this correction caused). Second, greedy decoding is itself an ignition-shaped nonlinearity (one flipped token cascades), so we rerun k-sweeps under the TIH-style **KV-clamp** (Section 3.4), teacher-forcing the clean token stream; only nonlinearity surviving the clamp is genuinely internal. Trial-level bimodality tests — the sharper GNW criterion — appear with their results in Section 5.5, and ignition **latency** (first τ at which any distal layer activates) is logged as the transformer analog of the late-P3b question.

### 3.4 TIH — Temporal Integration Horizon

How long a perturbation of *internal* state influences future computation beyond what is recoverable from the visible context. The **KV-clamp** isolates the internal route: the pulse enters the KV cache, but every generation step teacher-forces the clean token stream, so the only carrier is internal KV state. Readout: **TIH₅₀** = τ at which next-token KL falls to half its τ = 1 value. The clamped-vs-unclamped gap quantifies internal vs. output-laundered temporal integration. Correctness checks — the zero-pulse clamp gate and the "KV lobotomy" exactness check — are in Appendix E.

### 3.5 Models, prompts, anesthesia

Pythia ladder — 70M (6 layers), 410M (24), 1.4B (24), 2.8B (32) — plus **random-init-410m** (same architecture, untrained) as the structure-without-function control. For P5, three base/instruct pairs: Qwen2.5-7B (2024), Granite-4.1-8B (2026), Qwen3.5-9B (2026, hybrid DeltaNet/attention); instruct prompts chat-templated. 20 fixed-seed mixed-register prompts, 20 trials per condition, T = 64; all CIs are 95% bootstrap over prompts. The anesthesia ladder (`candle/anesthesia.py`: graded attention-head dropout and sliding-window context amnesia on pythia-410m; correctness gates in Appendix E) supplies the dose-response validation. All runs on single-GPU HF Jobs; total GPU spend for every number in this report ≈ $15.30, and every post-hoc control re-derives from archived per-trial artifacts on CPU.

---

## 4. Our hypotheses and the verdicts

Predictions P1–P7 were written into `PLAN.md` before any data were collected; a post-hoc soundness review (`PLAN_soundness_review.md`) then revised three first-pass verdicts. We report the failures as failures — a harness whose first-pass numbers all survived its own audit would be the more suspicious object.

- **P1** (LLM-PCI increases monotonically with Pythia scale): **fails** — and so does our published inversion of it: the cross-scale ordering is a layer-count artifact in both directions; retracted (§5.1).
- **P2** (random-init model floors PCI): **fails as stated** — untrained ≠ noise; training is visible in between-depth differentiation and the tuple's pattern (§5.1).
- **P3** (anesthesia reduces PCI dose-dependently): **supported** — dose-dependent decline in both arms, in the clinical complexity-down direction (§5.4).
- **P4** (larger models show sigmoidal E(k); tiny and random-init do not): **partly** — 1.4B/2.8B ignite under the honest baseline, free-running and KV-clamped; 410M unresolved in both protocols; random-init is sharp but mis-thresholded, so sharpness alone does not discriminate (§5.2).
- **P5** (base vs. instruct models differ in ignition threshold): **supported in direction** — internal shift ~3× under KV-clamp, not the published 10–30× (§5.5).
- **P6** (TIH grows with scale; random-init ≈ 0–1 tokens): **partly** — grows 70M → 410M then saturates at ≈ 6 tokens; random-init floors on absolute influence (§5.3).
- **P7** (KV lobotomy collapses TIH to ≈ 0): **holds exactly — by construction**; a correctness check on the clamp implementation, not evidence about the model (Appendix E, Figure 3).

---

## 5. Results

### 5.1 LLM-PCI: the cross-model ordering is a layer-count artifact; the within-architecture contrasts survive

![Figure 1: LLM-PCI across Pythia scale](figures/pci_scale_curve.png)

**Figure 1:** PCI_ss and PCI_cg scale curves with the random-init control band, over per-model evoked-response significance maps.

Our first pass read the falling PCI_ss ladder as an informative failure of P1. **A fixed-matrix-size control retracts that claim**: an iid-noise control with identical statistical content scores differently at different layer counts, so most of the native-L slope is estimator bias — and rescored on a common 6-layer grid at matched relative depths the ordering *flips sign*, with the three trained models above 70M flat within CI. And because deeper models also have more adjacent layers over which to be genuinely redundant — a size effect on the *content* as well as the estimator — no control fully fixes the comparison, so **we make no directional cross-scale claim in either direction.** The full forensics — the control's behavior, the flipped ladder, and the 70M floor guard — are in Appendix B.

What survives is within-architecture. Random-init-410m scores PCI_ss 0.507 [0.485, 0.527] vs. trained-410m's 0.536 [0.499, 0.571] — indistinguishable, and far from the noise value 1.0: **an untrained transformer's evoked response is genuinely structured**, because residual streams and attention propagate a pulse coherently regardless of training; shuffled surrogates, not random weights, are the true complexity floor. Training dissociates elsewhere: on **extent** (0.062 vs. 0.026 — the untrained net spreads the pulse 2.4× more broadly, which also satisfies the sanity trap that PCI not track magnitude); on **response character** (a dense global transient vs. selective, layer-specific sustained structure); and on the **common-grid contrast** — same architecture, depth, and matrix shape, so no size confound in either direction — where trained exceeds random-init by **+0.174 [0.096, 0.263]**, versus a near-null +0.037 at native L. **Training adds between-depth differentiation that random propagation lacks.**

This is the honest reading of the clinical analogy: **clinical PCI compares states within one brain**, and the two comparisons of that shape — trained vs. untrained at matched depth, and the anesthesia ladder — both survive. The cross-model scaling ladder was always the speculative extension, and it is the part the control breaks.

### 5.2 ISI: trained large models ignite — with an inverted latency signature

![Figure 2: ISI dose-response across Pythia scale, free-running vs KV-clamped](figures/isi_pythia_free_vs_clamped_dose_response.png)

**Figure 2:** Internal broadcast extent E(k) with logistic fits, (a) free-running (`isi-full-1`) vs. (b) KV-clamped (`isi-clamped-pythia-1`: same prompts, doses, and direction seeds, teacher-forced clean tokens); (c) distal-arrival latency under the clamp (5 models × 16 magnitudes × 20 prompts × 20 trials per protocol). Each protocol is binarized against its own sham null, so levels are comparable within a panel, not across (a)/(b). Clamped caveats: 410M's fitted midpoint falls off the dose grid (unresolved), and 70M's six layers force the shallow-model distal-region fallback.

Under the honest verdict rule — ΔAIC_hill > 2 against the nested n = 1 model and a bootstrap CI on n excluding 1 from below — the two largest models ignite decisively (free-running Hill n ≈ 3.3 and 3.6, ΔAIC_hill > +40); pythia-410m shows evidence that n ≠ 1 but leaves the direction unresolved, while pythia-70m and random-init-410m are graded on this channel. Per-model fits with bootstrap CIs, for both protocols, are tabulated in Appendix C.

The top of the ladder holds decisively: 1.4B and 2.8B show sub-threshold silence across two decades of dose, then steep threshold-gated recruitment — and **the ignition threshold is shared, k_mid ≈ 1.9–2.0 × the median residual norm for every trained model from 410M up**. What scale changes free-running is *how much* ignites (amplitude 0.010 → 0.115 → 0.269). The KV-clamped rerun (Figure 2b) keeps the first half of that sentence and takes back most of the second. The gate survives with the cascade severed — 1.4B and 2.8B still ignite decisively (Appendix C) at a threshold still shared between them (k_mid ≈ 0.78–0.82 against the clamped run's own sham null) — but **the amplitude ladder flattens: clamped, 1.4B and 2.8B broadcast almost identically (0.68 vs. 0.73)**. Much of the free-running amplitude growth is therefore the cascade route — bigger models diverging harder once their own text changes — not wider internal broadcast; the same protocol artifact that inflated P5 (Section 5.5) was quietly steepening this ladder too. Free-running, 410M is "direction unresolved" (n CI straddles 1) and 70M flat, as pre-registered; clamped, 410M's midpoint runs off the dose grid (unresolved again) while 70M fits only a marginal n ≈ 1.2 on the shallow-fallback distal region — thin evidence either way at the bottom of the ladder.

Random-init was supposed to be the second negative control, and on sharpness it is not: its behavioral channel clears the honest bar outright (n = 2.10 [1.55, 3.06], ΔAIC_hill +26), reproduced on a separately run re-initialized Qwen3 ladder (`results/isi_qwen3_analysis.md`). **A high Hill coefficient is not, by itself, evidence of a trained broadcast mechanism.** What dissociates is where the curve sits: random-init ignites at k_mid = 0.23 [0.11, 0.46] free-running and 0.10 clamped — an order of magnitude below the trained threshold in both protocols — and under the clamp it floods to near-total spread (amplitude ≈ 1.0, above the trained models' 0.68–0.73; Figure 2b). An untrained network *leaks* any perturbation into diffuse spread; a trained network *gates*, absorbing pulses up to its threshold and then committing globally — and selectively, recruiting less than the untrained net's everything-everywhere flood. **The threshold is what training installs; the Hill coefficient must never be reported alone.** E_beh(k) tracks E(k) closely, but under free-running decoding ≥ 90% of behavioral broadcast is the model reading its own outputs (Section 5.5), so it confirms the internal event has behavioral consequences and little more.

**The inverted latency.** The biological GNW signature is *late* ignition — a delayed (~300 ms, P3b) nonlinear wave. The transformer shows the opposite (Figure 2c): supra-threshold pulses reach the distal region at **latency 0**, within the pulse token's own forward pass (the feedforward sweep), while *sub*-threshold pulses are the ones that arrive late (τ ≈ 15–26) and stochastically, lingering in the KV cache and occasionally recruiting distal computation. This is not a cascade artifact — the inversion is unchanged with the autoregressive route severed, on the clamped Pythia rerun itself (Figure 2c) and on the KV-clamped Qwen3 ladder. Transformers ignite **sharply in extent but with no delayed P3b-style late wave**, an inversion of the biological ordering (Section 6.2).

### 5.3 TIH: the internal memory horizon is short and saturating; long-range memory is laundered through the page

![Figure 3: TIH decay curves, clamped vs unclamped vs lobotomy](figures/tih_decay.png)

**Figure 3:** Per-model mean KL(τ) and D(τ), log scale: unclamped vs. clamped vs. the KV-lobotomy (correctness gates: Appendix E).

Isolated from the visible context, a k = 1.0 pulse's behavioral influence halves within a handful of tokens: clamped TIH₅₀ grows 3.8 → 7.4 [4.7, 10.7] from 70M to 410M, then **saturates** at 5.8 for both larger models — the internal temporal-binding axis does not deepen with parameter count. Random-init floors on absolute influence: none of its 400 clamped trials clears the 0.01-nat gate (KL₁ ≈ 7 × 10⁻⁵).

The headline is the clamped–unclamped gap. Free-running, the perturbation's apparent memory never decays — it **compounds**, KL climbing to ≈ 10–12 nats by τ = 63, TIH₅₀ censored for every model. Clamped, the same pulse sits two-plus orders of magnitude lower and halves within ~4–7 tokens. **Nearly all long-range perturbation memory in a free-running transformer is laundered through the model's own emitted tokens — memory via the page, not the mind** (which also explains Section 5.2's sub-threshold late arrivals, measured free-running).

### 5.4 Anesthesia dose-response: P3 holds for PCI; TIH is lesion-calibrated

![Figure 4: Anesthesia dose-response on pythia-410m](figures/anesthesia_dose_response.png)

**Figure 4:** PCI_ss, extent, ISI, and clamped TIH₅₀ per dose for both arms on pythia-410m: attention-head dropout p ∈ {0.1, 0.3, 0.5, 0.7} and sliding-window context amnesia w ∈ {32, 8, 2} (correctness gates: Appendix E).

Both arms produce a dose-dependent **decline** in PCI_ss with max-dose CIs disjoint from baseline — dropout 0.538 → 0.389 [0.359, 0.421] at p = 0.7 (−28%), amnesia → 0.374 [0.351, 0.396] at w = 2 (−30%; full dose grid in `results/anesthesia_analysis.md`) — with extent flat or non-monotone, so the decline is not a magnitude artifact. The direction is the clinical one: damaged models produce *more* stereotyped, compressible evoked responses, moving away from the noise value 1.0 — mirroring anesthesia's low-complexity stereotyped wave in TMS-EEG, not naive randomization. This ladder is also the one comparison shaped exactly like the clinical recipe — one model, one layer count, graded intervention — and is therefore immune to the cross-model finite-size confound (§5.1).

TIH delivers the strongest validation result. Under context amnesia, clamped TIH₅₀ collapses **onto the lesion parameter itself**: baseline 15.9 → w = 8: 7.9 [4.7, 9.6] → w = 2: 1.7 [1.6, 2.1] — the measured horizon equals the range the attention mask permits, so the relay route through intermediate tokens carries almost nothing. Under head dropout, TIH shows **no systematic change at any dose**: killing up to 70% of heads degrades the complexity of the evoked response while leaving the persistence of internal state intact. And unclamped TIH₅₀ stays censored under every condition except w = 2: output-laundered memory survives all damage short of the model losing sight of its own recent outputs. Dropout moves PCI but not TIH; amnesia moves TIH in a lesion-calibrated way (with a moderate secondary PCI effect that keeps this short of a textbook double dissociation): **the tuple's response pattern identifies the lesion type**, which is what a multidimensional dashboard is for. ISI could not be adjudicated (the reduced dose grid cannot resolve ignition even at baseline).

### 5.5 P5: instruct tuning lowers the internal ignition threshold ~3× — not the order of magnitude the free-running protocol showed

![Figure 5: Base vs instruct clamped ignition dose-response, Qwen2.5-7B pair](figures/isi_qwen25_clamped_dose_response.png)

**Figure 5:** KV-clamped dose-response, Qwen2.5-7B base vs. instruct (`isi-clamped-qwen-1`): (a) clamped mechanistic E(k) with fitted ignition thresholds; (b, c) clamped vs. unclamped E(k) per model — the cascade's contribution is the gap between the curves; (d) instruct per-trial E at its threshold dose, bimodal unclamped but graded clamped (§5.5.1).

Free-running, this pair was our first-pass headline: an instruct/base threshold ratio of **0.029**, an order-of-magnitude collapse. Under the honest Hill baseline the free-running run supports no ignition claim at all, so everything below is from the KV-clamped rerun (`isi-clamped-qwen-1`: same prompts, doses, and direction seeds, teacher-forced clean tokens, own sham null). On the clamped mechanistic readout both models ignite decisively — the two strongest cells in the entire ISI corpus under the honest baseline — with the instruct model's fitted threshold at **k_mid = 0.200** against the base model's **0.618** (full fits in Appendix C).
Four things follow. **(1)** The mean-curve nonlinearity is not the cascade: clamped, both models keep decisively sigmoidal E(k). **(2)** P5 survives at about a tenth of its published magnitude: the clamped instruct/base threshold ratio is **0.323 [0.242, 0.422]** — a ~3× reduction, CI excluding 1. **(3)** The sharpness ordering *reverses*: clamped, instruct is significantly sharper (ΔISI +0.80 [0.24, 1.33]) and broadcasts wider (Δamp +0.18). **(4)** The base model's apparent ignition-resistance under the free-running protocol was a null artifact of near-tie greedy decoding — its sham "null" was itself a cascade, inflating the binarization threshold θ and suppressing E everywhere (forensics in Appendix F; §7 generalizes the point). The clamp also quantifies behavioral self-feeding: a k = 8 pulse changes only ~5.6% of the instruct model's own argmax choices against ~89–98% divergence unclamped, so **≥ 90% of unclamped "behavioral broadcast" is the model reading its own outputs**. (Clamped and unclamped are binarized against different sham nulls, so cross-condition ratios are indicative only; the within-condition base-vs-instruct comparisons — what P5 asks — are clean.)

**Replications.** The direction replicates on Granite-4.1-8B and Qwen3.5-9B under the free-running protocol only (Appendix F).

#### 5.5.1 Trial-level all-or-none: the base model has it; the instruct model does not

A sigmoidal *mean* curve cannot establish ignition: a threshold applied to a linear system with heterogeneous per-cell gains also averages to a sigmoid (E(k) traces the CDF of crossing doses). Dehaene's ignition evidence rests on **single-trial all-or-none bimodality**, and we tested it directly on per-trial E at each dose (methods, per-prompt breakdown, and guards in Appendix D). The result is a dissociation opposite to the mean curves. Unclamped, the instruct model is strongly bimodal at its midpoint (dip p < 10⁻⁴) — but that vanishes under clamp (p = 0.19–0.46): **it was the argmax avalanche.** Clamped, the *base* model is the all-or-none one (dip p ≤ 0.013 pooled, modes 0.28 vs. 0.91), while the instruct model — the steepest mean curve in the corpus — transitions gradedly. **"Sharper on average" is not "all-or-none per trial"**: instruct tuning lowers the gate and steepens the average response while making individual trials *less* categorical. Any claim that a model "shows GNW ignition" should say which of the two it means, and should have severed the decoder before saying either.

---

## 6. Discussion

### 6.1 What the tuple says about degree

Read as degree, the tuple offers less monotone structure than our first pass claimed. PCI contributes no adjudicated cross-scale direction. Ignition contributes the **gate**: a threshold shared across trained models in both protocols — but the free-running 27-fold amplitude growth behind it flattens under the clamp (1.4B ≈ 2.8B internally), so "scale recruits more workspace" is largely a property of the model-plus-decoder system, not the internal broadcast. The internal temporal horizon contributes a flat line, with the "extended present" beyond ~4–7 tokens carried by the page. And training installs the gate's *location*, not its steepness — random-init matches trained models on the Hill coefficient but ignites at a 10× lower threshold and floods indiscriminately: what training adds is *selectivity about when to broadcast*. What the tuple does well is discriminate *within* an architecture — trained vs. untrained, base vs. instruct, intact vs. lesioned — which the anesthesia ladder validates. The data establish the structure and its gradations; nothing in them assigns that structure a valence, and no reading of the tuple supplies one.

### 6.2 Ignition without a late wave

The ISI results split the GNW ignition signature into three components, and a transformer satisfies them selectively. **The nonlinearity** — threshold-gated, cooperative, global recruitment — is satisfied, but only measured with the decoder severed and against a nested baseline. **The all-or-none trial structure** is satisfied in the base model and not its instruct twin, though the twin's mean curve is steeper. **The temporality is inverted**: biological ignition is *late* because recurrent loops must amplify a stimulus over hundreds of milliseconds; the transformer's supra-threshold broadcast is instantaneous (depth is traversed in one forward pass) and its only slow, loop-mediated component is *sub*-threshold leakage. Checklist items like "global broadcast / ignition" are therefore **satisfiable in extent while unsatisfied in mechanism-relevant dynamics** — and the late wave is arguably not incidental: in GNW theory the delay is the signature of the recurrent amplification that makes broadcast selective. The transformer achieves selectivity by other means (the trained gate at k_mid), which is either an alternative implementation of the same functional role or a demonstration that the checklist under-specifies the theory. Either way, dose-response measurement — not existence probing — is what exposed the difference.

### 6.3 Post-training moves the gate

The two ignition experiments yield a two-knob picture: pretraining scale leaves the threshold fixed (and grows amplitude mostly through the decoding loop — the clamped Pythia amplitudes nearly coincide); post-training moves the **threshold itself** — by ~3× where measured internally. In GNW terms a lower gate means smaller internal events become globally available — speculatively consistent with Gurnee et al.'s finding that post-training installs the Assistant's point of view in the workspace. Nothing in our data assigns a *valence* to threshold location. The finding is the pre-registered headline-if-true — the first dose-response evidence that RLHF-style tuning changes a global-workspace dynamical parameter, measured causally on open weights — currently a ~3× effect measured with the decoder severed in one pair. Replicating the clamped protocol on a second pair (~$1–2 of GPU time) is the single highest-value next run.

### 6.4 Memory on the page vs. memory in the mind

The clamped–unclamped gap puts a number on the sprint's unit-of-concern question: the system with long temporal reach is the model *plus its decoding loop* — sever the loop's external channel and the internal carrier fades within ~4–7 tokens. A transformer's "extended present" is overwhelmingly an extended *page*: state reconstructed each step from self-produced text. Theories that treat temporal binding as consciousness-relevant must decide whether externally looped state counts — the extended-mind question — and CANDLE assigns the two candidate answers different values (censored beyond 64 tokens vs. ≈ 4–7). The same clamped traces hold the complementary dissociation: in trained ≥ 410M models the final-layer imprint D(τ) never decays — it settles at ≈ 0.23–0.32 × baseline norm by τ = 1 and holds through τ = 63 while behavioral influence fades to hundredths of a nat. Internal state that persists indefinitely after behavior has fully recovered, invisible to any behavioral or self-report probe, is the sprint's Track-3 point in miniature — and the converse of the persona confound this harness was designed to route around.

---

## 7. Limitations

**Necessary conditions are not evidence either way.** The structure we measure can be present in systems that are not conscious and absent in ones that are, so no index value is evidence in either direction on its own — a point the random-init control makes concrete (§5.2).

**The three theory mappings are not equally grounded.** (1) **LLM-PCI, strongest**: the actual clinical recipe ported step for step, with established human validity — but that validity attaches to *within-system* comparison, so the anesthesia ladder inherits it and the retracted cross-model ladder never did. (2) **ISI, strong only via the corrected protocol**: GNW makes a genuine quantitative prediction, but the measurement is faithful to it only with the token cascade severed and the verdict resting on single-trial bimodality; ISI as originally specified is not a test of GNW ignition, and the corrected version has been run on one pair. (3) **TIH, loosest**: no consciousness theory makes a quantitative prediction about KV persistence — it is our most technically solid index (exact clamp, exact lobotomy, lesion-calibrated) with the weakest theoretical warrant.

**The null is not a null — the largest open hole.** In a deterministic system a k = 0.01 sham pulse is a small *dose*, not noise, so θ is a function of an arbitrary constant inherited by every binary matrix. The cost is real: the Qwen2.5 base model's sham "null" flipped 39% of its own tokens, which cost the P5 headline an order of magnitude. A sham-magnitude sensitivity sweep is the highest-priority open item; and a correlation-aware significance gate would reject most trials in every condition — these evoked responses are only marginally above their own sham null. Neither point invalidates the within-condition comparisons the report leans on; both bound the absolute weight any single index value can carry.

**Coverage is uneven.** The cascade control exists for one base/instruct pair plus the Pythia ladder, and ISI is unvalidated under graded degradation; "post-training lowers the workspace gate ~3×" is a one-pair result. Protocol scope: one pulse site (0.4 · depth), one direction family, greedy decoding, T = 64, one primary model family.

**Unit of measurement.** The measured entity is the *model-plus-decoding-loop* under a fixed prompt battery — and the clamped/unclamped gap makes the entity-dependence quantitative: the same perturbation's memory differs by two-plus orders of magnitude depending on which entity is scored, so any index of temporal structure must declare which it is scoring.

## References

- Bayne, T., Hohwy, J., & Owen, A. M. (2016). Are there levels of consciousness? *Trends in Cognitive Sciences*, 20(6), 405–413.
- Butlin, P., Long, R., et al. (2023). Consciousness in Artificial Intelligence: Insights from the Science of Consciousness. *arXiv:2308.08708*.
- Casali, A. G., et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. *Science Translational Medicine*, 5(198), 198ra105.
- Dehaene, S., & Changeux, J.-P. (2011). Experimental and theoretical approaches to conscious processing. *Neuron*, 70(2), 200–227.
- Gurnee, W., Sofroniew, N., Pearce, A., Piotrowski, M., Kauvar, I., Chen, R., Soligo, A., Bogdan, P., Ong, E., Wang, R., Thompson, B., Abrahams, D., Kantamneni, S., Ameisen, E., Batson, J., & Lindsey, J. (2026). Verbalizable Representations Form a Global Workspace in Language Models. *arXiv:2607.15495* (July 16, 2026). https://arxiv.org/abs/2607.15495
- Lindsey, J. (2025). Emergent Introspective Awareness in Large Language Models. *Transformer Circuits Thread* (October 2025). https://transformer-circuits.pub/2025/introspection/index.html (also *arXiv:2601.01828*)
- Ugail, H., & Howard, N. (2026). Dynamical Systems Analysis Reveals Functional Regimes in Large Language Models. *arXiv:2601.11622* (January 11, 2026). https://arxiv.org/abs/2601.11622
- Kaspar, F., & Schuster, H. G. (1987). Easily calculable measure for the complexity of spatiotemporal patterns. *Physical Review A*, 36(2), 842–848.
- Oizumi, M., Albantakis, L., & Tononi, G. (2014). From the phenomenology to the mechanisms of consciousness: IIT 3.0. *PLoS Computational Biology*, 10(5), e1003588.
- Schartner, M., et al. (2015). Complexity of multi-dimensional spontaneous EEG decreases during propofol induced general anaesthesia. *PLoS ONE*, 10(8), e0133532.

---

## Appendix A — PCI estimator details

Three normalizations were computed per trial, on the binary matrix B produced by §3.2's pipeline (LZ76 via a unit-tested Kaspar–Schuster implementation):

- **Raw PCI** — Casali's source normalization applied directly. Usable within-model only: it carries a strong finite-size bias across layer counts, which is what broke the cross-model ladder (Appendix B).
- **PCI_ss** — c(B) / mean c(shuffled B). Numerator and surrogate share matrix size and activation density, so estimator bias cancels; iid noise scores ≈ 1.0 at any size, and values below 1 mean the evoked response is *more compressible* than chance (Schartner et al. precedent).
- **PCI_cg** — Casali PCI after subsampling every model to a fixed 6-row layer grid at matched relative depths, so all models are scored on identically shaped matrices.

A post-hoc **significant-response gate** ports Casali's precondition: PCI is undefined when the suprathreshold-cell count falls below a binomial criterion, because the H(p) normalization otherwise blows up as extent → 0. This gate is what flags the pythia-70m point as mostly floor (Appendix B).

## Appendix B — The fixed-matrix-size control that retracted the PCI scaling claim

Our first pass read the falling native-L PCI_ss ladder (0.536 → 0.426, rho = −1.00) as an informative failure of P1: scale making evoked responses more stereotyped. The control (`results/pci_subsampled.md`) breaks that reading twice over:

1. **The estimator is size-dependent.** An iid-noise control with identical statistical content scores differently at different layer counts, so most of the native-L slope is estimator bias, not physiology.
2. **The ordering flips under matched size.** Rescored on a common 6-layer grid at matched relative depths, PCI_ss runs 0.791 → 0.917 → 0.932 → 0.937 (70M → 2.8B) — the opposite sign — with the three trained models above 70M flat within CI. The only reliable step at matched matrix size is 70M vs. everything else, and the floor guard (`results/pci_floor_guard.md`) shows even the 70M point is mostly the significant-response floor (Appendix A), not signal.

Nor can subsampling fully repair the comparison: deeper models have more adjacent layers over which to be genuinely redundant — a size effect on the *content* as well as the estimator. Hence the main text's verdict: no directional cross-scale claim in either direction.

## Appendix C — Hill fit tables

All values are E(k) fits, mean [95% bootstrap CI over prompts]. Verdict rule: ignition requires ΔAIC_hill > 2 against the nested n = 1 (graded saturation) model *and* a bootstrap CI on n excluding 1 from below.

**Pythia ladder, free-running (`isi-full-1`):**

| Model | Hill n | ΔAIC_hill | k_mid | Amplitude | Verdict |
|---|---|---|---|---|---|
| pythia-70m | 0.85 [0.09, 196] | −2.0 | — | — | graded |
| pythia-410m | 1.66 [0.82, 3.09] | +4.5 [−2.0, +20.9] | ≈ 1.9–2.0 | 0.010 | unresolved (n ≠ 1 but direction open) |
| pythia-1.4b | 3.31 [2.49, 4.85] | +46.3 [25.1, 61.5] | ≈ 1.9–2.0 | 0.115 | **ignites** |
| pythia-2.8b | 3.64 [3.06, 4.84] | +42.1 [29.1, 55.2] | ≈ 1.9–2.0 | 0.269 | **ignites** |
| random-init-410m | 1.36 [1.17, 3.07] | +1.8 [−1.2, +25.7] | 0.23 [0.11, 0.46] | — | graded (internal channel) |

Random-init's *behavioral* channel clears the bar outright: n = 2.10 [1.55, 3.06], ΔAIC_hill +26 — the sharpness-without-training result of §5.2, reproduced on a re-initialized Qwen3 ladder (`results/isi_qwen3_analysis.md`).

**Pythia ladder, KV-clamped (`isi-clamped-pythia-1`; own sham null):**

| Model | Hill n | ΔAIC_hill | k_mid | Amplitude | Verdict |
|---|---|---|---|---|---|
| pythia-70m | 1.21 [1.06, 1.37] | — | — | — | marginal (shallow-model fallback region) |
| pythia-410m | — | — | off dose grid | — | unresolved |
| pythia-1.4b | 2.36 [2.13, 2.67] | +52.7 | ≈ 0.78–0.82 | 0.68 | **ignites** |
| pythia-2.8b | 1.85 [1.69, 2.06] | +38.2 | ≈ 0.78–0.82 | 0.73 | **ignites** |
| random-init-410m | — | — | 0.10 | ≈ 1.0 | floods (near-total spread) |

**Qwen2.5-7B pair, KV-clamped (`isi-clamped-qwen-1`) — the two strongest cells in the ISI corpus:**

| Model | Hill n | ΔAIC_hill | k_mid | Amplitude |
|---|---|---|---|---|
| base | 1.71 [1.30, 2.13] | +64.3 | 0.618 [0.469, 0.83] | 0.725 |
| instruct | 2.52 [2.32, 2.85] | +117 | 0.200 [0.171, 0.229] | 0.910 |

Derived contrasts (§5.5): threshold ratio instruct/base 0.323 [0.242, 0.422]; ΔISI +0.80 [0.24, 1.33]; Δamplitude +0.18.

## Appendix D — Trial-level bimodality: methods and per-prompt detail

Per-trial E at each dose is tested for all-or-none structure two ways, pooled and per prompt (`scripts/analyze_bimodality.py`): Hartigan's dip test, and a 1-vs-2-component Gaussian mixture ΔBIC. Headline calls appear in §5.5.1; the per-prompt detail behind the clamped base-model call: 65–90% of prompts individually significant at threshold doses, with modes at E ≈ 0.28 and 0.91.

Guards: (1) low-k zero-inflation at the binarization threshold — a mass of exact zeros with a small positive tail — is a thresholding artifact and is not counted as bimodality; (2) per-prompt significant fractions agree with the pooled calls throughout, so no pooled call rests on a minority of prompts.

## Appendix E — Validity gates and correctness checks

All gates are bitwise assertions run inside the jobs, before any statistic is computed.

- **Determinism gate** (every protocol): two identical clean runs must produce bitwise-identical traces before any Δ is trusted.
- **Zero-pulse clamp gate** (TIH and all clamped ISI runs): a KV-clamped row with zero pulse must reproduce the free-running clean trace bitwise — passed on all 100 (model, prompt) pairs in the TIH corpus.
- **KV lobotomy / P7** (Figure 3): masking attention to positions ≤ the pulse token collapses clamped influence to ≈ 0 *exactly*. After clamping, the masked KV entries are the only causal route, so P7 holds by construction — it is a correctness check on the clamp implementation, not evidence about the model, and is scored as such in §4.
- **Anesthesia wrapper gates** (Figure 4): both lesion wrappers reproduce the unlesioned model bitwise at zero dose, in both arms, so dose-response curves start from a verified baseline.
- **Bimodality guards**: Appendix D.

## Appendix F — Free-running-only results and protocol history

Findings quarantined here are real observations under the *un*corrected protocol; none is quotable against the clamped numbers in the main text.

- **The pre-registered ΔAIC straw man, corpus-wide.** The pre-registered logistic-vs-linear statistic had called 35 of 36 result cells ignition-like; the nested Hill n = 1 baseline keeps 21, with every flip toward graded saturation (`results/isi_hill_baseline.md`). This is the §3.3 correction's motivation and its cost.
- **The Qwen2.5 base-model null artifact.** At sham dose the base model already flips **39% of its own continuation tokens** under near-tie greedy decoding, so its "null" is itself a cascade — inflating the binarization threshold θ and suppressing E everywhere. This is what manufactured the published free-running threshold ratio of 0.029 (an order of magnitude below the clamped 0.323) and the base model's apparent ignition-resistance; it is also the concrete instance behind §7's "the null is not a null."
- **Base/instruct replications.** Granite-4.1-8B and Qwen3.5-9B replicate the *direction* of the threshold shift under the free-running protocol only (`results/`); their magnitudes inherit the cascade inflation above and are not quotable against the clamped ~3×.
