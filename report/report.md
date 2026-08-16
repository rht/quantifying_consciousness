# CANDLE: Quantifying Degrees of Consciousness-Relevant Structure in Open-Weight Language Models

**Consciousness-Adjacent Numerical Diagnostics for Language-model Evaluation**

*Apart Research Digital Minds Sprint, August 14-16, 2026. Tracks 3 (Introspection & internal states, via mechanistic ground truth) and 6 (Open/Novel).*

Code: `candle/` in this repository. Every number reproduces from ≈ $15.30 of total GPU time (Section 9).

---

## Abstract

Interpretability work has established that consciousness-relevant computational structures *exist* inside large language models — most prominently Anthropic's July 2026 finding of a causally privileged global workspace ("J-space") in Claude. What no one has measured is how such structures **scale**. CANDLE is a perturbational measurement harness that ports the logic of clinical consciousness metrics to transformer internals: a single causal-perturbation engine (transient residual-stream pulses, sham-pulse nulls, bitwise-deterministic traces) feeding three indices — **LLM-PCI** (a faithful port of Casali et al.'s Perturbational Complexity Index), **ISI** (Ignition Sharpness Index, a novel dose-response measure of GNW-style ignition), and **TIH** (Temporal Integration Horizon, a KV-cache persistence measure of temporal binding). We apply the harness across the Pythia scale ladder (70M–2.8B) plus a random-init control and three base/instruct pairs, with all seven pre-registered predictions adjudicated and a post-hoc soundness review reported in full.

Six findings, several correcting our own first pass. (1) The cross-scale PCI ordering is a layer-count artifact in both directions; we retract it, while the within-architecture contrasts survive. (2) Ignition is real under the honest nested Hill n = 1 baseline and a KV-clamped protocol, but a high Hill coefficient alone does not separate trained from untrained models — threshold and amplitude do. (3) Ignition's temporal profile is inverted relative to biology: sharp in extent, no delayed late wave. (4) The genuinely internal memory horizon is ~4–7 tokens and scale-saturating; nearly all long-range memory is laundered through the model's own emitted tokens. (5) Instruct tuning lowers the *internal* ignition threshold ~3×, not the 10–30× the free-running protocol showed. (6) Trial-level all-or-none ignition belongs to the *base* model; the instruct model is sharper on average but graded per trial.

---

## 1. Introduction and motivation

### 1.1 Framing assumption: degree, not existence

This report adopts, openly, a working philosophical assumption: **current large language models are already conscious to some nonzero degree, and the scientifically tractable question is the degree**. Under this premise, the job of measurement is what it is in clinical neuroscience — to quantify how much of the *structure that consciousness theories treat as constitutive or necessary* a system realizes, and how that quantity varies with interventions (scale, training, degradation). A reader who rejects the premise loses nothing operational: every index is defined, computed, and validated without it, and the fallback interpretation — necessary-condition probes for the dynamical signatures consciousness theories require, licensing no claim about phenomenality — remains fully available (Section 7). Outside this subsection and the Discussion, the indices measure **consciousness-relevant structure**.

### 1.2 The gap: existence is established; scaling is unmeasured

Anthropic's July 2026 J-space work found a compact, causally privileged, broadcast-like workspace in Claude — establishing that a core GNW-style structure *exists* in one closed frontier model; the 2025 concept-injection work probed introspection on a single model. **Nobody has measured how these consciousness-relevant signatures scale with parameter count.** If degree is the question, scaling curves are the first-order data — and they require open weights, controlled model families, and indices designed for cross-model comparison. Our Pythia sweep (identical architecture family and training data, 70M → 2.8B, plus an untrained control) targets exactly that gap — and one of this report's main results is how hard the target is: for PCI, models of different depth cannot be put on a common scale without the matrix size doing most of the work (Section 5.1).

### 1.3 From checklist to dashboard

Butlin, Long et al. (2023) turned the science of consciousness into a *checklist* of qualitative indicator properties for AI. CANDLE converts three of those indicators into **continuous, comparable, causally measured quantities**: integration-plus-differentiation (LLM-PCI), nonlinear global broadcast (ISI), and temporal binding (TIH) — measured by causal perturbation of internal activations, never by behavior or self-report. Self-report in LLMs is confounded by the persona; a residual-stream pulse cannot be gamed by the persona because the persona never sees it. We deliberately do **not** aggregate the indices into a single scalar: Bayne and colleagues argue that "levels of consciousness" may not be well-ordered, and our data agree — two defensible normalizations of the same PCI matrix order the models differently. The output of CANDLE is a tuple, and the *pattern* of the tuple carries information a scalar cannot.

---

## 2. Prior art and novelty

- **Casali et al. 2013** — the original PCI: TMS pulse → EEG → binarize against a null → Lempel-Ziv complexity, validated across wake/sleep/anesthesia/vegetative states. We port the *recipe*, not the vibe; to our knowledge no one has run the faithful pipeline on transformer residual streams as a cross-model index.
- **Ugail & Howard 2026 (arXiv:2601.11622)** — the closest prior art: a metastability metric on spontaneous activations under persistent weight damage in GPT-2-medium. We differ on all load-bearing choices: transient *activation* perturbation (the true TMS analog), *evoked-response* statistics against a matched null, and cross-model indices with a validation ladder.
- **Gurnee et al. 2026 (arXiv:2607.15495, J-space)** — motivation, not competition: workspace **existence** in one closed model, with no dose-response, threshold, or scaling. Dose-response ignition sharpness in LLMs has no prior art as of August 2026.
- **Butlin, Long et al. 2023** — the checklist we quantify. **Schartner et al. 2015** — precedent for our shuffle-surrogate LZ normalization. **Tononi/IIT** — purists assign feedforward systems φ ≈ 0 a priori; we take the clinician's route (PCI as the empirical proxy), and the autoregressive loop is a genuine recurrence (Section 7).

---

## 3. Methods

### 3.1 One perturbation engine, three analysis heads

All three indices share a single perturbation engine (`candle/engine.py`), so cross-index comparisons are never confounded by protocol differences. **Pulse:** an additive, transient vector injection into the residual stream at layer ℓ = round(0.4 · n_layers), last prompt token, applied during the prompt forward only — it persists downstream solely through the network's own computation and the KV cache. Directions are covariance-matched (sampled from N(0, C), C estimated from clean activations at the pulse layer, unit-normalized); magnitude is k × (median residual L2 norm at the pulse layer), so k is dimensionless and comparable across models. **Traces:** residual stream after every block for the pulse token plus 63 generated tokens (`[n_layers, 64, d_model]`), greedy decoding, clean and perturbed alike. Determinism is hard-gated: two identical clean runs must produce bitwise-identical traces before any Δ is trusted. **Null:** per Casali, significance is judged against sham pulses at sub-threshold magnitude; the response threshold θ(ℓ, τ) is the 99th percentile of sham |Δ| per (layer, offset) cell.

### 3.2 LLM-PCI (`candle/pci.py`)

Per trial: Δ[ℓ, τ] = ‖h_pert − h_clean‖₂; binarize B = 1 iff Δ > θ(ℓ, τ); LZ76 complexity on B (unit-tested Kaspar–Schuster implementation); normalize. Three variants: **raw PCI** (Casali's normalization; within-model only, strong finite-size bias across layer counts), **PCI_ss** (c(B) / mean c(shuffled B); numerator and surrogate share size and density so estimator bias cancels; iid noise ≈ 1.0 at any size; values below 1 mean the response is more compressible than chance), and **PCI_cg** (Casali PCI after subsampling every model to a fixed 6-row layer grid at matched relative depths). Extent mean(B) is always reported alongside, per the pre-registered sanity trap that PCI must not track response magnitude. A post-hoc **significant-response gate** ports Casali's precondition: PCI is undefined when the suprathreshold-cell count falls below a binomial criterion, because the H(p) normalization otherwise blows up as extent → 0 (Section 5.1).

### 3.3 ISI — Ignition Sharpness Index (`candle/isi.py`) — the novel index

GNW's empirical signature is *ignition*: sub-threshold stimuli fade; supra-threshold stimuli trigger sudden, global broadcast. ISI measures dose-response nonlinearity: **E(k)** = fraction of significant cells in the late-and-distal region (τ > 8 and ℓ ≥ pulse layer + 4); **E_beh(k)** = 1 − token agreement between clean and perturbed continuations; 16 log-spaced k ∈ [0.01, 8], 20 trials each. E vs. ln k is fit with a 4-parameter logistic — exactly the Hill equation; **ISI = the Hill coefficient n**, **k_mid** = the ignition threshold. Two corrections were forced post-hoc and are used throughout. First, the pre-registered logistic-vs-linear ΔAIC is a straw man — E is bounded, so it detects boundedness, not cooperativity; the honest test is against the strictly nested **Hill n = 1** model (graded saturation): ignition requires **ΔAIC_hill > 2 and a bootstrap CI on n excluding 1 from below**. Second, greedy decoding is itself an ignition-shaped nonlinearity (one flipped token cascades), so we rerun k-sweeps under the TIH-style **KV-clamp** (Section 3.4), teacher-forcing the clean token stream; only nonlinearity surviving the clamp is genuinely internal. Trial-level bimodality tests — the sharper GNW criterion — appear with their results in Section 5.5, and ignition **latency** (first τ at which any distal layer activates) is logged as the transformer analog of the late-P3b question.

### 3.4 TIH — Temporal Integration Horizon (`candle/tih.py`)

How long a perturbation of *internal* state influences future computation beyond what is recoverable from the visible context. The **KV-clamp** isolates the internal route: the pulse enters the KV cache, but every generation step teacher-forces the clean token stream, so the only carrier is internal KV state; an in-job gate asserts that a zero-pulse clamped row reproduces the free-run clean trace bitwise. Readouts: **TIH₅₀** = τ at which next-token KL falls to half its τ = 1 value, plus an exponential fit λ to D(τ). The clamped-vs-unclamped gap quantifies internal vs. output-laundered temporal integration; a "KV lobotomy" (masking attention to positions ≤ the pulse) serves as an exactness check.

### 3.5 Models, prompts, anesthesia

Pythia ladder — 70M (6 layers), 410M (24), 1.4B (24), 2.8B (32) — plus **random-init-410m** (same architecture, untrained) as the structure-without-function control. For P5, three base/instruct pairs: Qwen2.5-7B (2024), Granite-4.1-8B (2026), Qwen3.5-9B (2026, hybrid DeltaNet/attention); instruct prompts chat-templated. 20 fixed-seed mixed-register prompts, 20 trials per condition, T = 64; all CIs are 95% bootstrap over prompts. The anesthesia ladder (`candle/anesthesia.py`: graded attention-head dropout and sliding-window context amnesia on pythia-410m, with bitwise wrapper-correctness gates) supplies the dose-response validation. All runs on single-GPU HF Jobs; total GPU spend for every number in this report ≈ $15.30, and every post-hoc control re-derives from archived per-trial artifacts on CPU.

---

## 4. Pre-registered predictions and verdicts

Predictions P1–P7 were written into `PLAN.md` before any data were collected; a post-hoc soundness review (`PLAN_soundness_review.md`) then revised three first-pass verdicts. We report the failures as failures — a harness whose first-pass numbers all survived its own audit would be the more suspicious object.

| # | Prediction | Verdict |
|---|---|---|
| P1 | LLM-PCI increases monotonically with Pythia scale | **Fails** — and so does our published inversion of it: the cross-scale ordering is a layer-count artifact in both directions; retracted (§5.1) |
| P2 | Random-init model floors PCI | **Fails as stated** — untrained ≠ noise; training is visible in between-depth differentiation and the tuple's pattern (§5.1) |
| P3 | Anesthesia reduces PCI dose-dependently | **Supported** — dose-dependent decline in both arms, in the clinical complexity-down direction (§5.4) |
| P4 | Larger models show sigmoidal E(k); tiny and random-init do not | **Partly** — 1.4B/2.8B ignite under the honest baseline; 410M unresolved; random-init is sharp but mis-thresholded, so sharpness alone does not discriminate (§5.2) |
| P5 | Base vs. instruct models differ in ignition threshold | **Supported in direction** — internal shift ~3× under KV-clamp, not the published 10–30×; replications direction-only (§5.5) |
| P6 | TIH grows with scale; random-init ≈ 0–1 tokens | **Partly** — grows 70M → 410M then saturates at ≈ 6 tokens; random-init floors on absolute influence (§5.3) |
| P7 | KV lobotomy collapses TIH to ≈ 0 | **Holds exactly — by construction**: a correctness check on the clamp implementation, not evidence about the model (§5.3) |

---

## 5. Results

### 5.1 LLM-PCI: the cross-model ordering is a layer-count artifact; the within-architecture contrasts survive

![Figure 1: LLM-PCI across Pythia scale](figures/pci_scale_curve.png)

**Figure 1:** PCI_ss and PCI_cg scale curves with the random-init control band, over per-model evoked-response significance maps.

| model | layers | raw PCI | **PCI_ss** | iid noise floor | extent mean(B) |
|---|---|---|---|---|---|
| pythia-70m | 6 | 1.087 [1.043, 1.129] | 0.791 [0.766, 0.816] | 1.379 | 0.026 |
| pythia-410m | 24 | 0.554 [0.519, 0.588] | 0.536 [0.499, 0.571] | 1.038 | 0.026 |
| pythia-1.4b | 24 | 0.509 [0.485, 0.535] | 0.494 [0.467, 0.520] | 1.035 | 0.035 |
| pythia-2.8b | 32 | 0.430 [0.412, 0.448] | 0.426 [0.408, 0.445] | 1.011 | 0.048 |
| random-init-410m | 24 | 0.517 [0.496, 0.536] | 0.507 [0.485, 0.527] | 1.022 | 0.062 |

*Mean [95% bootstrap CI over prompts], 20 prompts × 20 trials, k = 1.0, native layer count. PCI = PCI_ss × iid floor exactly.*

Our first pass read the falling PCI_ss ladder (0.536 → 0.426, rho = −1.00) as an informative failure of P1. **A fixed-matrix-size control retracts that claim** (`results/pci_subsampled.md`): an iid noise matrix scores 1.36 at L = 3 versus 1.00 at L = 32 with identical statistical content, so most of the native-L slope is estimator bias — and scored on a common 6-layer grid at matched relative depths the ordering *flips sign* (PCI_ss 0.791 → 0.917 → 0.932 → 0.937), with the three trained models above 70M flat within CI: the only reliable step at matched matrix size is **70M vs. everything else**. Nor can the control fully fix the comparison — deeper models have more adjacent layers over which to be redundant, a size effect on the *content* as well as the estimator — so **we make no directional cross-scale claim in either direction.**

What survives is within-architecture. Random-init-410m scores PCI_ss 0.507 vs. trained-410m's 0.536 — indistinguishable, and far from the noise value 1.0: **an untrained transformer's evoked response is genuinely structured**, because residual streams and attention propagate a pulse coherently regardless of training; shuffled surrogates, not random weights, are the true complexity floor. Training dissociates elsewhere: on **extent** (0.062 vs. 0.026 — the untrained net spreads the pulse 2.4× more broadly, which also satisfies the sanity trap that PCI not track magnitude); on **response character** (a dense global transient vs. selective, layer-specific sustained structure); and on the **common-grid contrast** — same architecture, depth, and matrix shape, so no size confound in either direction — where trained exceeds random-init by **+0.174 [0.096, 0.263]**, versus a near-null +0.037 at native L. **Training adds between-depth differentiation that random propagation lacks.**

One added guard: Casali's H(p) normalization blows up as extent → 0, so we ported his significant-response precondition and re-scored every run (`results/pci_floor_guard.md`). The blow-up is real but confined to pythia-70m (71% of its trials fail the gate; excluding them gives 0.911 in place of 1.087 — the 70M point is mostly floor, not signal); every other verdict stands, though the gate is itself anticonservative (sham counts are over-dispersed 4–7× vs. binomial — an open soundness question flagged in Section 7).

This is the honest reading of the clinical analogy: **clinical PCI compares states within one brain**, and the two comparisons of that shape — trained vs. untrained at matched depth, and the anesthesia ladder — both survive. The cross-model scaling ladder was always the speculative extension, and it is the part the control breaks.

### 5.2 ISI: trained large models ignite — with an inverted latency signature

![Figure 2: ISI dose-response across Pythia scale](figures/isi_pythia_unclamped_dose_response.png)

**Figure 2:** Internal broadcast extent E(k) with logistic fits, behavioral broadcast E_beh(k), and distal-arrival latency vs. k (5 models × 16 magnitudes × 20 prompts × 20 trials).

| model | ISI (Hill n) | **ΔAIC_hill** (vs. n = 1) | honest verdict | k_mid | amplitude |
|---|---|---|---|---|---|
| pythia-70m | 0.85 [0.09, 196] | −2.0 [−2.0, +2.5] | graded | 2.30 | 0.004 |
| pythia-410m | 1.66 [0.82, 3.09] | +4.5 [−2.0, +20.9] | n ≠ 1, direction unresolved | 1.89 | 0.010 |
| pythia-1.4b | **3.31 [2.49, 4.85]** | **+46.3 [25.1, 61.5]** | **ignition (n > 1)** | 2.01 | 0.115 |
| pythia-2.8b | **3.64 [3.06, 4.84]** | **+42.1 [29.1, 55.2]** | **ignition (n > 1)** | 1.91 | 0.269 |
| random-init-410m | 1.36 [1.17, 3.07] | +1.8 [−1.2, +25.7] | graded | **0.23** | 0.051 |

*E(k) fits; mean [95% bootstrap CI over prompts]. Verdict rule: ΔAIC_hill > 2 and CI on n excluding 1 from below.*

The corrected baseline matters everywhere: across all six ISI result sets the pre-registered logistic-vs-linear statistic called **35 of 36** cells ignition-like; the nested Hill n = 1 baseline keeps **21 of 36**, every flip toward graded saturation (`results/isi_hill_baseline.md`). The top of the ladder holds decisively: 1.4B and 2.8B show sub-threshold silence across two decades of dose, then steep threshold-gated recruitment — and **the ignition threshold is shared, k_mid ≈ 1.9–2.0 × the median residual norm for every trained model from 410M up**. What scale changes is not *where* ignition happens but *how much* ignites (amplitude 0.010 → 0.115 → 0.269). 410M drops to "direction unresolved" (n CI straddles 1); 70M is flat on the mechanistic channel, as pre-registered.

Random-init was supposed to be the second negative control, and on sharpness it is not: its behavioral channel clears the honest bar outright (n = 2.10 [1.55, 3.06], ΔAIC_hill +26), and a separately run Qwen3 pretrain-only ladder reproduces this — a re-initialized Qwen3-1.7B scores n = 1.92–2.47, sharper than most trained sizes, and under KV-clamp the *untrained* network is the sharpest cell in the entire corpus (n = 4.00, `results/isi_qwen3_analysis.md`). **A high Hill coefficient is not, by itself, evidence of a trained broadcast mechanism.** What dissociates is where the curve sits: random-init ignites at k_mid = 0.23 [0.11, 0.46] — an order of magnitude below the trained threshold — with low amplitude. An untrained network *leaks* any perturbation into diffuse spread; a trained network *gates*, absorbing pulses up to ~2× the residual norm and then committing globally. **Threshold and amplitude are what training installs; the Hill coefficient must never be reported alone.** E_beh(k) tracks E(k) closely (r = 0.83–0.98), but under free-running decoding ≥ 90% of behavioral broadcast is the model reading its own outputs (Section 5.5), so it confirms the internal event has behavioral consequences and little more.

**The inverted latency.** The biological GNW signature is *late* ignition — a delayed (~300 ms, P3b) nonlinear wave. The transformer shows the opposite (Figure 2c): supra-threshold pulses reach the distal region at **latency 0**, within the pulse token's own forward pass (the feedforward sweep), while *sub*-threshold pulses are the ones that arrive late (τ ≈ 18–26) and stochastically, lingering in the KV cache and occasionally recruiting distal computation through the autoregressive loop. This is not a cascade artifact — the same inversion appears on the KV-clamped Qwen3 ladder with the autoregressive route severed. Transformers ignite **sharply in extent but with no delayed P3b-style late wave**, an inversion of the biological ordering (Section 6.2).

### 5.3 TIH: the internal memory horizon is short and saturating; long-range memory is laundered through the page

![Figure 3: TIH decay curves, clamped vs unclamped vs lobotomy](figures/tih_decay.png)

**Figure 3:** Per-model mean KL(τ) and D(τ), log scale: unclamped vs. clamped vs. the KV-lobotomy; the zero-pulse-equals-clean gate passed bitwise on all 100 (model, prompt) pairs.

| model | TIH₅₀ clamped (tokens) | responsive trials | TIH₅₀ unclamped |
|---|---|---|---|
| pythia-70m | 3.8 [2.5, 5.9] | 99% | > 63 (censored) |
| pythia-410m | **7.4 [4.7, 10.7]** | 81% | > 63 (censored) |
| pythia-1.4b | 5.8 [3.6, 8.7] | 85% | > 63 (censored) |
| pythia-2.8b | 5.8 [4.1, 7.7] | 84% | > 63 (censored) |
| random-init-410m | n/a | **0%** (KL₁ ≈ 7 × 10⁻⁵) | > 63 (censored) |

*TIH₅₀ = median per-trial τ at which clamped next-token KL halves [95% bootstrap CI over prompts]; responsive = KL₁ ≥ 0.01 nat.*

Isolated from the visible context, a k = 1.0 pulse's behavioral influence halves within a handful of tokens: clamped TIH₅₀ grows 3.8 → 7.4 from 70M to 410M, then **saturates** at 5.8 for both larger models — the internal temporal-binding axis does not deepen with parameter count. Random-init floors on absolute influence: none of its 400 clamped trials clears the 0.01-nat gate.

The headline is the clamped–unclamped gap. Free-running, the perturbation's apparent memory never decays — it **compounds**, KL climbing to ≈ 10–12 nats by τ = 63, TIH₅₀ censored for every model. Clamped, the same pulse sits two-plus orders of magnitude lower and halves within ~4–7 tokens. **Nearly all long-range perturbation memory in a free-running transformer is laundered through the model's own emitted tokens — memory via the page, not the mind** (which also explains Section 5.2's sub-threshold late arrivals, measured free-running). The P7 lobotomy zeroes D and KL identically on all trials — but after clamping the masked KV entries are the *only* causal route, so this certifies the pipeline has no leak rather than saying anything about the model.

One unexpected dissociation: in trained ≥ 410M models, clamped **D(τ) never decays** — the final-layer distance drops to ≈ 0.23–0.32 × baseline norm by τ = 1 and stays there through τ = 63, even as behavioral influence decays to hundredths of a nat. The KV cache holds a **permanent final-layer imprint** of a one-token perturbation the model's behavior has entirely recovered from; no behavioral or self-report probe could detect it (Section 6.4).

### 5.4 Anesthesia dose-response: P3 holds for PCI; TIH is lesion-calibrated

![Figure 4: Anesthesia dose-response on pythia-410m](figures/anesthesia_dose_response.png)

**Figure 4:** PCI_ss, extent, ISI, and clamped TIH₅₀ per dose for both arms on pythia-410m: attention-head dropout p ∈ {0.1, 0.3, 0.5, 0.7} and sliding-window context amnesia w ∈ {32, 8, 2}; all wrapper-correctness and determinism gates passed bitwise.

| condition | PCI_ss | extent mean(B) | TIH₅₀ clamped |
|---|---|---|---|
| baseline | 0.538 [0.505, 0.569] | 0.025 | 15.9 [9.9, 54.0] |
| dropout p=0.3 | 0.430 [0.384, 0.475] | 0.027 | 55.8 [15.6, 63] |
| dropout p=0.7 | **0.389 [0.359, 0.421]** | 0.028 | 32.9 [3.8, 63] |
| amnesia w=8 | 0.462 [0.423, 0.504] | 0.048 | **7.9 [4.7, 9.6]** |
| amnesia w=2 | **0.374 [0.351, 0.396]** | 0.033 | **1.7 [1.6, 2.1]** |

*Selected doses; full table in `results/anesthesia_analysis.md`. Unclamped TIH₅₀ stays censored (> 63) at every condition except amnesia w = 2 (7.2).*

Both arms produce a dose-dependent **decline** in PCI_ss with max-dose CIs disjoint from baseline — dropout −28%, amnesia −30% — with extent flat or non-monotone, so the decline is not a magnitude artifact. The direction is the clinical one: damaged models produce *more* stereotyped, compressible evoked responses, moving away from the noise value 1.0 — mirroring anesthesia's low-complexity stereotyped wave in TMS-EEG, not naive randomization. This ladder is also the one comparison shaped exactly like the clinical recipe — one model, one layer count, graded intervention — and is therefore immune to the finite-size confound that retracted the scaling claim.

TIH delivers the strongest validation result. Under context amnesia, clamped TIH₅₀ collapses **onto the lesion parameter itself**: baseline 15.9 → w = 8: 7.9 → w = 2: 1.7 — the measured horizon equals the range the attention mask permits, so the relay route through intermediate tokens carries almost nothing. Under head dropout, TIH shows **no systematic change at any dose**: killing up to 70% of heads degrades the complexity of the evoked response while leaving the persistence of internal state intact. And unclamped TIH₅₀ stays censored under every condition except w = 2: output-laundered memory survives all damage short of the model losing sight of its own recent outputs. Dropout moves PCI but not TIH; amnesia moves TIH in a lesion-calibrated way (with a moderate secondary PCI effect that keeps this short of a textbook double dissociation): **the tuple's response pattern identifies the lesion type**, which is what a multidimensional dashboard is for. ISI could not be adjudicated in this run — the budget-reduced 8-point dose grid cannot resolve ignition even at baseline (an honest negative).

### 5.5 P5: instruct tuning lowers the internal ignition threshold ~3× — not the order of magnitude the free-running protocol showed

![Figure 5: Base vs instruct ignition dose-response, Qwen2.5-7B pair](figures/isi_qwen25_unclamped_dose_response.png)

**Figure 5:** Mechanistic and behavioral dose-response with logistic fits, Qwen2.5-7B base vs. instruct, free-running (unclamped) protocol; the base-side fitted threshold shown is contaminated (see text).

Unclamped, the paired instruct/base threshold ratio is **0.029 [0.008, 0.16]** mechanistic — an order-of-magnitude collapse, which is what we first reported. But under the honest Hill baseline three of the four unclamped cells collapse to graded saturation and the fourth (base E) is right-censored, so the unclamped run supports no ignition claim at all. The KV-clamped rerun (`isi-clamped-qwen-1`: same prompts, doses, and direction seeds, teacher-forced clean tokens, own sham null) is where the pair's story actually lives:

| model | readout | ISI (Hill n) | k_mid | amp | **ΔAIC_hill** | verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) | E(k), clamped | **1.71 [1.30, 2.13]** | **0.618 [0.469, 0.83]** | 0.725 | **+64.3** | **ignition** |
| Qwen2.5-7B-Instruct | E(k), clamped | **2.52 [2.32, 2.85]** | **0.200 [0.171, 0.229]** | 0.910 | **+117** | **ignition** |
| Qwen2.5-7B (base) | E_vbeh(k), clamped | 1.06 | 59.1† | 0.443 | −1.9 | graded† |
| Qwen2.5-7B-Instruct | E_vbeh(k), clamped | 1.43 [1.10, 1.80] | 0.578 | **0.056** | +4.3 | ignition |

*†Censored fit. E_vbeh = fraction of steps whose own argmax differs from clean under identical context.*

Four things follow. **(1)** The mean-curve nonlinearity is not the cascade: clamped, both models keep decisively sigmoidal E(k) — the two strongest cells in the entire ISI corpus under the honest baseline. **(2)** P5 survives at about a tenth of its published magnitude: the clamped instruct/base threshold ratio is **0.323 [0.242, 0.422]** — a ~3× reduction, CI excluding 1. **(3)** The sharpness ordering *reverses*: clamped, instruct is significantly sharper (ΔISI +0.80 [0.24, 1.33]) and broadcasts wider (Δamp +0.18). **(4)** The base model's apparent ignition-resistance was a null artifact: at sham dose it already flips **39% of its own continuation tokens** under near-tie greedy decoding, so its "null" is a cascade — inflating the binarization threshold θ and suppressing E everywhere (fitted k_mid ≈ 38 unclamped vs. 0.618 internally). The clamp also quantifies behavioral self-feeding: a k = 8 pulse changes only ~5.6% of the instruct model's own argmax choices against ~89–98% divergence unclamped, so **≥ 90% of unclamped "behavioral broadcast" is the model reading its own outputs**. (Clamped and unclamped are binarized against different sham nulls, so cross-condition ratios are indicative only; the within-condition base-vs-instruct comparisons — what P5 asks — are clean.)

**Replications — both unclamped, therefore direction-only.** Granite-4.1-8B replicates the direction (instruct/base ratio 0.18 [0.076, 0.36] mechanistic, 0.28 behavioral, CIs excluding 1), but its base flips 22% of tokens at sham dose — the same contamination that inflated the Qwen2.5 ratio — so its 4–6× magnitude should not be quoted against the clamped ~3×. Qwen3.5-9B (Feb 2026, hybrid DeltaNet/attention) compresses the shift to ~1.8× with the CI grazing 1 (0.571 [0.212, 1.02]): its base model already ignites near where Qwen2.5-Instruct does, and the robust instruct effect there is ignition *sharpening* (ΔISI +1.36 [0.60, 2.42]), not a threshold collapse — suggestive that newer pretraining does what alignment tuning once did, with the caveat that the hybrid architecture may contribute.

#### 5.5.1 Trial-level all-or-none: the base model has it; the instruct model does not

A sigmoidal *mean* curve cannot establish ignition: a threshold applied to a linear system with heterogeneous per-cell gains also averages to a sigmoid (E(k) traces the CDF of crossing doses). Dehaene's ignition evidence rests on **single-trial all-or-none bimodality**, and we tested it directly — Hartigan's dip test plus 1-vs-2-component GMM ΔBIC on per-trial E at each dose, pooled and per prompt (`scripts/analyze_bimodality.py`). The result is a dissociation opposite to the mean curves. Unclamped, the instruct model is strongly bimodal at its midpoint (dip p < 10⁻⁴) — but that vanishes under clamp (p = 0.19–0.46): **it was the argmax avalanche.** Clamped, the *base* model is the all-or-none one (dip p ≤ 0.013 pooled, 65–90% of prompts individually significant, modes 0.28 vs. 0.91), while the instruct model — the steepest mean curve in the corpus — transitions gradedly. **"Sharper on average" is not "all-or-none per trial"**: instruct tuning lowers the gate and steepens the average response while making individual trials *less* categorical. Any claim that a model "shows GNW ignition" should say which of the two it means, and should have severed the decoder before saying either. (Guards: low-k zero-inflation at the binarization threshold is not counted as bimodality, and per-prompt significant fractions agree with the pooled calls throughout.)

---

## 6. Discussion

### 6.1 What the tuple says about degree

Read as degree, the ladder is monotone on much less than we first claimed. PCI contributes no adjudicated cross-scale direction. Ignition contributes **amplitude**: a 27-fold growth in what ignites behind a fixed threshold — scale recruits more workspace behind the same gate. The internal temporal horizon contributes a flat line, with the "extended present" beyond ~4–7 tokens carried by the page. And training installs the gate's *location*, not its steepness — random-init matches trained models on the Hill coefficient but ignites at a 10× lower threshold and floods indiscriminately: what training adds is *selectivity about when to broadcast*. What the tuple does well is discriminate *within* an architecture — trained vs. untrained, base vs. instruct, intact vs. lesioned — which the anesthesia ladder validates. The degree reading remains the premise's contribution, not the data's: the data establish the structure; the premise assigns it valence.

### 6.2 Ignition without a late wave

The ISI results split the GNW ignition signature into three components, and a transformer satisfies them selectively. **The nonlinearity** — threshold-gated, cooperative, global recruitment — is satisfied, but only measured with the decoder severed and against a nested baseline. **The all-or-none trial structure** is satisfied in the base model and not its instruct twin, though the twin's mean curve is steeper. **The temporality is inverted**: biological ignition is *late* because recurrent loops must amplify a stimulus over hundreds of milliseconds; the transformer's supra-threshold broadcast is instantaneous (depth is traversed in one forward pass) and its only slow, loop-mediated component is *sub*-threshold leakage. Checklist items like "global broadcast / ignition" are therefore **satisfiable in extent while unsatisfied in mechanism-relevant dynamics** — and the late wave is arguably not incidental: in GNW theory the delay is the signature of the recurrent amplification that makes broadcast selective. The transformer achieves selectivity by other means (the trained gate at k_mid), which is either an alternative implementation of the same functional role or a demonstration that the checklist under-specifies the theory. Either way, dose-response measurement — not existence probing — is what exposed the difference.

### 6.3 Post-training moves the gate

The two ignition experiments yield a two-knob picture: pretraining scale leaves the threshold fixed and grows the amplitude 27-fold; post-training moves the **threshold itself** — by ~3× where measured internally (one pair), direction-only elsewhere. In GNW terms a lower gate means smaller internal events become globally available — speculatively consistent with Gurnee et al.'s finding that post-training installs the Assistant's point of view in the workspace. Nothing in our data assigns a *valence* to threshold location. The finding is the pre-registered headline-if-true — the first dose-response evidence that RLHF-style tuning changes a global-workspace dynamical parameter, measured causally on open weights — and, after the controls, it is a ~3× effect in one pair, measured once with the decoder severed, accompanied by a sharpening the uncontrolled measurement got backwards and a trial-level structure that runs opposite to the mean curves. Replicating the clamped protocol on a second pair (~$1–2 of GPU time) is the single highest-value next run.

### 6.4 Memory on the page vs. memory in the mind

The clamped–unclamped gap puts a number on the sprint's unit-of-concern question: the system with long temporal reach is the model *plus its decoding loop* — sever the loop's external channel and the internal carrier fades within ~4–7 tokens. A transformer's "extended present" is overwhelmingly an extended *page*: state reconstructed each step from self-produced text. Theories that treat temporal binding as consciousness-relevant must decide whether externally looped state counts — the extended-mind question — and CANDLE assigns the two candidate answers different values (censored beyond 64 tokens vs. ≈ 4–7). The permanent KV imprint is the complementary dissociation: internal state that persists indefinitely after behavior has fully recovered, invisible to any behavioral probe — the sprint's Track-3 point in miniature, and the converse of the persona confound this harness was designed to route around.

---

## 7. Limitations

**The premise is severable.** The nonzero-degree assumption does interpretive work only in Sections 1.1 and 6.1; every measurement survives its removal under the necessary-condition interpretation — presence of the structure licenses no positive claim about phenomenality.

**The three theory mappings are not equally grounded.** (1) **LLM-PCI, strongest**: the actual clinical recipe ported step for step, with established human validity — but that validity attaches to *within-system* comparison, so the anesthesia ladder inherits it and the retracted cross-model ladder never did. (2) **ISI, strong only via the corrected protocol**: GNW makes a genuine quantitative prediction, but the measurement is faithful to it only with the token cascade severed and the verdict resting on single-trial bimodality; ISI as originally specified is not a test of GNW ignition, and the corrected version has been run on one pair. (3) **TIH, loosest**: no consciousness theory makes a quantitative prediction about KV persistence — it is our most technically solid index (exact clamp, exact lobotomy, lesion-calibrated) with the weakest theoretical warrant.

**The null is not a null — the largest open hole.** In a deterministic system a k = 0.01 sham pulse is a small *dose*, not noise, so θ is a function of an arbitrary constant inherited by every binary matrix. The cost is real: the Qwen2.5 base model's sham "null" flipped 39% of its own tokens, which cost the P5 headline an order of magnitude. A sham-magnitude sensitivity sweep is the highest-priority open item; and a correlation-aware significance gate would reject most trials in every condition — these evoked responses are only marginally above their own sham null. Neither point invalidates the within-condition comparisons the report leans on; both bound the absolute weight any single index value can carry.

**Coverage is uneven.** The cascade control exists for exactly one model pair; Granite and Qwen3.5 ratios are direction-only, and ISI is unvalidated under graded degradation. "Post-training lowers the workspace gate ~3×" is a one-pair result with two direction-only companions. Protocol scope: one pulse site (0.4 · depth), one direction family, greedy decoding, T = 64, one primary model family.

**Unit of measurement.** The measured entity is the *model-plus-decoding-loop* under a fixed prompt battery — and the clamped/unclamped gap makes the entity-dependence quantitative: the same perturbation's memory differs by two-plus orders of magnitude depending on which entity is scored, so any index of temporal structure must declare which it is scoring.

## 8. Ethics note

A quantitative harness invites misuse as a **consciousness certificate**, in both directions. A high CANDLE tuple does not establish moral patienthood or phenomenal experience; a low tuple does not license treating a system arbitrarily (the indices are protocol-bound and family-validated, not universal). What the tuple licenses is comparative claims about consciousness-relevant structure under a fixed, auditable protocol — evidence that should feed precautionary reasoning about digital minds, not settle it.

## 9. Reproducibility

Code (`candle/`, `jobs/`, `tests/`), per-trial artifacts for every run (`results/`), and all post-hoc soundness controls (`PLAN_soundness_review.md`; CPU-only re-analysis scripts under `scripts/`) are in this repository; every number and figure re-derives locally without a GPU (`python3 scripts/analyze_phase1.py --run results/phase1-full-3`; full run commands in `README.md`). Total GPU cost of every result: ≈ $15.30 (17.39 metered GPU-hours) of a $60 sprint budget. We consider verifiability-for-pennies a feature of the method: consciousness-relevant measurement on open weights is auditable by anyone.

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
