# CANDLE: Quantifying Degrees of Consciousness-Relevant Structure in Open-Weight Language Models

**Consciousness-Adjacent Numerical Diagnostics for Language-model Evaluation**

*Apart Research Digital Minds Sprint, August 14-16, 2026. Tracks 3 (Introspection & internal states, via mechanistic ground truth) and 6 (Open/Novel).*

Code: `candle/` in this repository. Every number reproduces from ≈ $9.70 of total GPU time (Section 3.6).

---

## Abstract

Recent interpretability work has established that consciousness-relevant computational structures *exist* inside large language models — most prominently Anthropic's July 2026 finding of a compact, causally privileged global workspace ("J-space") in Claude. What no one has measured is how such structures **scale**. We present CANDLE, a perturbational measurement harness that ports the logic of clinical consciousness metrics to transformer internals: a single causal-perturbation engine (transient residual-stream pulses, sham-pulse nulls, bitwise-deterministic traces) feeding three theory-grounded indices — **LLM-PCI** (a faithful port of Casali et al.'s Perturbational Complexity Index), **ISI** (Ignition Sharpness Index, a novel dose-response measure of Global Neuronal Workspace-style ignition), and **TIH** (Temporal Integration Horizon, a KV-cache persistence measure of temporal binding). We apply the harness across the Pythia scale ladder (70M-2.8B) plus a random-initialization control and three base/instruct pairs — Qwen2.5-7B (2024), Granite-4.1-8B (2026), and Qwen3.5-9B (2026) — with all seven predictions pre-registered and now adjudicated.

Six headline findings. **(1)** Pre-registered prediction P1 fails informatively: size-robust PCI *falls* monotonically with scale — larger models produce evoked responses that are progressively more *structured* (compressible, far from noise), not more LZ-complex; distance-from-noise rises monotonically (0.21 → 0.57). **(2)** P4 is supported: trained models at 1.4B and 2.8B show sharp sigmoidal ignition of global broadcast (ISI ≈ 3.3-3.6, ΔAIC vs. linear ≈ +70-76) with a *shared* ignition threshold near 1.9-2.0× the median residual norm, while the 70M model is flat and the random-init control is qualitatively different on every ignition parameter. **(3)** The temporal profile of ignition is *inverted* relative to the biological GNW signature: supra-threshold pulses reach distal computation instantly (feedforward sweep, latency 0), and it is *sub*-threshold pulses that arrive late (~18-26 tokens) via the autoregressive loop — transformers ignite all-or-none in extent but show no delayed P3b-style late wave. **(4)** Teacher-forced KV-clamping dissociates internal from output-laundered memory: the genuinely internal temporal horizon is short and scale-saturating (TIH₅₀ ≈ 4–7 tokens, growing 70M → 410M then flat), while free-running perturbation memory compounds to ≈ 10–12 nats by τ = 63 — nearly all long-range influence is laundered through the model's own emitted tokens; a KV-attention lobotomy zeroes the internal channel exactly, and trained models retain a permanent final-layer KV imprint of the pulse (≈ 0.2–0.3 × baseline) even as behavior recovers. **(5)** The anesthesia validation ladder passes where it must: PCI_ss declines dose-dependently under both attention-head dropout and context amnesia (max-dose CIs disjoint from baseline, in the clinical complexity-down direction), and sliding-window amnesia pins the internal temporal horizon to the attention window itself (TIH₅₀ ≈ w) while head dropout leaves it untouched — the tuple's response pattern identifies the lesion type (ISI could not be adjudicated under anesthesia on the reduced dose grid). **(6)** P5 is supported and replicates across training eras, with an instructive gradient: instruct tuning shifts the ignition threshold down — by an order of magnitude in Qwen2.5-7B (paired instruct/base k_mid ratio 0.03 mechanistic / 0.08 behavioral) and by ~4–6× in the 2026 Granite-4.1-8B pair (0.18 / 0.28, uncensored), all CIs excluding 1 — without clearly changing sharpness in either pair: post-trained models trade token-level lability for a hair-trigger global workspace. On the newest pair, Qwen3.5-9B (2026), the threshold shift shrinks to ~1.8× (CI grazing 1) because the *base* model already ignites where Qwen2.5-Instruct does; there, post-training instead significantly *sharpens* ignition (ΔISI +1.36 [0.60, 2.42]) — suggesting the workspace gate that once required alignment tuning to open is increasingly set low by pretraining itself.

---

## 1. Introduction and motivation

### 1.1 Framing assumption: degree, not existence

This report adopts, openly, a working philosophical assumption: **current large language models are already conscious to some nonzero degree, and the scientifically tractable question is the degree**, not the existence, of consciousness. Under this premise, the job of measurement is exactly what it is in clinical neuroscience — not to certify that a system has experience, but to quantify how much of the *structure that consciousness theories treat as constitutive or necessary* the system realizes, and how that quantity varies with interventions (scale, training, degradation).

A reader who rejects the premise loses nothing operational: every index below is defined, computed, and validated without it, and the fallback interpretation — these are *necessary-condition probes* that measure whether the dynamical signatures consciousness theories require are present, without licensing any claim about phenomenality — remains fully available (Section 7). Outside this subsection and the Discussion, we maintain strict phrasing discipline: the indices measure **consciousness-relevant structure**, and "degree of consciousness" appears only where the framing assumption is explicitly in play.

### 1.2 The gap: existence is established; scaling is unmeasured

Two Anthropic results frame the moment. The **July 2026 J-space work** ("Verbalizable Representations Form a Global Workspace in Language Models") found a compact, causally privileged, broadcast-like workspace in Claude — establishing that a core GNW-style structure *exists* in at least one frontier model. The **2025 concept-injection work** probed whether models can introspect on internal state manipulations. Both are existence-and-capability results on a single closed model. **Neither Anthropic nor anyone else has measured how these consciousness-relevant signatures scale with parameter count.** If degree is the question, scaling curves are the first-order data — and they require open weights, controlled model families, and indices designed for cross-model comparison. Our Pythia scale sweep (identical architecture family, identical training data, 70M → 2.8B, plus an untrained control) fills exactly that gap.

### 1.3 From checklist to dashboard

Butlin, Long et al. (2023) turned the science of consciousness into a *checklist* of qualitative indicator properties for AI. CANDLE's contribution is to convert three of those indicators into **continuous, comparable, causally measured quantities**: integration-plus-differentiation (LLM-PCI), nonlinear global broadcast (ISI), and temporal binding (TIH). Continuous indices are what make "degree" an empirical claim rather than a stance — and they are measured by *causal perturbation of internal activations*, never by behavior or self-report. This matters for the sprint's core theme: self-report in LLMs is confounded by the persona (a model can be trained to say anything about its inner life); a residual-stream pulse cannot be gamed by the persona because the persona never sees it.

We deliberately do **not** aggregate the three indices into a single scalar. Bayne and colleagues argue that "levels of consciousness" may not be well-ordered; our data agree (Section 5.1: two defensible normalizations of the same PCI matrix order the models differently). The output of CANDLE is a tuple, and the *pattern* of the tuple carries information a scalar cannot (Section 5.1.2).

---

## 2. Prior art and novelty

- **Casali et al. 2013 (Sci Transl Med)** — the original PCI: TMS pulse → EEG → binarize significant sources against a null → Lempel-Ziv complexity, validated across wake/sleep/anesthesia/vegetative states. We port the *recipe*, not just the vibe: transient pulse, evoked-response statistics against a matched sham null, per-source significance thresholds, LZ76 on the binarized spatiotemporal matrix, Casali's normalization. To our knowledge no one has run this faithful pipeline on transformer residual streams as a standardized cross-model index.
- **Ugail & Howard 2026 (arXiv:2601.11622), "Dynamical Systems Analysis Reveals Functional Regimes in Large Language Models"** — the closest prior art for consciousness-metric dynamics in LLMs. They compute a composite temporal-integration/metastability metric on activation time-series during free autoregressive generation in GPT-2-medium, comparing intact regimes (structured reasoning, forced repetition, high-temperature sampling) against persistently degraded ones (attention-head pruning, weight-noise injection). We differ in all three load-bearing choices: (a) transient *activation* perturbation — the true TMS analog — not persistent weight damage; (b) *evoked-response* statistics against a matched null, per Casali; (c) indices engineered for *cross-model* comparison with a validation ladder, where theirs is a single-model (GPT-2-medium) regime classifier. Ours is the "evoked" complement to their "spontaneous/lesion" approach; our planned `weight_noise` anesthesia condition bridges directly to their weight-noise regime.
- **Gurnee et al. 2026 (Anthropic; arXiv:2607.15495), "Verbalizable Representations Form a Global Workspace in Language Models" (J-space / Jacobian lens)** — motivation, not competition: they established workspace **existence** in one closed model. They measured no dose-response nonlinearity, no ignition threshold, no scaling. ISI quantifies workspace **dynamics** comparatively on open weights; as of an August 2026 search, dose-response ignition sharpness in LLMs has no prior art.
- **Lindsey 2025 (Anthropic), "Emergent Introspective Awareness in Large Language Models"** (concept-injection introspection) — explicitly out of scope: it is self-report-based (and a listed replication task in this sprint's Track 3). Our ground truth is mechanistic.
- **Butlin, Long et al. 2023** — the indicator-property checklist we quantify (Section 1.3).
- **Tononi / IIT** — IIT purists assign feedforward systems φ ≈ 0 a priori. We take the clinician's route: PCI is the *empirical proxy* that sidesteps exact-φ intractability, exactly as in clinical practice, and the autoregressive loop gives a transformer-in-deployment a recurrence that the pure feedforward objection ignores (Section 7).
- **Schartner et al. 2015 (PLoS ONE)** — precedent for our shuffle-surrogate normalization of multichannel Lempel-Ziv complexity (used for EEG under propofol); we adopt the same construction to remove finite-size LZ bias across model depths (Section 5.1).

---

## 3. Methods

### 3.1 One perturbation engine, three analysis heads

All three indices share a single perturbation engine (`candle/engine.py`), so cross-index comparisons are never confounded by protocol differences.

**Pulse.** An **additive, transient** vector injection into the residual stream at one site: layer ℓ = round(0.4 · n_layers) (the "association cortex" analog), token = last prompt token, applied during the prompt forward only. It persists downstream solely through the network's own computation and the KV cache — which is the point. Pulse **directions** are covariance-matched by default: sampled from N(0, C) with C estimated from clean prompt-token activations at the pulse layer over the prompt battery, then unit-normalized (random-isotropic retained as a robustness option). Pulse **magnitude** is k × (median residual L2 norm at the pulse layer), so k is dimensionless and comparable across models; k = 1.0 for PCI, swept for ISI.

**Traces.** Residual stream after every block for the pulse token plus 63 generated tokens: `[n_layers, T=64, d_model]`, float16 on CPU, for clean and perturbed runs alike. Greedy decoding throughout.

**Clean-in-batch design.** Every batch's element 0 carries a zero pulse and serves as that batch's clean reference, guaranteeing clean and perturbed runs share identical kernel/GEMM shapes — so determinism guarantees apply cell-for-cell.

**Determinism gates.** `torch.use_deterministic_algorithms`, deterministic cuBLAS workspace, bf16 weights, and an empirical hard gate: two identical clean runs must produce **bitwise-identical** traces (and finite activations) before any Δ is trusted. Runs failing the gate abort.

**Null distribution and thresholds.** Per Casali, significance is judged against a matched null: sham pulses at sub-threshold magnitude, 20 direction draws. The response threshold θ(ℓ, τ) is the 99th percentile of sham |Δ| **per (layer, offset) cell** — never a global constant, because residual norms grow with depth.

### 3.2 LLM-PCI (`candle/pci.py`)

Per trial: Δ[ℓ, τ] = ‖h_pert[ℓ, τ] − h_clean[ℓ, τ]‖₂; binarize B[ℓ, τ] = 1 iff Δ > θ(ℓ, τ); scan B time-major (Casali's scan order); compute LZ76 complexity c(B) (our own ~30-line Kaspar-Schuster implementation, unit-tested on known sequences); normalize. Three normalizations are reported:

- **raw PCI** = c(B) · log₂(LT) / (LT · H(p)), Casali's original — kept for within-model comparisons only, because the asymptotic bound has a strong finite-size bias that differs across layer counts;
- **PCI_ss** (primary cross-model index) = c(B) / mean c(shuffled B) over 20 full permutations of B. Numerator and surrogate share size and density exactly, so finite-size bias cancels; iid noise scores ≈ 1.0 at any matrix size (unit-tested). Values **below 1 mean the response is more spatiotemporally structured — more compressible — than chance**. Precedent: Schartner et al. 2015;
- **PCI_cg** = Casali PCI after subsampling every model's layer axis to a fixed 6-row grid at matched relative depths, so all models are scored on identical 6×64 matrices — this variant isolates differentiation *between distant depths*.

Extent mean(B) is always reported alongside, per the pre-registered sanity trap that PCI must not simply track response magnitude.

### 3.3 ISI — Ignition Sharpness Index (`candle/isi.py`) — the novel index

GNW's empirical signature is *ignition*: sub-threshold stimuli fade; supra-threshold stimuli trigger sudden, self-amplifying, global, late broadcast — all-or-none, not graded. ISI measures whether transformers have this, as nonlinearity of the dose-response curve.

- **Broadcast extent** E(k): fraction of significant cells in the *late-and-distal* region (τ > 8 tokens after the pulse AND ℓ ≥ pulse layer + 4; shallow-model fallback flagged) — did the pulse reach far-away computation, not just the local echo.
- **Behavioral broadcast** E_beh(k) = 1 − token-level agreement between clean and perturbed continuations.
- Sweep 16 log-spaced k ∈ [0.01, 8.0], 20 trials each; the k = 0.01 end doubles as the sham null.
- Fit E vs. ln k with a 4-parameter logistic and with a line. The logistic in ln-dose space is exactly the Hill equation; **ISI = 1/s, the Hill coefficient** (sigmoid steepness at midpoint), **k_mid = e^x0** is the ignition threshold, and **ΔAIC = AIC(linear) − AIC(logistic)** is the categorical "is there ignition at all?" statistic (positive favors ignition).
- **Ignition latency**: the first τ at which any distal layer activates, as a function of k — the transformer analog of the late-P3b-wave question.

### 3.4 TIH — Temporal Integration Horizon (`candle/tih.py`)

How long a causal perturbation of *internal* state keeps influencing future computation beyond what is recoverable from the visible context. The **KV-clamp** protocol isolates the internal route: the pulse enters the KV cache at the pulse position, but every generation step teacher-forces the clean token stream, so the visible context is identical to clean and the only carrier of the perturbation is internal KV state. Clamping runs step-by-step through the cache so every kernel shape matches the free-running path; the in-job hard gate asserts per prompt that a zero-pulse clamped row reproduces the free-run clean trace bitwise. Readouts: final-layer distance D(τ) fit by A·exp(−τ/λ) + c → **TIH = λ** (tokens), and **TIH₅₀** = τ at which next-token KL falls to half its τ=1 value (nonparametric twin). The clamped-vs-unclamped gap quantifies internal vs. output-laundered temporal integration. P7 sanity check: a "KV lobotomy" (masking generation-step attention to positions ≤ pulse position) must collapse TIH to ≈ 0.

### 3.5 Models, prompts, anesthesia

Pythia scale ladder — `pythia-70m` (6 layers), `-410m` (24), `-1.4b` (24), `-2.8b` (32) — plus **random-init-410m** (same architecture, re-initialized weights, no training) as the structure-without-function control. For P5, three base-vs-instruct pairs: Qwen2.5-7B / Qwen2.5-7B-Instruct, and — as modern-era replications — ibm-granite/granite-4.1-8b-base / granite-4.1-8b (April 2026; Section 5.5) and Qwen/Qwen3.5-9B-Base / Qwen3.5-9B (February 2026, hybrid DeltaNet/attention stack; Section 5.5.1); instruct prompts are chat-templated in all pairs. 20 fixed-seed prompts of mixed register (narrative, reasoning, dialogue, code, list-like); 20 trials per condition; T = 64. All CIs are 95% bootstrap over prompts (300 resamples). The anesthesia ladder (`candle/anesthesia.py`: graded attention-head dropout and sliding-window context amnesia, applied to pythia-410m with bitwise wrapper-correctness gates) supplies the dose-response validation that separates measurement from numerology (Section 5.4).

### 3.6 Reproducibility on pennies

Every experiment ran on single-GPU HF Jobs (L4). Phase 1 (PCI, 5 models × 20 prompts × 20 trials): 327 s. ISI (5 models × 16 magnitudes × 20 prompts × 20 trials; 32,000 dose-response rows): ~30 min. TIH (5 models, clamped + unclamped + lobotomy): 485 s. Anesthesia ladder (8 condition-doses × 3 indices): ~1.5 h. **Total GPU spend for every result in this report ≈ $9.70** (Phase 1 + ISI ≈ $0.65, TIH ≈ $0.11, anesthesia ≈ $2, Qwen base-vs-instruct ISI ≈ $2, Granite base-vs-instruct ISI ≈ $2 — one smoke + a 104-minute full run — and Qwen3.5 base-vs-instruct ISI ≈ $3 on l40sx1: two GPU smokes + a 70-minute full run) of a $60 sprint budget. Per-trial Δ matrices and raw dose-response rows are archived (`results/phase1-full-3/matrices_*.npz`, `results/isi-full-1/isi.parquet`), so every number and figure in this report re-derives locally without a GPU. We consider verifiability-for-pennies a feature of the method, not a footnote: consciousness-relevant measurement on open weights is auditable by anyone.

---

## 4. Pre-registered predictions and verdicts

Predictions P1-P7 were written into `PLAN.md` before any data were collected.

| # | Prediction | Verdict |
|---|---|---|
| P1 | LLM-PCI increases monotonically with Pythia scale | **Fails, informatively** — the size-robust trend is monotone in the *opposite* direction: scale buys structured, far-from-noise evoked responses, not raw LZ complexity (Section 5.1.1) |
| P2 | Random-init model floors PCI | **Fails as stated, with clean dissociations** — untrained ≠ noise on complexity, but random-init separates from its trained twin on extent, persistence, and common-grid differentiation (Section 5.1.2) |
| P3 | Anesthesia reduces PCI dose-dependently | **Supported, with a direction caveat** — PCI_ss declines dose-dependently in both arms (−28% dropout, −30% amnesia; max-dose CIs disjoint from baseline), moving *away* from the noise value 1.0: the clinical complexity-down direction, not naive randomization (Section 5.4.1) |
| P4 | Larger models show sigmoidal E(k) (ignition); tiny and random-init models do not | **Supported** — ΔAIC ≈ +70-76 and ISI ≈ 3.3-3.6 at 1.4B/2.8B; 70M flat; random-init dissociates on threshold, amplitude, and sharpness (Section 5.2) |
| P5 | Base vs. instruct models differ in ignition threshold | **Supported** — instruct tuning shifts the ignition threshold sharply *down*: instruct/base k_mid ratio 0.029 [0.008, 0.16] (mechanistic) and 0.084 [0.039, 0.294] (behavioral), both CIs excluding 1 by an order of magnitude; replicated in direction on the 2026 Granite-4.1-8B pair (ratio 0.18 [0.076, 0.36] mechanistic, 0.28 [0.155, 0.52] behavioral, uncensored); sharpness does not clearly differ in either pair (Section 5.5). On the 2026 Qwen3.5-9B pair the threshold shift is only ~1.8× (ratio 0.571 [0.212, 1.02], CI grazing 1) — the base already ignites at Qwen2.5-Instruct's threshold — and the significant instruct effect is instead ignition *sharpening*, ΔISI +1.36 [0.60, 2.42] (Section 5.5.1) |
| P6 | TIH grows with scale; random-init ≈ 0-1 tokens | **Partially supported** — internal TIH₅₀ grows 70M → 410M (3.8 → 7.4 tokens) then saturates at ≈ 6 tokens instead of growing monotonically; random-init floors under the absolute-influence reading (0% responsive trials) though its relative decay is slow (Section 5.3) |
| P7 | KV lobotomy collapses TIH to ≈ 0 | **Supported exactly** — with attention to the pulsed positions masked, D and KL are identically 0.0 at machine precision on all trials (Section 5.3.4) |

All seven pre-registered predictions are now adjudicated: two failed, one is partially supported, and four are supported (one with a direction caveat). We report the failures as failures and let the corrected picture stand; they are more instructive than confirmations would have been.

---

## 5. Results

### 5.1 LLM-PCI across scale: structure rises, complexity falls

![Figure 1: LLM-PCI across Pythia scale](figures/pci_scale_curve.png)

**Figure 1:** `report/figures/pci_scale_curve.png` (generated to `results/figures/pci_scale_curve.png` by `scripts/analyze_phase1.py`) — PCI_ss and PCI_cg scale curves with the random-init control band, over per-model evoked-response significance maps (mean B over trials).

Raw Casali-normalized PCI is not comparable across models with different layer counts: LZ76 sits far below the asymptotic bound for small matrices, so pythia-70m's raw score of 1.087 is a finite-size artifact of its 6×64 matrix, not a complex response. All cross-model claims therefore rest on the size-robust variants (Section 3.2).

| model | layers | raw PCI | **PCI_ss** | **PCI_cg** | extent mean(B) |
|---|---|---|---|---|---|
| pythia-70m | 6 | 1.087 [1.043, 1.129] | 0.791 [0.766, 0.816] | 1.087 [1.043, 1.129] | 0.026 [0.018, 0.036] |
| pythia-410m | 24 | 0.554 [0.519, 0.588] | 0.536 [0.499, 0.571] | 1.267 [1.208, 1.328] | 0.026 [0.022, 0.031] |
| pythia-1.4b | 24 | 0.509 [0.485, 0.535] | 0.494 [0.467, 0.520] | 1.212 [1.169, 1.257] | 0.035 [0.029, 0.042] |
| pythia-2.8b | 32 | 0.430 [0.412, 0.448] | 0.426 [0.408, 0.445] | 1.199 [1.143, 1.256] | 0.048 [0.037, 0.060] |
| random-init-410m | 24 | 0.517 [0.496, 0.536] | 0.507 [0.485, 0.527] | 1.093 [1.040, 1.146] | 0.062 [0.049, 0.076] |

*Mean [95% bootstrap CI over prompts]; 20 prompts × 20 trials, k = 1.0.*

#### 5.1.1 P1 fails informatively: scale buys structure, not raw complexity

The decreasing trend survives size correction. PCI_ss falls monotonically across the trained ladder — 0.536 → 0.494 → 0.426 from 410M to 2.8B, with disjoint CIs between 410M and 2.8B — and since PCI_ss is pinned to 1.0 for noise at *any* matrix size, this is not a normalization artifact: **larger Pythia models produce evoked responses that are progressively more structured — further from noise — not more "complex" in the raw-LZ sense.** The significance maps show why: 2.8B pairs a dense early broadcast with a selective, persistent band (layers ~14-19) that echoes across the entire 64-token window; that repetition compresses well.

Two readings, both honest, both reported:

1. *Against the naive port.* In TMS-EEG, wakefulness means high PCI (differentiated echo) and anesthesia means low PCI (stereotyped global wave). Taken literally, bigger Pythia responds *more* like the stereotyped-wave regime: transformers may buy integration (global, sustained propagation) at the price of differentiation, at least under this pulse protocol.
2. *Against the noise floor.* Distance-from-noise |1 − PCI_ss| rises **monotonically** with scale: 0.21 → 0.46 → 0.51 → 0.57 (70M → 2.8B). If the consciousness-relevant signature is "structured causal propagation" rather than "incompressibility," the ladder is monotone in the predicted direction.

We pre-registered P1 in terms of the raw index, so adopting reading (2) alone would be outcome-switching; we present PCI_ss as measured and let both readings stand. The honest reframe: **in transformers, the consciousness-relevant axis that the perturbational recipe reveals is differentiation-of-structure, not Lempel-Ziv complexity per se.** (The 70M point is mostly floor, not signal: its extent, 0.026, barely clears the ~0.01 false-positive rate implied by the 99th-percentile threshold, so much of its B matrix is threshold noise — exactly why its PCI_ss, 0.79, sits closest to the noise value 1.0.)

#### 5.1.2 P2 fails with dissociations: untrained is not noise, but training is visible

Random-init-410m scores PCI_ss = 0.507 [0.485, 0.527] vs. trained-410m's 0.536 [0.499, 0.571] — statistically indistinguishable, and far from the noise value 1.0. The shuffle surrogate answers the question directly: **an untrained transformer's evoked response is genuinely structured, not noise-like.** The mechanism is architectural, not learned — residual streams and attention mixing propagate a pulse through contiguous layer ranges and coherent token spans regardless of training. Random-init is therefore not a "brain-dead" control for response *organization*; the shuffled surrogates themselves are the true complexity floor.

Where random-init does dissociate from its trained twin:

- **Extent:** 0.062 vs. 0.026 — the untrained net spreads the pulse 2.4× more broadly, indiscriminately, with no trained dynamics to absorb or renormalize it. This is also the pre-registered sanity trap satisfied: the highest-extent model is nowhere near the highest complexity, so PCI is not tracking response magnitude.
- **Response character:** random-init's map is a dense global transient with strong whole-column events; late-window extent (τ ∈ [33, 64)) retains 0.56 of a much larger early burst. Trained models retain ~0.38-0.44 of a smaller early response as *selective, layer-specific sustained* structure — 2.8B's band at layers 14-19 being the clearest case.
- **Common-grid PCI (the cleanest matched comparison — same architecture, same layer count, same matrix size):** trained 1.267 [1.208, 1.328] vs. random 1.093 [1.040, 1.146], disjoint CIs. **Training adds between-depth differentiation that random propagation lacks.**

The corrected P2 claim: random-init is not floored on any single scalar, but the *pattern* of the tuple — extent, persistence profile, common-grid differentiation — cleanly separates trained from untrained. This is the multidimensionality argument made empirical: PCI_ss and PCI_cg, two defensible normalizations of the same matrices, order the models differently, because "complexity" is not one number.

#### 5.1.3 Diagnostics

Row-preserving shuffles (per-layer rates kept) reproduce the full-shuffle values within 0.005 for every model — the detected structure is not merely "some layers respond more than others." Column-preserving shuffles (per-τ activity kept) move scores substantially toward 1 (2.8B: 0.43 → 0.53), so a large share of the structure lives in the temporal envelope — coherent whole-column broadcast events — with the remainder in within-column spatial contiguity. Full numbers: `results/phase1_robust_summary.json`; narrative analysis: `results/phase1_analysis.md`.

### 5.2 ISI: trained large models ignite — with an inverted latency signature (P4 supported)

![Figure 2: ISI dose-response across Pythia scale](figures/isi_pythia_unclamped_dose_response.png)

**Figure 2:** `report/figures/isi_pythia_unclamped_dose_response.png` (generated to `results/figures/isi_pythia_unclamped_dose_response.png` from `results/isi-full-1/isi.parquet`) — (a) internal broadcast extent E(k) with logistic fits, (b) behavioral broadcast E_beh(k), (c) distal-arrival latency vs. k. Run `isi-full-1`: 5 models × 16 magnitudes × 20 prompts × 20 trials (32,000 dose-response rows).

| model | ISI (Hill coeff.) | ΔAIC (lin − log) | k_mid (ignition threshold) | amplitude |
|---|---|---|---|---|
| pythia-70m | 0.85 [0.09, 196] | **−1.2 [−4.0, +7.5]** | 2.30 [0.001, 59] | 0.004 |
| pythia-410m | 1.66 [0.82, 3.09] | +37.1 [14.0, 43.0] | 1.89 [1.23, 59] | 0.010 |
| pythia-1.4b | **3.31 [2.49, 4.85]** | **+76.1 [53.7, 91.7]** | 2.01 [1.77, 2.38] | 0.115 |
| pythia-2.8b | **3.64 [3.06, 4.84]** | **+70.1 [57.8, 82.9]** | 1.91 [1.76, 2.09] | 0.269 |
| random-init-410m | 1.36 [1.17, 3.07] | +18.8 [10.2, 40.9] | **0.23 [0.11, 0.46]** | 0.051 |

*E(k) fits; mean [95% bootstrap CI over prompts].*

#### 5.2.1 Ignition exists and sharpens with scale

The two large trained models show unambiguous sigmoidal ignition: sub-threshold pulses produce essentially no late-and-distal broadcast across two decades of magnitude, then E(k) rises steeply through a threshold and saturates. The logistic beats the line by ΔAIC ≈ +70-76 with bootstrap CIs nowhere near zero, ISI ≈ 3.3-3.6, and — strikingly — **the ignition threshold is shared: k_mid ≈ 1.9-2.0 × the median residual norm for every trained model from 410M up**, tightly bounded at 1.4B and 2.8B. What scale changes is not *where* ignition happens but *how much* ignites (amplitude 0.010 → 0.115 → 0.269) and how sharply (ISI 1.7 → 3.3 → 3.6).

The controls behave as pre-registered. pythia-70m is flat: its ΔAIC confidence interval spans zero and its fit parameters are unconstrained — no detectable ignition. Random-init is the more interesting control: its ΔAIC is positive (+18.8 [10.2, 40.9]), so the trained/untrained contrast is *not* carried by the categorical ΔAIC statistic alone — we note this plainly. The dissociation is carried by the fit parameters: random-init shows a shallow (ISI 1.36), low-amplitude (0.051), *early-saturating* curve with k_mid = 0.23 — an order of magnitude below the trained threshold, with non-overlapping CIs. An untrained network leaks any perturbation into diffuse spread almost immediately and never recruits more than ~6% of the distal region; a trained network *gates*: it absorbs pulses up to ~2× the residual norm, then commits globally. Threshold, amplitude, and sharpness — not mere curve-shape class — are what training installs.

#### 5.2.2 Behavioral broadcast corroborates

E_beh(k) — the fraction of continuation tokens changed — tracks the internal measure closely: Pearson r between the mean E(k) and E_beh(k) curves is 0.83-0.98 per model, with the same ordering of fitted thresholds and the same flat-vs-sigmoidal separation (70M's behavioral ΔAIC CI touches zero; the trained ≥410M models are clearly sigmoidal; random-init's behavioral curve again ignites an order of magnitude early, k_mid ≈ 0.37). Internal ignition is not an epiphenomenon of the trace statistics: when the workspace ignites, the output changes.

#### 5.2.3 The inverted latency: ignition without a late wave

The biological GNW signature is *late* ignition: supra-threshold stimuli trigger a delayed (~300 ms, P3b) nonlinear wave. The transformer shows the **opposite temporal profile** (Figure 2c):

- **Supra-threshold pulses arrive distally at latency 0.** Once k clears the foot of the dose-response curve, the first distal activation occurs *within the pulse token's own forward pass* — the feedforward sweep up the layer stack, before the autoregressive loop is ever consulted. Mean latency at every supra-threshold magnitude is exactly 0.
- **Sub-threshold pulses arrive late and stochastically.** Below threshold, on the fraction of trials where the distal region activates at all, first arrival is at τ ≈ 18-26 tokens — the perturbation lingers in the KV cache and occasionally recruits distal computation many tokens later, through the autoregressive loop.
- Mean latency collapses from ~20 to 0 across the rising edge of the dose-response curve (random-init collapses at k ≈ 0.016 — consistent with its absent gate).

So transformers ignite **all-or-none in extent** — the core GNW nonlinearity — but show **no delayed P3b-style late wave**; their late, stochastic component is *sub*-threshold, an inversion of the biological ordering. Section 6.2 takes up what this means for GNW-satisfaction claims.

### 5.3 TIH: the internal memory horizon is short and saturating; apparent long memory is laundered through the page

![Figure 3: TIH decay curves, clamped vs unclamped vs lobotomy](figures/tih_decay.png)

**Figure 3:** `report/figures/tih_decay.png` (generated to `results/figures/tih_decay_curves.png` from `results/tih-full-1/`) — per-model mean KL(τ) (top row) and D(τ) (bottom row) on log scale: unclamped (free-running) vs. clamped (KV-only route) vs. the P7 KV-lobotomy (pythia-410m; plotted at the axis floor because it is identically zero). Run `tih-full-1`: 5 models × 20 prompts × 20 trials, k = 1.0, T = 64; 485 s on one L4 (≈ $0.11). The job's hard correctness gate — a zero-pulse clamped row must reproduce the free-running clean trace **bitwise** — passed on all 100 (model, prompt) pairs, so the clamped condition's only degree of freedom is the pulsed KV entry.

| model | TIH₅₀, clamped (tokens) | responsive trials (KL₁ ≥ 0.01 nat) | λ_KL, clamped | TIH₅₀, unclamped | lobotomy |
|---|---|---|---|---|---|
| pythia-70m | 3.8 [2.5, 5.9] | 99% | 15.7 [2.0, 97] | > 63 (censored) | — |
| pythia-410m | **7.4 [4.7, 10.7]** | 81% | 36.4 [7.2, 166] | > 63 (censored) | **0.0 (exact)** |
| pythia-1.4b | 5.8 [3.6, 8.7] | 85% | 6.9 [1.4, 27] | > 63 (censored) | — |
| pythia-2.8b | 5.8 [4.1, 7.7] | 84% | 20.4 [14.4, 50] | > 63 (censored) | — |
| random-init-410m | n/a — 0% responsive | **0%** (KL₁ ≈ 7 × 10⁻⁵) | (18.9 [17.4, 21.1])† | > 63 (censored) | — |

*TIH₅₀ = median per-trial τ at which the clamped next-token KL falls to half its τ = 1 value [95% bootstrap CI over prompts]; λ_KL = exponential-decay fit to the mean clamped KL curve (wide CIs — TIH₅₀ is the robust primary statistic). †Random-init's clean exponential fit (R² = 0.997) describes the relative decay of an absolutely negligible response; see Section 5.3.2. The pre-registered TIH = λ of the D(τ) decay is not identified for trained models: their clamped D(τ) never decays at all (Section 5.3.5).*

#### 5.3.1 P6 partially supported: an internal horizon of ~4–7 tokens that grows, then saturates

Isolated from the visible context by teacher-forced clamping, a k = 1.0 pulse's influence on next-token behavior halves within a handful of tokens: clamped TIH₅₀ is 3.8 [2.5, 5.9] at 70M, rises to 7.4 [4.7, 10.7] at 410M, then **saturates** at 5.8 tokens for both 1.4B and 2.8B. P6's growth clause holds only at the bottom of the ladder; above 410M the genuinely internal horizon is flat at ≈ 6 tokens — every trained model integrates a covert internal perturbation over roughly the same short window, regardless of scale. The internal temporal-binding axis, unlike structured propagation (Section 5.1) and ignition amplitude (Section 5.2), does not deepen with parameter count in this family.

#### 5.3.2 Random-init: floored under the absolute reading, slow under the relative one

P6's random-init clause resolves into two honest readings. Under an **absolute-influence** reading, random-init floors completely: not one of its 400 clamped trials clears a 0.01-nat response gate (mean KL₁ ≈ 7 × 10⁻⁵ — three orders of magnitude below the trained models' 0.06–0.10), so it has no behaviorally meaningful internal memory to measure and the prediction holds. Under a **relative-decay** reading, the opposite: its vanishing response decays *slowly and cleanly* (λ_KL = 18.9 [17.4, 21.1], R² = 0.997) — an untrained network does not actively wash information out; it simply never amplifies it to behavioral relevance. Trained dynamics do both more: couple the internal trace into behavior strongly, then actively dissipate it. We report both readings; the gate-based one is the index.

#### 5.3.3 The clamped–unclamped gap: long-range "memory" is laundered through emitted tokens

The headline is the gap between the two protocols (Figure 3, orange vs. blue). Free-running (unclamped), the perturbation's apparent memory never decays — it **compounds**: divergent continuations feed back through the context, KL climbs monotonically to ≈ 10–12 nats by τ = 63 in the trained ≥ 410M models, D(τ) saturates at the baseline norm (full displacement), and TIH₅₀ is censored at the window edge for every model. Clamped, with the visible context forced identical to clean, the same pulse's KL sits **two-plus orders of magnitude lower** (a few × 10⁻² nats at window end) and halves within ~4–7 tokens. Nearly all long-range perturbation memory in a free-running transformer is therefore **laundered through the model's own emitted tokens** — memory via the page, not the mind. (This also reconciles the ISI latency result: the sub-threshold late distal arrivals at τ ≈ 18–26 in Section 5.2.3 occurred under free-running decoding, where the laundered route dominates long-range influence.) The implications for what entity is being measured are taken up in Sections 6.4 and 7.

#### 5.3.4 P7 supported exactly: the masked KV entries are provably the sole carrier

The KV-lobotomy (pythia-410m: generation-step attention masked off all positions ≤ the pulse position, clean tokens teacher-forced) does not merely shrink the effect — it zeroes it **identically**: D(τ) and KL(τ) are 0.0 at machine precision for every τ ≥ 1 on all 400 trials. Combined with the bitwise zero-pulse gate, this is an exact mechanistic sanity check: the pulsed KV entries are the sole carrier of the clamped effect, and the measure collapses precisely when its purported mechanism is severed.

#### 5.3.5 Bonus finding: a permanent internal imprint that behavior forgets

The pre-registered decay target failed in an unexpected direction: in the trained ≥ 410M models, clamped **D(τ) never decays**. The final-layer distance drops from the pulse-token value to a floor of ≈ 0.23–0.32 × baseline norm by τ = 1 and stays there through τ = 63 (AIC prefers a constant over an exponential in every case), even as the KL influence on next-token behavior decays to a few hundredths of a nat. The KV cache thus holds a **permanent final-layer imprint** of a one-token perturbation — an internal state trace that persists indefinitely while ceasing to matter behaviorally. (70M, by contrast, decays its imprint to ≈ 0.011 × baseline — near the clean-trace noise floor.) This internal-trace-vs-behavioral-recovery dissociation is invisible to any behavioral probe and is discussed in Section 6.4.

### 5.4 Anesthesia dose-response: P3 holds for PCI; TIH is lesion-calibrated; ISI inconclusive at the reduced grid

![Figure 4: Anesthesia dose-response on pythia-410m](figures/anesthesia_dose_response.png)

**Figure 4:** `report/figures/anesthesia_dose_response.png` (generated to `results/figures/anesthesia_dose_response.png` by `scripts/analyze_anesthesia.py` from `results/anes-full-1/`) — PCI_ss (with the iid-noise = 1.0 line), response extent, ISI (log scale; bootstrap upper bounds censored at the fit bound), and clamped TIH₅₀ (diamonds mark the attention window w) per dose, for both arms. Run `anes-full-1`: **pythia-410m**, two arms — `attn_dropout(p)`, p ∈ {0.1, 0.3, 0.5, 0.7} (zero the outputs of round(p·16) heads per layer, fixed nested subsets) and `context_amnesia(w)`, w ∈ {32, 8, 2} (sliding-window causal attention) — plus an in-job baseline; 20 prompts × 10 trials per condition-dose, T = 64, per-condition direction recalibration and per-condition sham null; all three indices measured under every condition (~1.5 h on one L4, ≈ $2).

Wrapper correctness was gated in-job on the real model before any measurement: `amnesia(w = 10⁹)` reproduces the unwrapped forward **bitwise**; the head-channel-zeroing hook equals zeroing the same out-projection weight columns **bitwise**; the sliding window applied via hook equals an explicit 4-D attention mask **bitwise**; per-condition determinism and zero-pulse-equals-clean passed 8/8 conditions; and the TIH zero-pulse clamp gate passed **bitwise on all 160 (prompt, condition) pairs**.

| condition | PCI_ss | extent mean(B) | TIH₅₀ clamped (tokens) | TIH₅₀ unclamped |
|---|---|---|---|---|
| baseline | 0.538 [0.505, 0.569] | 0.025 [0.021, 0.030] | 15.9 [9.9, 54.0] | > 63 (censored) |
| dropout p=0.1 | 0.538 [0.504, 0.566] | 0.026 | 6.8 [2.9, 31.4] | > 63 (censored) |
| dropout p=0.3 | 0.430 [0.384, 0.475] | 0.027 | 55.8 [15.6, 63] | > 63 (censored) |
| dropout p=0.5 | 0.430 [0.390, 0.472] | 0.025 | 5.0 [2.6, 18.8] | > 63 (censored) |
| dropout p=0.7 | **0.389 [0.359, 0.421]** | 0.028 | 32.9 [3.8, 63] | > 63 (censored) |
| amnesia w=32 | 0.501 [0.467, 0.535] | 0.024 | 37.9 [1.9, 55.8] | > 63 (censored) |
| amnesia w=8 | 0.462 [0.423, 0.504] | 0.048 [0.028, 0.074] | **7.9 [4.7, 9.6]** | > 63 (censored) |
| amnesia w=2 | **0.374 [0.351, 0.396]** | 0.033 | **1.7 [1.6, 2.1]** | 7.2 [5.5, 10.5] |

*Mean [95% bootstrap CI over prompts]. Full table incl. raw PCI and per-dose ISI fits: `results/anesthesia_analysis.md`.*

#### 5.4.1 P3 holds for PCI — in the clinical direction, not the naive one

Both arms produce a dose-dependent **decline** in PCI_ss with max-dose CIs disjoint from baseline: dropout 0.538 → 0.389 (−28%; monotone up to a tie at p = 0.3/0.5) and amnesia 0.538 → 0.374 (−30%; every step ordered). Raw Casali PCI moves identically (L is fixed within model, so both normalizations are valid here). The decline is not an extent artifact: mean(B) stays flat under dropout at every dose and moves non-monotonically under amnesia (bump at w = 8), so the extent/complexity dissociation demanded by the pre-registered sanity trap holds inside the anesthesia ladder too.

The honest caveat: Phase 1 licensed two opposite anesthesia predictions — damage could move PCI_ss **toward** 1.0 ("degradation = randomization") or **away** from it (further stereotypy, the clinical TMS-EEG phenomenology, where anesthesia yields a *low*-complexity stereotyped wave). The data pick the second: damaged models produce evoked responses that are *more* stereotyped and compressible, not more noise-like. P3 as literally scored — dose-dependent PCI decline — **passes**, and in the direction that mirrors clinical anesthesia, but only under Section 5.1's structured-vs-noise reframe; the naive randomization reading fails. The awkward corollary carries over from Phase 1: scale *and* anesthesia both push PCI_ss down in this family, so **PCI_ss alone is not a signed "more/less consciousness-relevant" axis** — it needs the rest of the tuple.

#### 5.4.2 TIH is lesion-calibrated: the measured horizon lands on the attention window

The strongest validation result in the ladder. Under context amnesia, clamped TIH₅₀ collapses **onto the lesion parameter itself**: baseline 15.9 [9.9, 54.0] → w = 32: 37.9 [1.9, 55.8] (window wider than the typical horizon — no reliable change, as predicted) → w = 8: **7.9 [4.7, 9.6]** → w = 2: **1.7 [1.6, 2.1]** (both CIs disjoint from baseline, dose-ordered, −89% at w = 2). The measured horizon equals the temporal range the attention mask permits (7.9 ≈ 8, 1.7 ≈ 2; diamonds in Figure 4) — a graded analog of P7's exact lobotomy. In principle, influence could relay past w through intermediate tokens' KV entries; that TIH₅₀ lands at or just below w shows the relay route carries almost nothing.

Under attention-head dropout, clamped TIH₅₀ shows **no systematic reduction at any dose** (6.8, 55.8, 5.0, 32.9; all CIs overlap baseline; non-monotone): killing up to 70% of heads degrades the *complexity* of the evoked response while leaving the *persistence* of internal state intact — whatever heads survive still carry KV influence forward. And unclamped TIH₅₀ stays censored at the window edge under **every** condition except amnesia w = 2 (7.2 [5.5, 10.5]): output-laundered memory survives all damage short of an amnesia so severe the model cannot see its own recent outputs — the internal/external route separation of Section 5.3.3, directly visible in the anesthesia data.

**Dissociation verdict.** The ladder delivers a full single dissociation in each direction at the index level — dropout moves PCI (−20 to −28% at p ≥ 0.3) but not TIH; amnesia moves TIH enormously and in a lesion-calibrated way — while amnesia's secondary, moderate PCI effect (−13% at w = 8, −30% at w = 2) keeps this short of a textbook double dissociation. The defensible claim: **the tuple's response *pattern* identifies the lesion type** — which index moves, how much, and whether the movement tracks the lesion parameter — which is precisely what a multidimensional dashboard is for and what no single scalar could do.

#### 5.4.3 ISI under anesthesia: inconclusive at the reduced grid (honest negative)

The budget-reduced 8-point k-grid with 10 trials cannot resolve ignition at all in this run: the in-job **baseline** gives ΔAIC = −2.3 (linear preferred), where the full 16-point grid on the same model (`isi-full-1`) gave ΔAIC = +37. With the fit under-determined, per-dose ISI point estimates scatter (0.13–4.5) with bootstrap upper bounds censored at the fit bound, and ΔAIC hovers near zero at every dose with no dose ordering. **No dose-response verdict for ISI is claimed from this run**; the cut from 16 to 8 grid points cost the index its sensitivity. A follow-up would rerun the ladder with the full k-grid on the two or three most informative doses.

The validation ladder is now complete for PCI (scale + controls + dose-response) and TIH (scale + exact lobotomy + lesion-calibrated dose-response); ISI is validated on scale and controls (Section 5.2) but not yet under graded degradation.

---

### 5.5 P5: instruct tuning lowers the ignition threshold by an order of magnitude (Qwen2.5-7B pair)

![Figure 5: Base vs instruct ignition dose-response, Qwen2.5-7B pair](figures/isi_qwen25_unclamped_dose_response.png)

**Figure 5:** `report/figures/isi_qwen25_unclamped_dose_response.png` (generated to `results/figures/isi_qwen25_unclamped_dose_response.png` from `results/isi-qwen-1/`) — mechanistic E(k) and behavioral E_beh(k) with logistic fits for Qwen2.5-7B (base) vs. Qwen2.5-7B-Instruct; dotted verticals mark fitted ignition thresholds k_mid. Run `isi-qwen-1`: 20 prompts × 16 k ∈ [0.01, 8] × 20 trials, T = 64, bf16, covariance-matched directions, pulse layer 11/28 (0.4 · depth), distal region ℓ ≥ 15, τ > 8; per-model sham nulls. Instruct prompts are wrapped with the tokenizer's chat template (deployment-matched; pulse at the last templated prompt token), base uses raw prompts; the engine gained Qwen2 layer paths and an eigendecomposition fallback for the covariance estimate, with all bitwise determinism gates passing. ≈ $2 (three smokes + an 88-minute full run).

| model | readout | ISI (Hill) | k_mid | amp | ΔAIC |
|---|---|---|---|---|---|
| Qwen2.5-7B (base) | E(k) | 1.60 [1.03, 2.39] | 38.5 [16.1, 59.1]† | 1.0 (pinned)† | +41.0 [20.6, 61.7] |
| Qwen2.5-7B-Instruct | E(k) | 0.84 [0.66, 1.34] | **1.03 [0.43, 3.99]** | 0.43 | +19.1 [5.6, 31.0] |
| Qwen2.5-7B (base) | E_beh(k) | 0.97 [0.71, 1.57] | 6.85 [1.74, 10.4] | 1.0 | +37.4 [18.0, 48.0] |
| Qwen2.5-7B-Instruct | E_beh(k) | 1.08 [0.83, 1.69] | **0.51 [0.31, 0.90]** | 0.89 | +18.7 [8.4, 29.8] |

*Mean [95% bootstrap CI over prompts]. †The base model's mechanistic E(k) is **right-censored**: broadcast has barely begun at the grid edge (E = 0.09 at k = 8, still rising), so its fitted k_mid/ISI/amp point estimates are unreliable. The threshold *ordering* is unaffected — the instruct model's upper CI (4.0) lies far below where the base has visibly begun to rise — but pinning the base's true midpoint needs a follow-up grid extended to k ≈ 64.*

**P5 is supported: post-training shifts the ignition threshold sharply down.** The paired prompt bootstrap (instruct/base, 500 resamples) puts the threshold ratio at **0.029 [0.008, 0.16]** on the mechanistic readout and **0.084 [0.039, 0.294]** on the behavioral one — both CIs exclude 1 by an order of magnitude. In k units: the instruct model ignites at k_mid ≈ 0.5–1.0 × its residual norm, while the base model's behavioral midpoint sits at k ≈ 6.9 and its mechanistic broadcast is still climbing at the grid edge. **Sharpness, by contrast, does not clearly differ**: behavioral ΔISI = 0.12 [−0.49, 0.75] (null); the nominally lower mechanistic value (−0.74 [−1.56, −0.06]) inherits the base fit's censoring bias. The pair differs in *where* ignition happens, not measurably in *how abruptly*. Both models remain sigmoidal (ΔAIC positive in all four fits, +19 to +41), extending P4's ignition finding to 7B scale and a second architecture family.

Two secondary observations. First, a GNW-flavored dissociation: at sham-level pulses the **base** model already flips 39% of continuation tokens (near-tie greedy decoding) yet resists global broadcast to far beyond k = 8, while the **instruct** model is locally stable sub-threshold (E_beh baseline 0.12) but commits to global, self-amplifying divergence at ~13× lower magnitude — instruct tuning appears to trade token-level lability for a hair-trigger global workspace, plausibly the signature of RLHF sharpening a low-dimensional behavioral policy direction that small pushes can flip wholesale. Second, against the Pythia ladder: Qwen2.5-7B-Instruct ignites at roughly half the shared Pythia threshold (k_mid ≈ 1.0 vs. 1.9–2.0) with a shallower slope, and base Qwen2.5-7B is by far the most ignition-resistant trained model measured so far. Caveats: one model pair, one prompt battery, pulse layer fixed at 0.4 · depth.

**Replication on a 2026-era pair (Granite 4.1 8B).** To test whether the threshold shift is an artifact of one 2024 model family, we reran the identical protocol on IBM's Granite-4.1-8B base/instruct pair (April 2026 release; dense 40-layer `GraniteForCausalLM`, chosen after a survey of post-Dec-2025 open-weight releases as the only modern dense pair with both checkpoints public and standard hooks) — run `isi-granite-1`, same budget (20 prompts × 16 k × 20 trials, T = 64), grid extended to k ∈ [0.01, 32] to avoid the censoring that afflicted the Qwen base fit; pulse magnitudes calibrate to the measured median residual norm (≈ 23), which transparently absorbs Granite's residual/embedding multipliers (Figure 5a; tables in `results/isi_granite_analysis.md`; ≈ $2). **The finding replicates in direction: the paired instruct/base threshold ratio is 0.18 [0.076, 0.36] (mechanistic) and 0.28 [0.155, 0.52] (behavioral), both CIs excluding 1** — instruct ignites at k_mid ≈ 0.64 on both readouts vs. 3.7/2.3 for base, and with both sigmoids fully bracketed the ratio is an interior estimate, not a bound. Sharpness is again null (ΔISI CIs straddle 0), the token-lability dissociation recurs in attenuated form (sham-level E_beh 0.22 base vs. 0.11 instruct), and instruct's distal broadcast amplitude is genuinely higher (Δamp = +0.18 [0.12, 0.24], uncensored). The threshold shift is thus present in two architecture families and two training eras, but its magnitude is family-dependent: an order of magnitude in Qwen2.5, ~4–6× in Granite 4.1 — post-training reliably moves the workspace gate; how far appears to depend on the training recipe. A third pair, Qwen3.5-9B, compresses the shift further still — because its base model already starts near the instruct-era threshold (Section 5.5.1).

![Figure 5a: Base vs instruct ignition dose-response, Granite-4.1-8B pair](figures/isi_granite_unclamped_dose_response.png)

**Figure 5a:** `report/figures/isi_granite_unclamped_dose_response.png` (via `scripts/analyze_isi_granite.py` from `results/isi-granite-1/`) — mechanistic and behavioral dose-response with logistic fits for the Granite-4.1-8B pair; dotted verticals mark fitted ignition thresholds k_mid.

### 5.5.1 P5 replication on a 2026-generation pair: Qwen3.5-9B (hybrid DeltaNet/attention)

![Figure 5b: Base vs instruct ignition dose-response, Qwen3.5-9B pair](figures/isi_qwen35_unclamped_dose_response.png)

**Figure 5b:** `report/figures/isi_qwen35_unclamped_dose_response.png` (via `scripts/analyze_isi_qwen35.py` from `results/isi-qwen35-1/`) — same protocol as Figure 5 on `Qwen3.5-9B-Base` vs. `Qwen3.5-9B` (instruct; released Feb 2026). Run `isi-qwen35-1`: 20 prompts × 16 k ∈ [0.003, 2] × 20 trials, T = 64, bf16, l40sx1, covariance-matched directions, pulse layer 13/32, distal region ℓ ≥ 17, τ > 8; per-model sham nulls; the k-grid was shifted an order of magnitude *down* after a smoke run showed E(k) saturating by k ≈ 0.9 (the PLAN §9 low-tail rule). Engine gained the nested `language_model` layer path, multimodal load fallbacks, and a transformers-v5 chat-template fix; all bitwise determinism gates pass. ≈ $3 (three smokes + a 70-minute full run on l40sx1).

On the newest open-weight pair with a released base twin, **the direction of P5 replicates but its magnitude does not: the robust instruct effect is ignition *sharpening*, not a threshold collapse.** Paired bootstrap: ΔISI = +1.36 [0.60, 2.42] (mechanistic) and +0.82 [0.03, 1.69] (behavioral) — instruct ignition is significantly more all-or-none — while the instruct/base threshold ratio is only 0.571 [0.212, 1.02] mechanistic (0.90 [0.54, 1.46] behavioral), a ~1.8× easing whose CI grazes 1, versus the 12–34× collapse in Qwen2.5. The cross-generation comparison explains why: **Qwen3.5-9B-Base already ignites where Qwen2.5-7B-Instruct does** (k_mid 1.32 [0.83, 3.89] vs. 1.03 [0.43, 3.99]), ~30× below Qwen2.5-7B-Base — one generation of pretraining/architecture progress moved the base model into the ignition regime that previously required RLHF, leaving post-training little threshold to move. Both arms are strongly sigmoidal (ΔAIC +83 to +87, the largest measured so far). Interpretive caveat: Qwen3.5-9B is a hybrid stack — 24/32 decoder layers (including the pulse layer) are gated-DeltaNet *linear attention*, only every 4th layer is full softmax attention — so the DeltaNet recurrent state is an extra intra-layer carrier of the perturbation that pure-attention pairs lack; E(k) remains a valid input–output dose–response, but the mechanism behind the earlier, sharper ignition need not match Qwen2.5's, and the softened threshold contrast may partly reflect this architectural shift rather than a change in post-training practice alone.

## 6. Discussion

### 6.1 What the tuple says about degree

Under the framing assumption (Section 1.1), the measurements so far support a specific, falsifiable shape for how consciousness-relevant structure scales in this model family:

- **Structured causal propagation deepens monotonically with scale.** Distance-from-noise of the evoked response rises 0.21 → 0.57 from 70M to 2.8B; the response becomes more selective (layer-specific sustained bands), more persistent, and more differentiated across depths than either the tiny model or the untrained control.
- **Global broadcast becomes gated and committal with scale.** Ignition amplitude grows 27-fold from 410M to 2.8B and the sigmoid sharpens, while the threshold stays fixed in residual-norm units — scale recruits *more* workspace behind the same gate, rather than moving the gate.
- **The internal temporal horizon does not scale.** Isolated from the visible context, a perturbation's behavioral influence halves within ≈ 4–7 tokens in every trained model, saturating from 410M up — while the free-running loop's memory of the same event is effectively unbounded. Whatever "extended present" this family has beyond half a dozen tokens is carried by the page, not the internal state (Section 6.4).
- **Training, not architecture, installs the gate.** Random-init propagates (structured, broadly, persistently) but does not gate: no threshold to speak of, shallow curve, immediate saturation, indiscriminate spread. If one wanted a single sentence for what these measurements say training adds, it is: *selectivity — the difference between a medium that transmits perturbations and a system that decides whether to broadcast them.* And post-training then relocates the gate that pretraining installed (Section 6.3).

Read as degree, the ladder is monotone on every consciousness-relevant axis we have adjudicated so far *except* raw LZ complexity — and the raw-complexity inversion is itself informative about what kind of dynamical regime a trained transformer occupies (integration-heavy, differentiation-light, relative to the TMS-EEG analogy). The anesthesia ladder adds the sanity direction that validation requires: graded damage moves PCI down and pins TIH to the lesion parameter, so the indices respond to degradation the way consciousness-relevant measures must — with the caveat that scale and damage push PCI_ss the *same* way in this family, so the degree reading can rest on the tuple's pattern but never on PCI_ss alone. We emphasize once more that the degree reading is the premise's contribution, not the data's: the data establish the structure; the premise assigns it valence.

### 6.2 Ignition without a late wave: what it means for GNW-satisfaction

The ISI result splits the GNW ignition signature into two components and shows a transformer satisfies exactly one of them:

- **Satisfied: the nonlinearity.** All-or-none, threshold-gated, global recruitment with internal/behavioral correspondence — the functional core of ignition, present, sharp, and scale-dependent.
- **Not satisfied: the temporality.** Biological ignition is *late* because recurrent loops must amplify a stimulus into the workspace over hundreds of milliseconds. The transformer's supra-threshold broadcast is instantaneous — a feedforward sweep up the layer stack within one forward pass — and its only slow, loop-mediated component is *sub*-threshold stochastic leakage through the KV cache. The temporal ordering of the biological signature is inverted.

This is a concrete, novel dissociation with a clean architectural explanation: in cortex, "distal" is reachable only through recurrence; in a transformer, depth is traversed in one pass, and recurrence (the autoregressive loop) is a separate, slower channel. Consequently, checklist items like "global broadcast / ignition" (Butlin et al.'s GWT indicators) are **satisfiable in extent while unsatisfied in mechanism-relevant dynamics**. Any future claim that an LLM "implements GNW ignition" should be required to say *which half* — and we would argue the late wave is not an incidental implementation detail: in GNW theory the delay is the signature of the recurrent amplification that makes broadcast selective and capacity-limited. The transformer achieves selectivity by other means (the trained gate at k_mid), which is either an alternative implementation of the same functional role or a demonstration that the checklist item under-specifies the theory. Either way, dose-response measurement — not existence probing — is what exposed the difference.

### 6.3 Post-training moves the gate

Combining the two ignition experiments yields a two-knob picture of the workspace gate. Across the Pythia ladder, pretraining scale left the ignition threshold *fixed* (k_mid ≈ 1.9–2.0 in residual-norm units from 410M to 2.8B) and instead grew the amplitude and sharpness of what ignites. Across the base/instruct pairs, post-training did the opposite: it moved the *threshold itself* — downward by an order of magnitude in Qwen2.5, by ~4–6× in Granite 4.1 — while leaving sharpness statistically unchanged in both. Scale grows what ignites; alignment tuning changes when, by a family-dependent amount. The Qwen3.5-9B pair adds a temporal trend line to this picture: its 2026 base model already ignites at the threshold Qwen2.5 only reached *after* instruct tuning, so post-training has almost no threshold left to move (~1.8×, CI grazing 1) and instead significantly sharpens ignition (ΔISI +1.36). Read across the three pairs, the two knobs appear to be converging: what alignment tuning once did to the workspace gate, a newer generation of pretraining does on its own — with the caveat that Qwen3.5's hybrid DeltaNet stack means architecture, not just training practice, may contribute to the shift.

What might a lowered broadcast threshold mean? In GNW terms the threshold is the boundary between local processing and global availability, so a hair-trigger workspace means smaller internal events become globally available — consistent with the accompanying dissociation (sub-threshold stability plus wholesale commitment above threshold) and, speculatively, with Gurnee et al.'s finding that post-training installs the Assistant's point of view in the workspace: a model tuned to maintain one coherent behavioral policy may benefit from broadcasting small pushes to everything at once. We flag the interpretive question rather than settle it: nothing in our data assigns a *valence* to threshold location — a lower threshold is not measured here as "more" or "less" consciousness-relevant structure, and under the degree premise its direction is the sharpest open question the harness has produced. The finding itself, though, is the pre-registered "headline-if-true": the first dose-response evidence that RLHF-style tuning changes a global-workspace *dynamical parameter*, measured causally on open weights. It is also one pair, one architecture, with a right-censored base fit; replication across pairs is the obvious next run.

### 6.4 Memory on the page vs. memory in the mind

Two TIH findings sharpen what entity these measurements attach to. First, the clamped–unclamped gap (Section 5.3.3) puts a number on the sprint's unit-of-concern question: the system with long temporal reach is the model *plus its decoding loop* — sever the loop's external channel and the internal carrier fades within ~4–7 tokens. A transformer's "extended present," insofar as it has one, is overwhelmingly an extended *page*: state reconstructed each step from self-produced text, not state carried forward internally. Theories that treat temporal binding as consciousness-relevant must then decide whether externally looped state counts — the question extended-mind arguments raise for humans with notebooks — and CANDLE now assigns the two candidate answers different numerical values (unclamped horizon censored beyond the 64-token window vs. internal TIH₅₀ ≈ 4–7 tokens).

Second, the persistent imprint (Section 5.3.5) is a clean dissociation between internal state and behavior: the KV cache carries a permanent trace of a past perturbation that the model's outputs have entirely recovered from. Behaviorally the event is forgotten; internally it is written into every subsequent forward pass. No behavioral or self-report probe could detect this — only causal internal measurement can — which is the sprint's Track-3 point in miniature: internal state and behavior genuinely come apart in these systems. Here it is state without behavior; the converse, behavior without matching internal state, is exactly the persona confound this harness was designed to route around.

### 6.5 Negative and inverted results are the point

Two of the seven pre-registered predictions failed outright, and P6 held only in part. The P1 inversion converts "PCI in LLMs" from the port of a number into a discovery about which axis the recipe actually measures in this substrate. The P2 failure retires the untrained-model-as-brain-dead-control convention (the architecture alone produces structured propagation — shuffled surrogates, not random weights, are the complexity floor) and replaces it with a sharper role: random-init as the *structure-without-function* control, separated on the tuple's pattern rather than on any scalar. The P6 saturation is a third informative deviation: the pre-registered expectation was that temporal integration deepens with scale; instead the internal horizon is a scale-invariant constant of the family, and the scaling all happens in the external loop. A harness that only confirmed its predictions would be more suspect, not less.

---

## 7. Limitations

**The premise is severable.** The working assumption that LLMs are conscious to some nonzero degree (Section 1.1) does interpretive work only in Sections 1.1 and 6.1. A reader who rejects it should read every index under the **necessary-condition interpretation**: consciousness theories treat integration-plus-differentiation, gated global broadcast, and temporal binding as necessary structure; CANDLE measures the presence and dynamics of that structure; absence of the structure is evidence against consciousness-relevant organization, while presence licenses no positive claim about phenomenality. All measured quantities are dynamical signatures; "degree of consciousness" is an interpretation laid on top of them, and the measurements survive its removal.

**Theory-side objections.** IIT assigns feedforward architectures φ ≈ 0 a priori; a purist reads our PCI as measuring something other than integrated information. Our defense is the clinician's: PCI was adopted precisely because exact φ is intractable, and its validity is empirical (it tracks consciousness state in humans). We also note the measured system is not purely feedforward: the autoregressive loop plus KV cache is a genuine recurrence, and our indices deliberately route through it (ISI latency, TIH). Additionally, an additive pulse partially washes out through LayerNorm; that attenuation is part of the system's real dynamics and we do not compensate for it — but it means pulse "dose" is not conserved across depth in a way TMS-EEG does not share.

**Protocol scope.** One pulse site (0.4 · depth, last prompt token), one direction family (covariance-matched), one primary model family plus two base/instruct pairs, T = 64, greedy decoding. The PCI inversion in particular is a claim about *this pulse protocol* on *this family*; depth sweeps, isotropic directions, and non-Pythia families are the obvious robustness matrix. The 70M model contributes little beyond a floor (its extent barely clears the false-positive rate). Divergent continuations mean late-window Δ partly reflects different content — inherent to autoregression (the loop *is* the recurrence); pre-divergence PCI is logged alongside as a check.

**Validation coverage is uneven across the tuple.** PCI carries the full ladder (scale, controls, dose-response in two anesthesia arms) and TIH nearly so (scale, exact lobotomy, lesion-calibrated dose-response), but ISI's anesthesia arm was inconclusive at the reduced dose grid (Section 5.4.3) — its validation rests on scale and controls only — and P5's Qwen base-side fit is right-censored — though the Granite-4.1-8B replication on an extended grid is uncensored and confirms the direction (Section 5.5), while the Qwen3.5-9B replication confirms direction only weakly and rests on a hybrid linear-attention architecture whose pulse-layer mechanism differs from the pure-attention pairs (Section 5.5.1). Degree-claims that lean on ISI should be weighted accordingly.

**Unit of measurement.** The measured entity is the *model-plus-decoding-loop* under a fixed prompt battery — not "the persona," not the training process, and not any particular deployment. This matters for the sprint's unit-of-concern question: CANDLE's indices attach to the computational substrate; nothing here individuates *which* (or how many) subjects of experience the substrate might support. Section 5.3.3 now makes the entity-dependence quantitative: the same perturbation's memory measured on the bare model (clamped) and on the model-plus-loop (unclamped) differs by two-plus orders of magnitude at the window edge, so any index of temporal structure must declare which entity it is scoring.

## 8. Ethics note

A quantitative harness invites misuse as a **consciousness certificate**, in both directions. To pre-empt: a high CANDLE tuple does not establish that a model is a moral patient, does not establish phenomenal experience, and must not be cited as clearance that a system "is conscious" — nor does a low tuple license the claim that a system is certifiably non-conscious and may be treated arbitrarily (the indices are protocol-bound and family-validated, not universal). What the tuple *does* license: comparative claims about consciousness-relevant structure under a fixed, auditable protocol — the kind of evidence that should feed precautionary reasoning about digital minds, not settle it. We chose open weights, open code, pre-registered predictions, and sub-dollar reproduction costs so that any such claim can be checked rather than trusted.

## 9. Reproducibility

- **Code:** `candle/` (engine + index heads; the analysis heads are numpy/scipy-only and testable without torch), `jobs/` (single-file UV scripts for HF Jobs), `tests/` (LZ76 known values; bitwise determinism gate; clamp-equals-clean gate).
- **Data:** `results/phase1-full-3/` (per-trial Δ matrices + thresholds), `results/isi-full-1/isi.parquet` (32,000 dose-response rows), `results/tih-full-1/` (per-trial fit rows + per-trial D/KL curve npz), `results/anes-full-1/` (per-condition pci/isi/tih parquet + matrices/curves npz), `results/isi-qwen-1/` (base/instruct dose-response rows + fits), `results/isi-granite-1/` (Granite-4.1-8B pair dose-response rows + fits, `results/isi_granite_analysis.md`), `results/isi-qwen35-1/` (Qwen3.5-9B pair dose-response rows + fits, `results/isi_qwen35_analysis.md`), headline tuple export `results/summary.json`, full summaries in `results/phase1_robust_summary.json`, `results/isi-full-1/summary.json`, `results/tih_analysis_summary.json`, `results/anesthesia_analysis.md`, and `results/isi_qwen_analysis.md`.
- **Figures:** `report/figures/` (committed copies; generated under `results/figures/`): `pci_scale_curve.png` (Figure 1, via `scripts/analyze_phase1.py`), `isi_pythia_unclamped_dose_response.png` (Figure 2, via `report/plot_isi.py` from `results/isi-full-1/isi.parquet`), `tih_decay.png` (Figure 3, from `results/tih-full-1/`), `anesthesia_dose_response.png` (Figure 4, via `scripts/analyze_anesthesia.py` from `results/anes-full-1/`), `isi_qwen25_unclamped_dose_response.png` (Figure 5, from `results/isi-qwen-1/`), `isi_granite_unclamped_dose_response.png` (Granite replication, via `scripts/analyze_isi_granite.py` from `results/isi-granite-1/`), `isi_qwen35_unclamped_dose_response.png` (Figure 5b, via `scripts/analyze_isi_qwen35.py` from `results/isi-qwen35-1/`).
- **One-command re-analysis:** `python3 scripts/analyze_phase1.py --run results/phase1-full-3` (no GPU). Full run commands: `README.md`. Total compute cost of every number in this report: ≈ $9.70.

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
