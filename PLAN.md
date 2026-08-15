# CANDLE: Consciousness-Adjacent Numerical Diagnostics for Language-model Evaluation

**Handoff spec for a Claude Code implementation session.**
Target event: Apart Research Digital Minds Sprint (Aug 14–16, 2026). Tracks: 3 (Introspection & internal states, via mechanistic ground truth) + 6 (Open/Novel). Deliverable: research report (PDF) + this codebase + optional demo.

---

## 0. TL;DR for the implementing agent

Build a Python harness that takes any HuggingFace open-weight causal LM and outputs a **3-tuple of consciousness-relevant indices**, each grounded in a major neuroscientific theory of consciousness and each computed via *causal perturbation of internal activations* (not behavior, not self-report):

| Index | Theory analog | One-line definition |
|---|---|---|
| `LLM-PCI` | Perturbational Complexity Index (Casali et al. 2013, IIT-adjacent) | Lempel-Ziv complexity of the binarized layer×token "evoked response" to a standardized residual-stream pulse |
| `ISI` (Ignition Sharpness Index) | Global Neuronal Workspace "ignition" (Dehaene) | Nonlinearity (sigmoid steepness) of the dose–response curve: perturbation magnitude → downstream broadcast extent |
| `TIH` (Temporal Integration Horizon) | Extended present / temporal binding | Causal half-life (in tokens) of a KV-cache perturbation's influence on future computation, beyond what's recoverable from visible context |

All three share **one perturbation engine** (forward hooks that inject vectors into the residual stream / KV cache and record activations). Build the engine once; the three indices are analysis heads on top.

**Do NOT aggregate into a single scalar.** The output is the tuple. The report defends multidimensionality (Bayne et al. argue "levels of consciousness" may not be well-ordered).

**Framing discipline (important for judges):** everywhere in code, docs, and report, these are "consciousness-*relevant* structural indices" / "necessary-condition probes," never "consciousness detected." The harness measures whether LLMs have the *dynamical signatures* that consciousness theories treat as necessary — integration+differentiation, nonlinear global broadcast, temporal binding — and how those signatures vary with scale, training stage, and "anesthesia" interventions.

---

## 1. Prior art & novelty positioning (read before writing the report)

Cite these; differentiate against them explicitly:

- **Casali et al. 2013, *Sci Transl Med*** — original PCI: TMS pulse → EEG → binarize significant sources → Lempel-Ziv. We port the recipe, not just the vibe. Novelty: nobody has run the faithful pulse→spatiotemporal-echo→LZ recipe on transformer residual streams as a standardized cross-model index.
- **arXiv 2601.11622 (Jan 2026), "Dynamical Systems Analysis Reveals Functional Regimes in LLMs"** — closest prior art for PCI-in-LLMs. They add Gaussian noise to *weights* ("damaged" condition) and analyze complexity/metastability of *spontaneous generation dynamics*. We differ: (a) transient *activation* perturbation, not persistent weight damage — the true TMS analog; (b) evoked-response statistics against a matched null distribution, per Casali; (c) an index designed for *cross-model comparison* with a validation ladder. Frame ours as the "evoked" complement to their "spontaneous/lesion" approach.
- **Anthropic, July 2026, "Verbalizable Representations Form a Global Workspace in Language Models" (J-space / J-lens)** — found a compact, causally privileged, broadcast-like workspace in Claude. This is *motivation*, not competition: they established workspace **existence** in one closed model; we quantify workspace **dynamics** (ignition nonlinearity) comparatively on open weights. They did not measure dose–response sharpness. ISI is the novel contribution here.
- **Anthropic 2025 concept-injection introspection** — explicitly out of scope (user constraint + it's a listed replication task in the sprint's Track 3). Our ground truth is mechanistic, not self-report.
- **Butlin, Long et al. 2023, "Consciousness in AI"** — indicator-property checklist. We convert three of their qualitative indicators into continuous, comparable measurements. This is the report's headline framing: *from checklist to dashboard*.
- **Tononi/IIT & feedforward-zero-phi** — acknowledge that IIT purists assign transformers φ≈0 a priori; PCI is the *empirical proxy* that sidesteps exact-φ intractability, exactly as in clinical practice.

---

## 2. Environment & models

```
python >= 3.10
torch, transformers, accelerate
nnsight  (preferred: clean intervention API, remote-execution option)
  — fallback: transformer_lens (great for GPT-2/Pythia; check model coverage)
numpy, scipy, pandas, matplotlib, seaborn
antropy or custom LZ76 implementation (write our own LZ76, it's ~30 lines, avoids dependency risk)
```

**Model ladder** (all HF open weights; pick based on available GPU — everything below runs on a single 24–48 GB GPU in fp16/bf16; use `device_map="auto"`):

- **Scale sweep (primary validation axis):** Pythia suite: `pythia-70m`, `pythia-410m`, `pythia-1.4b`, `pythia-2.8b`, `pythia-6.9b` (same data, same arch family → clean scaling curve).
- **Base vs. instruct pairs:** `Qwen2.5-7B` vs `Qwen2.5-7B-Instruct`; `Llama-3.1-8B` vs `Llama-3.1-8B-Instruct` (or newest equivalents available on the machine — check what's cached/downloadable).
- **Null model (must floor all indices):** `pythia-410m` with re-initialized weights (`model.apply(model._init_weights)` or load config only). This is the "brain-dead" control.

If compute is tight: minimum viable = 3 Pythia sizes + 1 base/instruct pair + random-init control.

**Prompt battery:** 20 prompts, fixed seed, mixed register (narrative, reasoning, dialogue, code, list-like). Store in `prompts.json`. All indices are averaged over prompts; report per-prompt variance.

---

## 3. Shared perturbation engine (`candle/engine.py`)

Core abstraction:

```python
class PerturbationEngine:
    def __init__(self, model_name, device, dtype=torch.bfloat16): ...

    def capture_clean(self, prompt, gen_tokens=64, seed=0) -> Trace:
        """Greedy-decode continuation; record residual-stream activations
        h[layer, token_position, d_model] for prompt + generated tokens.
        Cache the KV state and the generated token ids."""

    def capture_perturbed(self, prompt, pulse: Pulse, gen_tokens=64, seed=0) -> Trace:
        """Same as capture_clean but inject pulse; MUST use identical seed
        and greedy decoding so the ONLY difference is the pulse.
        NOTE: after the pulse, generated tokens may diverge — that's signal,
        keep both token streams and the aligned activation tensors."""
```

`Pulse` spec:
- `site`: (layer ℓ, token position t) — default: layer ≈ 0.4·n_layers (analog of stimulating association cortex; also sweep {0.25, 0.5, 0.75}·depth in robustness runs), token = last prompt token.
- `direction`: random unit vector in d_model, drawn fresh per trial (n_trials=20 per condition); also support "matched" directions sampled from the empirical activation covariance (whiten-then-sample) — use covariance-matched as the default, random-isotropic as robustness check.
- `magnitude`: scaled to k × (median L2 norm of residual stream at that layer), k configurable. Default k=1.0 for PCI/TIH; ISI sweeps k.
- Injection is **additive, single forward position, transient**: `h[ℓ, t] += magnitude * direction`. It persists downstream only through the network's own computation (and through the KV cache — that's the point).

Record for both clean and perturbed runs: residual stream at every layer for every position from the pulse token through +T generated tokens (T=64 default). Shape: `[n_layers, T, d_model]`. Store `float16` on CPU; memory ≈ layers×64×d_model×2 bytes per trial — trivial.

**Null distribution:** per Casali, significance is judged against trials with no pulse but different bootstrap resampling. In our deterministic setting, build the null from **sham pulses**: magnitude k=0.05 (sub-threshold) with 20 direction draws, plus clean-run bootstrap over prompts. Threshold θ for "this unit responded" = 99th percentile of null |Δh| per (layer, relative-token) cell.

---

## 4. Index 1 — LLM-PCI (`candle/pci.py`)

Faithful port of the Casali pipeline:

1. For each trial: compute `Δ[ℓ, τ] = || h_pert[ℓ, τ] − h_clean[ℓ, τ] ||₂` over layers ℓ and relative token offsets τ ∈ [0, T) from the pulse. (If token streams diverge, activations are still position-aligned; divergence itself is downstream effect — do NOT re-align by content.)
2. Binarize: `B[ℓ, τ] = 1 if Δ[ℓ, τ] > θ(ℓ, τ)` using the null threshold. This is the analog of the significant-source matrix in TMS-EEG.
3. Compute Lempel-Ziv complexity `c_LZ(B)` scanning the matrix as in Casali (concatenate rows over the spatial dimension per timestep; scan temporally). Implement LZ76 exactly; unit-test on known sequences (all-zeros → minimal; random iid → maximal).
4. Normalize: `PCI = c_LZ(B) / (L·T·H(p)/log₂(L·T))` where `H(p)` is the source entropy of the binary matrix with p = mean(B). This is Casali's normalization; it makes PCI ≈ ∈ [0, 1] and controls for how *much* responded vs how *complexly*.
5. `LLM-PCI(model) = mean over trials × prompts`; report 95% CI via bootstrap over prompts.

**Predictions to test (put these in the report as pre-registered):**
- P1: PCI increases monotonically with Pythia scale.
- P2: Random-init model → PCI near floor (response either dies instantly or is spatially trivial).
- P3: "Anesthesia" interventions (Section 7) reduce PCI dose-dependently.

Sanity trap to avoid: PCI must not simply track *response magnitude*. Log both `mean(B)` (extent) and PCI (complexity); show they dissociate (e.g., massive-magnitude pulses give high extent, not necessarily high normalized complexity).

---

## 5. Index 2 — ISI, Ignition Sharpness Index (`candle/isi.py`) — **the novel one, prioritize**

GNW's empirical signature is *ignition*: sub-threshold stimuli fade; supra-threshold stimuli trigger sudden, self-amplifying, global, late broadcast. All-or-none, not graded. Measure whether transformers have this.

1. Define **broadcast extent** `E(k)` for pulse magnitude k: fraction of (layer, token) cells with `B[ℓ,τ]=1` restricted to the *late & distal* region (τ > 8 tokens after pulse AND ℓ ≥ pulse layer + 4) — i.e., did it reach far-away computation, not just local echo.
   - Also compute a **behavioral broadcast** variant: `E_beh(k)` = 1 − (token-level agreement between clean and perturbed continuations over T tokens). Report both; if they agree, great story.
2. Sweep k over ~16 log-spaced magnitudes from 0.05 to 8.0 (relative to residual norm), 20 direction-trials each.
3. Fit `E(k)` with (a) a 4-parameter logistic and (b) a linear model. 
4. `ISI = normalized logistic slope at midpoint` (Hill-coefficient style), and report `ΔAIC(logistic − linear)` as the categorical "is there ignition at all?" statistic.
5. Secondary readout: **ignition latency** — for supra-threshold k, at what τ does E jump? GNW predicts a *late* nonlinear wave (in humans ~300ms / P3b). Does the transformer analog show delayed-then-sudden spread across the autoregressive loop, or immediate graded spread?

**Predictions:**
- P4: Larger/instruct models show sigmoidal E(k) (positive ΔAIC, high ISI); tiny and random-init models show linear/graded E(k).
- P5 (exploratory, headline-if-true): base vs instruct differ in ignition threshold location (RLHF-tuned models "ignite" easier or harder — either direction is interesting).

This index has, as far as an Aug-2026 search shows, **no prior art**: Anthropic's J-space work established a workspace exists but measured no dose–response nonlinearity, and did it on closed weights.

---

## 6. Index 3 — TIH, Temporal Integration Horizon (`candle/tih.py`)

How long is the model's "specious present" across the autoregressive loop — the only recurrence a transformer has?

Key design problem: a perturbation at token t influences token t+k through two routes: (a) **internal route** — modified KV cache entries silently attended to later; (b) **external route** — the perturbation changed the *emitted tokens*, and later steps just read those tokens. Route (b) is trivially "memory via the page, not the mind." TIH must isolate route (a).

Protocol (**KV-clamp**):
1. Run clean generation, save token stream `y_clean` and per-step KV caches.
2. Run perturbed generation (pulse as in PCI, k=1.0), get `y_pert`.
3. **Clamped run:** inject the pulse into the KV cache at the pulse position, but at each generation step *force-feed the clean tokens* `y_clean` (teacher-forcing). Now the visible context is identical to clean; the ONLY carrier of the perturbation is the internal KV state.
4. Measure `D(τ) = || h_clamped[L_final, τ] − h_clean[L_final, τ] ||₂ / baseline`, and the KL divergence between clamped and clean next-token distributions, as a function of token distance τ from the pulse.
5. Fit exponential decay `D(τ) ≈ A·exp(−τ/λ)` (+ constant floor). **TIH = λ** (tokens), plus report `TIH₅₀` = τ at which KL drops to 50% of its τ=1 value (robust nonparametric twin).
6. Compare against the **unclamped** decay: the gap between clamped-λ and unclamped-λ quantifies how much of the model's temporal integration is genuinely internal vs. laundered through its own outputs. Report both; the *internal* λ is the index.

**Predictions:**
- P6: TIH grows with scale; random-init ≈ 0–1 tokens.
- P7: Ablating attention to positions ≤ pulse position (a "KV lobotomy") collapses TIH to ~0 — mechanistic sanity check that the measure works.

No known prior art frames causal KV-persistence as a temporal-binding/consciousness measure (KV-cache work exists for efficiency; not for this).

---

## 7. "Anesthesia" validation ladder (`candle/anesthesia.py`) — this is what makes it science

Every index must respond correctly to graded degradation, or the harness is numerology. Implement as model-wrappers applied before measurement:

| Condition | Implementation | Predicted effect |
|---|---|---|
| `attn_dropout(p)` | randomly zero p% of attention heads' outputs, p ∈ {0.1, 0.3, 0.5, 0.7} | ↓ all three, dose-dependent (integration loss) |
| `weight_noise(σ)` | Gaussian noise on MLP+attn weights of top 25% of layers (mirrors arXiv 2601.11622's damage condition — nice bridge to prior art) | ↓ PCI, ↓ ISI |
| `activation_quant(b)` | fake-quantize residual stream to b ∈ {8, 4, 2} bits at each layer boundary | ↓ differentiation → ↓ PCI |
| `context_amnesia(w)` | sliding-window attention mask, window w ∈ {32, 8, 2} | ↓ TIH specifically (double dissociation vs PCI — strong result if it holds) |
| `random_init` | untrained same-arch model | floor on everything |

The money figure of the report: 3 indices (rows) × anesthesia dose (x-axis) showing monotone decline, plus the scale sweep showing monotone rise. If a **double dissociation** appears (context_amnesia kills TIH but not PCI; activation_quant kills PCI but not TIH), that's evidence the tuple measures distinct dimensions — feature it.

---

## 8. Repo layout, CLI, outputs

```
candle/
  engine.py        # PerturbationEngine, Pulse, Trace, hooks (nnsight)
  pci.py  isi.py  tih.py
  anesthesia.py    # model wrappers
  lz76.py          # + unit tests against known sequences
  battery.py       # orchestrates: models × prompts × conditions × trials
  stats.py         # bootstrap CIs, logistic/linear fits, AIC
  plots.py         # scale curves, dose-response, decay curves, B-matrix heatmaps
prompts.json
configs/           # yaml per experiment (model list, T, k-grid, n_trials, seeds)
results/           # parquet per run: one row per (model, prompt, condition, trial, index)
notebooks/report_figures.ipynb
README.md
```

CLI: `python -m candle.battery --config configs/scale_sweep.yaml`. Everything seeded and resumable (skip completed (model, condition, prompt, trial) rows found in results/). Log wall-clock per model so we can abort gracefully before the deadline.

**Suggested run order given the deadline (Sun Aug 16, 23:59 AoE):**
1. Engine + LZ76 + unit tests on `pythia-70m` (hours, not the day).
2. PCI end-to-end on 3 Pythia sizes + random-init → first real figure. 
3. ISI k-sweep (reuses everything; just more magnitudes) on the same models.
4. TIH with KV-clamp (the fiddliest — teacher-forcing with modified cache; test carefully that clamped-clean-with-zero-pulse reproduces clean exactly, byte-for-byte — that's the critical correctness test).
5. Anesthesia ladder on ONE mid-size model (pythia-1.4b or 2.8b).
6. Base-vs-instruct pair if time remains.
7. Figures + report.

Cut list if behind schedule (in order): base/instruct pair → weight_noise & activation_quant conditions → largest Pythia size → ISI latency analysis. Never cut: random-init control, one anesthesia condition, LZ unit tests.

---

## 9. Known pitfalls

- **Numerical nondeterminism:** greedy decoding + fixed seeds can still diverge across runs on GPU due to nondeterministic kernels. Set `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Verify: two identical clean runs must produce bitwise-identical traces before trusting any Δ.
- **Norm growth across layers:** residual norms grow with depth; always threshold Δ against a per-(layer,offset) null, never a global constant.
- **RMSNorm sensitivity:** an additive pulse partially washes out through normalization; that attenuation is *part of the system's real dynamics* — do not compensate for it, but do note it in the report.
- **Chat templates:** for instruct models, wrap prompts in the proper chat template or comparisons to base are confounded.
- **Divergent continuations in PCI:** once tokens diverge, later "response" partly reflects different content. This is inherent to autoregression (the loop is the recurrence). Address by reporting PCI both over the full window and over pre-divergence tokens only.
- **Don't let ISI's E(k) saturate the grid:** if E hits ceiling by k=2, extend the low end of the k-grid; the sigmoid fit needs both tails.

## 10. Report skeleton (write alongside, not after)

1. Motivation: from Butlin-et-al checklist to a quantitative dashboard; why causal-mechanistic beats self-report (persona confound — sprint's core theme).
2. Three indices, theory grounding, formal definitions.
3. Validation: scale monotonicity, anesthesia dose-response, random-init floor, dissociations.
4. Findings on open models (whatever the data says — negative ignition results are publishable: "transformers show graded, non-ignition broadcast" is a real claim against GNW-satisfaction).
5. Limitations: necessary-condition logic only; no claim about phenomenality; measured entity is model+decoding-loop, not "the persona" (ties to sprint's unit-of-concern question); IIT-purist objection (feedforward φ=0) acknowledged, PCI-as-clinical-proxy defense.
6. Ethics note: harness could be misread as a "consciousness certificate"; state explicitly what a high tuple does and does not license.

---

## 11. Definition of done

- [ ] `pytest` green: LZ76 known-values; clamped-zero-pulse == clean bitwise; determinism check.
- [ ] `results/*.parquet` for ≥3 model scales + random-init across all 3 indices.
- [ ] ≥1 anesthesia condition with ≥3 doses on one model.
- [ ] 4 figures: scale curve (3 indices), ISI dose–response with fits, TIH decay clamped-vs-unclamped, anesthesia dose–response.
- [ ] README with one-command reproduction.
- [ ] Numbers exported to `results/summary.json` in the shape `{model: {"pci": [mean, lo, hi], "isi": ..., "tih": ...}}` for the report.
