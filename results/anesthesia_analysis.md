# Phase 4 analysis: anesthesia validation ladder (P3 + double dissociation)

Run: `anes-full-1` (HF Jobs, l4x1, job 6a80763d1f5885ae605badfc; ~30 min
of measurement across 8 condition-doses). Model: **pythia-410m**, bf16,
eager attention, transformers 4.57.6. Per condition × dose: 20 prompts ×
10 trials, T = 64, covariance-matched pulses, per-condition recalibration
(`fit_directions` under the wrapper) and per-condition sham null. All
three indices measured under every condition:

- **PCI** — k = 1.0 pulse, 99th-pct sham threshold; raw Casali PCI and
  shuffle-surrogate **PCI_ss** (L is fixed at 24 here, so both are valid
  within-model; PCI_ss ≈ 1 ⇔ iid-noise-like response).
- **ISI** — reduced 8-point k-grid, log-spaced in [0.01, 8.0], lowest k
  as sham (budget cut from the 16-point phase-2 grid).
- **TIH** — KV-clamp protocol, unclamped + clamped, per-prompt bitwise
  clamp gate; **TIH50** = KL half-life in tokens (clamped is the index).

Conditions (PLAN §7 double-dissociation pair + in-job baseline):

- `attn_dropout(p)`, p ∈ {0.1, 0.3, 0.5, 0.7} — zero the outputs of
  round(p·16) heads per layer, fixed nested subsets (seed 0).
- `context_amnesia(w)`, w ∈ {32, 8, 2} — sliding-window causal attention
  (each query sees the last w positions incl. itself).

## Gate status (all in-job, on the real model)

| gate | status |
|---|---|
| amnesia(w=10⁹) == unwrapped forward | **pass, bitwise** |
| amnesia(w=2) changes output; dropout(p=0) doesn't; dropout(p=0.3) does | pass |
| channel-zeroing hook == zeroing same out-proj weight columns | **pass, bitwise** (1-head, 2-head, all-head cases) |
| sliding window via hook == explicit 4-D input mask (prompt forward) | **pass, bitwise** |
| windowed cached-vs-uncached generation alignment | pass |
| per condition: bitwise determinism + zero-pulse == clean | pass (8/8) |
| per prompt × condition: zero-pulse clamped == clean, bitwise | pass (160/160) |
| HF `head_mask` layout probe | skipped — transformers 4.57.6's GPTNeoX head_mask path is broken (it builds an additive min-mask, then *multiplies* it into the attention weights); head-major layout asserted from the installed source (`attn_output.transpose(1,2).reshape(b,s,H·hd)`) |

## Results (mean [95% bootstrap CI over prompts])

| condition | PCI_ss | raw PCI | extent mean(B) | ISI | ΔAIC | TIH50 clamped | TIH50 unclamped |
|---|---|---|---|---|---|---|---|
| baseline | 0.538 [0.505, 0.569] | 0.568 | 0.025 [0.021, 0.030] | 0.33 [0.15, 1.78] | −2.3 | 15.9 [9.9, 54.0] | 63 (censored) |
| dropout p=0.1 | 0.538 [0.504, 0.566] | 0.562 | 0.026 | 0.13 [0.11, 2.6] | −4.1 | 6.8 [2.9, 31.4] | 63 (censored) |
| dropout p=0.3 | 0.430 [0.384, 0.475] | 0.466 | 0.027 | 0.39 | −3.5 | 55.8 [15.6, 63] | 63 (censored) |
| dropout p=0.5 | 0.430 [0.390, 0.472] | 0.467 | 0.025 | 0.68 | +8.7 | 5.0 [2.6, 18.8] | 63 (censored) |
| dropout p=0.7 | 0.389 [0.359, 0.421] | 0.424 | 0.028 | 0.28 | −3.3 | 32.9 [3.8, 63] | 63 (censored) |
| amnesia w=32 | 0.501 [0.467, 0.535] | 0.536 | 0.024 | 0.86 | +0.4 | 37.9 [1.9, 55.8] | 63 (censored) |
| amnesia w=8 | 0.462 [0.423, 0.504] | 0.492 | 0.048 [0.028, 0.074] | 4.5 | +1.8 | **7.9 [4.7, 9.6]** | 63 (censored) |
| amnesia w=2 | 0.374 [0.351, 0.396] | 0.412 | 0.033 | 1.25 | −1.3 | **1.7 [1.6, 2.1]** | 7.2 [5.5, 10.5] |

Figure: `results/figures/anesthesia_dose_response.png`. Raw per-trial
data: `results/anes-full-1/{pci,isi,tih}.parquet` + per-condition
`matrices_*.npz` / `curves_*.npz` (fully refittable offline).

## P3 — "anesthesia reduces PCI dose-dependently": **holds** (with a direction caveat)

Both conditions produce a monotone (dropout: monotone up to a tie at
p=0.3/0.5) dose-dependent **decline** in PCI_ss, and the max-dose CIs are
disjoint from baseline in both arms:

- attn_dropout: 0.538 → 0.538 → 0.430 → 0.430 → 0.389 (p=0.7 vs baseline
  disjoint; −28%).
- context_amnesia: 0.538 → 0.501 → 0.462 → 0.374 (w=2 vs baseline
  disjoint; −30%; every step ordered).

Raw Casali PCI moves identically (L fixed). Extent mean(B) stays flat
under dropout and moves non-monotonically under amnesia (bump at w=8), so
the complexity decline is **not** an extent artifact — the
extent/complexity dissociation demanded by PLAN §4 holds inside the
anesthesia ladder too.

**Direction caveat (pre-registered honesty).** Phase 1 found trained
models sit *below* 1.0 in PCI_ss (structured, compressible responses),
which licensed two opposite anesthesia predictions: movement **toward**
noise (PCI_ss → 1.0, "degradation = randomness") or movement **away**
from it (further stereotypy, the clinical TMS-EEG phenomenology, where
anesthesia yields a *low*-complexity stereotyped wave). The data picks
the second: damaged models produce evoked responses that are *more*
stereotyped/compressible, not more random. So P3 as literally scored on
the index — dose-dependent PCI decline — **passes**, and the direction
mirrors clinical anesthesia (complexity down), but the naive
"perturbation should randomize the response" reading fails. Note the
awkward corollary carried over from Phase 1: scale *and* anesthesia both
push PCI_ss down in this model family, so PCI_ss alone is not a signed
"more/less consciousness-adjacent" axis; it needs the rest of the tuple
(exactly the multidimensionality claim of the PLAN).

## ISI — inconclusive at the reduced grid (honest negative)

The budget-reduced 8-point k-grid with 10 trials cannot resolve ignition
at all here: the in-job baseline gives ΔAIC = −2.3 (linear preferred),
whereas the full 16-point phase-2 run (`isi-full-1`, same model) gave
ΔAIC = +37 with ISI 1.66 [0.82, 3.09]. With the fit under-determined,
per-dose ISI point estimates scatter (0.13–4.5) with bootstrap upper
bounds censored at the fit bound (1000), and ΔAIC hovers around zero at
every dose without dose ordering (only p=0.5 pops to +8.7, isolated).
**No dose-response verdict for ISI should be claimed from this run**; the
cut from 16 to 8 grid points cost this index its sensitivity. A follow-up
would rerun the anesthesia ladder with the full k-grid on the 2–3 most
interesting doses.

## TIH — the money result: context_amnesia pins the temporal horizon to the attention window

Clamped TIH50 (internal-route KL half-life; visible context forced
identical to clean, so the only perturbation carrier is KV state):

- baseline: 15.9 [9.9, 54.0] tokens
- amnesia w=32: 37.9 [1.9, 55.8] — window wider than the typical horizon,
  no reliable change (as predicted for w ≳ baseline horizon)
- amnesia w=8: **7.9 [4.7, 9.6]** — collapsed to ≈ w, CI disjoint from baseline
- amnesia w=2: **1.7 [1.6, 2.1]** — collapsed to ≈ w, CI disjoint, −89%

The measured horizon lands *on the lesion parameter itself* (7.9 ≈ 8,
1.7 ≈ 2; diamonds in the figure) — a mechanistic sanity check of the same
flavor as P7's lobotomy, but graded: TIH measures exactly the temporal
range the attention mask permits. The exp-decay λ of D(τ) tells the same
story (w=32: 256; w=8: 14.8; w=2: 1.7). In principle influence could
relay past w through intermediate tokens' KV states (a token at τ < w is
computed while attending the pulse, and its own KV entry stays visible
for another w tokens); that TIH50 lands at or just *below* w shows the
relay route carries almost nothing — the direct attention span is the
whole horizon.

Under attn_dropout, clamped TIH50 shows **no systematic reduction** at
any dose (6.8, 55.8, 5.0, 32.9; all CIs overlap baseline; non-monotone).
Killing up to 70% of heads degrades the *complexity* of the evoked
response but leaves the *persistence* of internal state intact — whatever
heads survive still carry KV influence forward.

Unclamped TIH50 is censored at the window edge (63 = T−1) in every
condition except amnesia w=2 (7.2 [5.5, 10.5]): once the perturbation is
allowed to launder through emitted tokens, it effectively never decays —
except when the model cannot even see its own recent outputs beyond 2
tokens. The internal/external route separation that motivates the
KV-clamp design is directly visible in the anesthesia data.

## Dissociation verdict

- **attn_dropout arm (clean):** PCI_ss down 20–28% at p ≥ 0.3 (CIs
  disjoint from baseline) while clamped TIH50 is *not* reduced →
  integration/differentiation damaged, temporal binding intact.
- **context_amnesia arm (dominant on TIH, partial on PCI):** clamped
  TIH50 collapses onto the window (−50% at w=8, −89% at w=2, CIs
  disjoint, dose-ordered, pinned to w) — a categorically selective,
  mechanistically interpretable effect. PCI_ss also declines moderately
  (−13% at w=8, −30% at w=2), so amnesia is not *purely* selective:
  restricting attention range also stereotypes the spatial response.

So the ladder delivers a full single dissociation in each direction at
the index level — dropout moves PCI but not TIH; amnesia moves TIH
enormously and in a lesion-calibrated way — while amnesia's secondary
PCI effect keeps this short of a textbook-perfect double dissociation.
The defensible claim for the report: **the tuple's response *pattern*
identifies the lesion type** (which index moves, how much, and whether
the movement tracks the lesion parameter), which is precisely what a
multidimensional dashboard is for and what no single scalar could do.

## Cost / reproduction

- Full run: `hf jobs uv run --flavor l4x1 --secrets HF_TOKEN --timeout 2h
  jobs/run_anesthesia.py --model EleutherAI/pythia-410m --run-name
  anes-full-1` — job 6a80763d1f5885ae605badfc, 5521 s wall (~1.5 h on
  l4x1, ≈ $2 at list price; ~1806 s of that is measurement, the rest
  model/env setup and 8 incremental uploads).
- Smokes: 6a80752d1f5885ae605badea (l4x1, gates + 1 dose/condition),
  6a8075391f5885ae605badec (cpu-upgrade, end-to-end pipeline check).
- Local analysis: `python3 scripts/analyze_anesthesia.py --run
  results/anes-full-1` (numpy + matplotlib only).
