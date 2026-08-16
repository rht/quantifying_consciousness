# P5 extension: base vs instruct ignition — Qwen3.5-9B pair

Run `isi-qwen35-1`: 20 prompts x 16 k in [0.003, 2] x 20 trials, T=64, bf16, l40sx1, cov-matched directions, pulse layer 13/32 (0.4 depth), distal region l>=17, tau>8. Instruct prompts wrapped with `tokenizer.apply_chat_template` (user turn + generation prompt); pulse site = last templated prompt token. Base uses raw prompts. Null threshold per model from its own k=0.003 sham rows (99th pct).

**Architecture caveat:** Qwen3.5-9B is a hybrid stack — 24/32 decoder layers are gated-DeltaNet *linear attention*; only every 4th layer (3, 7, ..., 31) is full softmax attention. The pulse layer (13) is a linear-attention layer. The DeltaNet recurrent state is an extra carrier of the perturbation that pure-attention models (Qwen2.5-7B) lack, so E(k) curves are comparable as input-output dose-response measurements, not mechanism-for-mechanism.

## Mechanistic E(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen3.5-9B-Base | 1.38 [1.01, 1.91] | 1.32 [0.833, 3.89] | 0.282 | 82.7 [56.5, 93.6] |
| Qwen3.5-9B | 2.73 [2.04, 3.69] | 0.803 [0.708, 0.985] | 0.438 | 87 [62.6, 110] |

Paired bootstrap (instruct - base, 500/500 resamples): dISI = 1.36 [0.602, 2.42]; k_mid ratio = 0.571 [0.212, 1.02]; damp = 0.136 [-0.11, 0.261].

## Behavioral E_beh(k)

| model | ISI (Hill) | k_mid | amp | delta_AIC |
|---|---|---|---|---|
| Qwen3.5-9B-Base | 1.48 [1.11, 2] | 0.859 [0.62, 1.29] | 0.869 | 99.7 [56.3, 91.6] |
| Qwen3.5-9B | 2.3 [1.62, 3.19] | 0.765 [0.681, 0.97] | 0.844 | 76.5 [53.1, 92.2] |

Paired bootstrap (instruct - base, 500/500 resamples): dISI = 0.816 [0.0252, 1.69]; k_mid ratio = 0.898 [0.544, 1.46]; damp = -0.0214 [-0.201, 0.203].

## Verdict

**Direction replicates; magnitude does not. In Qwen3.5-9B the robust
instruct effect is ignition *sharpening*, not a threshold collapse.**
The paired prompt bootstrap gives dISI = +1.36 [0.60, 2.42] (mechanistic
E) and +0.82 [0.03, 1.69] (behavioral E_beh) — instruct ignites
significantly more all-or-none than base — while the threshold ratio is
only 0.571 [0.212, 1.02] (mechanistic; 0.90 [0.54, 1.46] behavioral),
i.e. a ~1.8x easing whose CI grazes 1, versus the 12-34x collapse in the
Qwen2.5-7B pair.

The cross-generation observation is the striking part: **Qwen3.5-9B-Base
already ignites where Qwen2.5-7B-Instruct does** (k_mid 1.32 [0.83, 3.89]
vs 1.03 [0.43, 3.99]), roughly 30x below Qwen2.5-7B-Base (38.5,
right-censored beyond its grid). One generation of pretraining+
architecture progress moved the base model to the ignition regime that
previously required RLHF, leaving post-training little threshold left to
move — consistent with the smoke test forcing a grid shift from [0.01, 8]
down to [0.003, 2] (PLAN sec. 9 low-tail rule). Both arms show strong
categorical ignition (delta_AIC 83-87, vs 19-41 for the Qwen2.5 pair).

Caveats: hybrid stack (24/32 gated-DeltaNet linear-attention layers;
pulse layer 13 is one of them) — the extra recurrent carrier means the
mechanism behind the sharper, earlier ignition need not be the same as in
pure-attention Qwen2.5; and the k-grids differ across pairs (fits are
scale-free in ln k, but the base fit here is mildly right-heavy:
k_mid CI upper bound 3.89 sits beyond the grid edge at 2).
