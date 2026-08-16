# ISI soundness item 4: Hill n=1 baseline instead of linear

Every committed ISI table reports `delta_AIC(logistic - linear)` as the
evidence for "ignition-like" nonlinearity. That is a straw-man comparison:
E is bounded in [0, 1] and saturates, so a straight line in ln k must lose
at both tails and the statistic is positive almost by construction -- it
detects *boundedness*, not *cooperativity*. This file recomputes every
existing ISI result set against the honest nested baseline.

- **free-n Hill** (4 params): `E = base + amp / (1 + (k_half/k)^n)`. In
  ln-dose space this is exactly the 4-parameter logistic already fitted,
  with n = 1/s = ISI.
- **n = 1 Hill** (3 params): the same form with the cooperativity exponent
  pinned, `E = base + amp * k/(k_half + k)` -- Michaelis-Menten graded
  saturation. Strictly nested in the free-n model.
- `delta_AIC_hill = AIC(n=1) - AIC(free n)`; positive means the
  cooperativity parameter earns its keep. Because the models are nested and
  differ by one parameter, `delta_AIC_hill` has a hard floor of **-2**
  (reached whenever the free fit cannot beat n = 1 at all), so CIs that
  bottom out at -2 are expected, not a numerical failure.

**Verdict rule.** A cell is *ignition-like* only if
`delta_AIC_hill > 2.0` **and** the 95% prompt-bootstrap CI on n
excludes 1 from below. `delta_AIC_hill <= 2.0` means graded saturation
already explains the curve. `n != 1, direction unresolved` means the extra
parameter helps but the CI on n straddles 1 -- no ignition claim is
supported. CIs are 500 prompt resamples, refit end to end. Rows marked
`*` are censored/degenerate fits (Hill at its bound or midpoint off-grid);
their point estimates are not interpretable under *either* baseline.

The legacy `delta_AIC` vs linear is reproduced unchanged in every table so
the two baselines can be read side by side. Nesting was checked on every
fit: the free-n multi-start never lost to its own n = 1 special case, so no
reseeded refits were needed anywhere in this set.


## `isi-qwen-1` — Qwen2.5-7B pair, UNCLAMPED (P5 headline)

20 prompts x 16 k in [0.01, 8] x 20 trials; 500 prompt-bootstrap resamples per cell.

### E (mechanistic)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) * | 1.6 [1.06, 2.42] | 38.5 [18.6, 59.1] | 40.99 [21.52, 63.24] | 11.02 [-1.593, 34.91] | ignition | **ignition (n>1)** |
| Qwen2.5-7B-Instruct | 0.844 [0.64, 1.29] | 1.03 [0.43, 4.92] | 19.07 [4.391, 32.65] | -0.288 [-1.996, 5.878] | ignition | **graded saturation** |

### E_beh (behavioral)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) | 0.968 [0.718, 1.57] | 6.85 [1.81, 10.2] | 37.36 [16.94, 48.69] | -1.816 [-1.999, 15.08] | ignition | **graded saturation** |
| Qwen2.5-7B-Instruct | 1.08 [0.826, 1.64] | 0.511 [0.298, 0.955] | 18.71 [7.554, 28.55] | -1.786 [-1.999, 5.852] | ignition | **graded saturation** |


## `isi-clamped-qwen-1` — Qwen2.5-7B pair, KV-CLAMPED (key soundness control)

20 prompts x 16 k in [0.01, 8] x 20 trials; 500 prompt-bootstrap resamples per cell.

### E (mechanistic, clamped)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) | 1.71 [1.3, 2.13] | 0.618 [0.452, 0.839] | 90.76 [62.41, 101] | 64.3 [27.65, 78.84] | ignition | **ignition (n>1)** |
| Qwen2.5-7B-Instruct | 2.52 [2.32, 2.85] | 0.2 [0.173, 0.232] | 126.5 [105.4, 134.3] | 117 [94.96, 125] | ignition | **ignition (n>1)** |

### E_vbeh (virtual-behavioral)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) * | 1.06 [0.674, 1.59] | 59.1 [51.3, 59.1] | 25.14 [11.18, 38.1] | -1.867 [-2, 7.005] | ignition | **graded saturation** |
| Qwen2.5-7B-Instruct | 1.43 [1.1, 1.8] | 0.578 [0.436, 0.737] | 31.04 [17.84, 39.85] | 4.335 [-1.696, 12.26] | ignition | **ignition (n>1)** |

### kl_late (normalized)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) | 18.1 [8.83, 1e+03] | 6.24 [5.14, 7.84] | 123.6 [23.33, 133.7] | 119.2 [20.89, 129] | ignition | **ignition (n>1)** |
| Qwen2.5-7B-Instruct | 1.05 [0.726, 2.17] | 1.41 [0.752, 2.77] | 27.34 [7.989, 35.27] | -1.494 [-1.998, 13.78] | ignition | **graded saturation** |


## `isi-granite-1` — Granite-4.1-8b pair, unclamped

20 prompts x 16 k in [0.01, 32] x 20 trials; 500 prompt-bootstrap resamples per cell.

### E (mechanistic)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| granite-4.1-8b-base | 1.6 [1.19, 3.43] | 3.68 [2.28, 7.07] | 52.58 [24.25, 71.34] | 11.55 [-0.7803, 30.45] | ignition | **ignition (n>1)** |
| granite-4.1-8b (instruct) | 1.12 [0.877, 1.51] | 0.644 [0.398, 1.13] | 25.61 [9.892, 39.13] | -0.334 [-1.998, 10.24] | ignition | **graded saturation** |

### E_beh (behavioral)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| granite-4.1-8b-base | 1.75 [1.23, 3.01] | 2.32 [1.68, 3.16] | 46.7 [26.67, 61.8] | 14.63 [-0.06386, 35.39] | ignition | **ignition (n>1)** |
| granite-4.1-8b (instruct) | 1.39 [1.09, 1.98] | 0.641 [0.453, 0.993] | 39.29 [18.22, 61.62] | 9.522 [-1.519, 33.52] | ignition | **ignition (n>1)** |


## `isi-qwen3-1-lowgrid` — Qwen3 pretrain-only scale ladder, unclamped

20 prompts x 16 k in [0.01, 8] x 20 trials; 500 prompt-bootstrap resamples per cell.

### E (mechanistic)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen3-0.6B-Base | 1.06 [0.557, 1.87] | 2.08 [1.24, 12.1] | 56.1 [25.8, 65.42] | -1.528 [-1.996, 19.54] | ignition | **graded saturation** |
| Qwen3-1.7B-Base | 1.35 [0.67, 2.19] | 1.59 [0.896, 7.72] | 48.67 [21.15, 59.83] | 4.085 [-1.984, 20.35] | ignition | **n != 1, direction unresolved** |
| Qwen3-4B-Base | 1.25 [0.68, 2.56] | 2.29 [1.21, 59.1] | 49.18 [30.94, 63.14] | 1.009 [-1.994, 28.48] | ignition | **graded saturation** |
| Qwen3-8B-Base | 2.11 [1.18, 4.87] | 1.5 [0.968, 2.03] | 49.38 [17.82, 55.95] | 17.51 [-1.47, 28.06] | ignition | **ignition (n>1)** |
| random-init (Qwen3-1.7B) | 1.92 [1.64, 2.32] | 0.209 [0.167, 0.259] | 59.47 [37.01, 65.93] | 38.51 [16.52, 47.87] | ignition | **ignition (n>1)** |

### E_beh (behavioral)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen3-0.6B-Base | 1.01 [0.659, 1.61] | 1.7 [0.992, 3.27] | 51.79 [18.16, 60.63] | -1.993 [-1.992, 18.1] | ignition | **graded saturation** |
| Qwen3-1.7B-Base | 0.603 [0.461, 1.1] | 4.99 [0.635, 10.8] | 36.5 [6.537, 45.69] | 10.27 [-1.982, 11.86] | ignition | **n != 1, direction unresolved** |
| Qwen3-4B-Base | 1.28 [0.837, 2.04] | 1.65 [0.977, 4.91] | 48.33 [29.62, 58.34] | 2.421 [-1.991, 20.01] | ignition | **n != 1, direction unresolved** |
| Qwen3-8B-Base | 1.96 [1.29, 3.62] | 0.985 [0.654, 1.31] | 47.3 [25.26, 63] | 19.51 [0.7483, 40.78] | ignition | **ignition (n>1)** |
| random-init (Qwen3-1.7B) | 2.47 [2.05, 3.02] | 0.198 [0.174, 0.228] | 53.83 [34.67, 67.04] | 37.97 [19.87, 51.51] | ignition | **ignition (n>1)** |


## `isi-full-1` — Pythia scale ladder, unclamped

20 prompts x 16 k in [0.01, 8] x 20 trials; 500 prompt-bootstrap resamples per cell.

### E (mechanistic)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| pythia-70m | 0.849 [0.111, 518] | 2.3 [0.00135, 59.1] | -1.158 [-3.992, 7.233] | -1.97 [-1.998, 2.513] | graded | **graded saturation** |
| pythia-410m | 1.66 [0.808, 3.48] | 1.89 [1.17, 59.1] | 37.06 [13.01, 45.94] | 4.459 [-1.988, 20.93] | ignition | **n != 1, direction unresolved** |
| pythia-1.4b | 3.31 [2.56, 4.76] | 2.01 [1.77, 2.39] | 76.11 [54.57, 89.16] | 46.34 [25.12, 61.48] | ignition | **ignition (n>1)** |
| pythia-2.8b | 3.64 [2.99, 5.02] | 1.91 [1.76, 2.09] | 70.09 [56.78, 85.82] | 42.1 [29.07, 55.19] | ignition | **ignition (n>1)** |
| random-init (pythia-410m) | 1.36 [1.17, 3.33] | 0.229 [0.111, 0.485] | 18.8 [9.995, 42.79] | 1.822 [-1.171, 25.69] | ignition | **graded saturation** |

### E_beh (behavioral)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| pythia-70m | 2.32 [1.01, 999] | 0.484 [0.26, 0.821] | 14.4 [-0.3342, 20.56] | 4.047 [-1.947, 10.68] | ignition | **ignition (n>1)** |
| pythia-410m | 1.71 [0.783, 3.77] | 1.46 [0.836, 25.3] | 47.23 [20.12, 49.48] | 10.94 [-1.96, 22.98] | ignition | **n != 1, direction unresolved** |
| pythia-1.4b | 2.43 [1.93, 3.03] | 1.03 [0.817, 1.28] | 50.89 [33.44, 54.14] | 26.66 [10.61, 29.72] | ignition | **ignition (n>1)** |
| pythia-2.8b | 3.72 [2.58, 84.1] | 0.979 [0.834, 1.23] | 41.12 [24.44, 50.45] | 22.29 [8.32, 31.44] | ignition | **ignition (n>1)** |
| random-init (pythia-410m) | 2.1 [1.55, 3.06] | 0.366 [0.284, 0.433] | 43.29 [25.22, 50.07] | 26.17 [8.097, 35.46] | ignition | **ignition (n>1)** |


## `isi-qwen35-1` — Qwen3.5-9B pair, unclamped (point fits only: no raw parquet retained locally)

Only the stored mean curve survives locally for this run, so `delta_AIC_hill` is a point estimate; the CI on n is the prompt-bootstrap CI recorded at run time (free-n Hill), which is unaffected by the change of baseline.

### E (mechanistic)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen3.5-9B-Base | 1.38 [1.03, 1.95] | 1.32 [0.853, 3.35] | 82.66 [56.23, 93.63] | 15.51 (point) | ignition | **ignition (n>1)** |
| Qwen3.5-9B (instruct) | 2.73 [2.02, 3.68] | 0.803 [0.716, 0.983] | 86.98 [62.81, 107] | 51.49 (point) | ignition | **ignition (n>1)** |

### E_beh (behavioral)

| condition | n = ISI (free Hill) | k_mid | dAIC vs **linear** (old) | dAIC vs **Hill n=1** (honest) | old verdict | new verdict |
|---|---|---|---|---|---|---|
| Qwen3.5-9B-Base | 1.48 [1.12, 1.96] | 0.859 [0.628, 1.27] | 99.73 [58.32, 91.16] | 55.54 (point) | ignition | **ignition (n>1)** |
| Qwen3.5-9B (instruct) | 2.3 [1.54, 3.22] | 0.765 [0.682, 0.971] | 76.46 [54.88, 92.16] | 51.73 (point) | ignition | **ignition (n>1)** |


## Tally

- interpretable (non-degenerate) cells: 36 of 38 (2 censored)
- called *ignition* by the old linear baseline: **35/36**
- still ignition-like under the honest Hill n=1 baseline: **21/36**
- flipped to plain graded saturation: **9**
- flipped to `n != 1, direction unresolved` (extra parameter helps, but the CI on n straddles 1): **5**

### Cells where n > 1 survives

- `isi-clamped-qwen-1` / Qwen2.5-7B (base) / E (n = 1.71 [1.3, 2.13], dAIC_hill = 64.3, was dAIC_lin = 90.8)
- `isi-clamped-qwen-1` / Qwen2.5-7B-Instruct / E (n = 2.52 [2.32, 2.85], dAIC_hill = 117, was dAIC_lin = 126)
- `isi-clamped-qwen-1` / Qwen2.5-7B-Instruct / E_vbeh (n = 1.43 [1.1, 1.8], dAIC_hill = 4.34, was dAIC_lin = 31)
- `isi-clamped-qwen-1` / Qwen2.5-7B (base) / kl_late (n = 18.1 [8.83, 1e+03], dAIC_hill = 119, was dAIC_lin = 124)
- `isi-granite-1` / granite-4.1-8b-base / E (n = 1.6 [1.19, 3.43], dAIC_hill = 11.5, was dAIC_lin = 52.6)
- `isi-granite-1` / granite-4.1-8b-base / E_beh (n = 1.75 [1.23, 3.01], dAIC_hill = 14.6, was dAIC_lin = 46.7)
- `isi-granite-1` / granite-4.1-8b (instruct) / E_beh (n = 1.39 [1.09, 1.98], dAIC_hill = 9.52, was dAIC_lin = 39.3)
- `isi-qwen3-1-lowgrid` / Qwen3-8B-Base / E (n = 2.11 [1.18, 4.87], dAIC_hill = 17.5, was dAIC_lin = 49.4)
- `isi-qwen3-1-lowgrid` / random-init (Qwen3-1.7B) / E (n = 1.92 [1.64, 2.32], dAIC_hill = 38.5, was dAIC_lin = 59.5)
- `isi-qwen3-1-lowgrid` / Qwen3-8B-Base / E_beh (n = 1.96 [1.29, 3.62], dAIC_hill = 19.5, was dAIC_lin = 47.3)
- `isi-qwen3-1-lowgrid` / random-init (Qwen3-1.7B) / E_beh (n = 2.47 [2.05, 3.02], dAIC_hill = 38, was dAIC_lin = 53.8)
- `isi-full-1` / pythia-1.4b / E (n = 3.31 [2.56, 4.76], dAIC_hill = 46.3, was dAIC_lin = 76.1)
- `isi-full-1` / pythia-2.8b / E (n = 3.64 [2.99, 5.02], dAIC_hill = 42.1, was dAIC_lin = 70.1)
- `isi-full-1` / pythia-70m / E_beh (n = 2.32 [1.01, 999], dAIC_hill = 4.05, was dAIC_lin = 14.4)
- `isi-full-1` / pythia-1.4b / E_beh (n = 2.43 [1.93, 3.03], dAIC_hill = 26.7, was dAIC_lin = 50.9)
- `isi-full-1` / pythia-2.8b / E_beh (n = 3.72 [2.58, 84.1], dAIC_hill = 22.3, was dAIC_lin = 41.1)
- `isi-full-1` / random-init (pythia-410m) / E_beh (n = 2.1 [1.55, 3.06], dAIC_hill = 26.2, was dAIC_lin = 43.3)
- `isi-qwen35-1` / Qwen3.5-9B-Base / E (n = 1.38 [1.03, 1.95], dAIC_hill = 15.5, was dAIC_lin = 82.7)
- `isi-qwen35-1` / Qwen3.5-9B (instruct) / E (n = 2.73 [2.02, 3.68], dAIC_hill = 51.5, was dAIC_lin = 87)
- `isi-qwen35-1` / Qwen3.5-9B-Base / E_beh (n = 1.48 [1.12, 1.96], dAIC_hill = 55.5, was dAIC_lin = 99.7)
- `isi-qwen35-1` / Qwen3.5-9B (instruct) / E_beh (n = 2.3 [1.54, 3.22], dAIC_hill = 51.7, was dAIC_lin = 76.5)

Read the wide upper CIs with care: `pythia-70m / E_beh` (n = 2.32 [1.01, 999]), `pythia-2.8b / E_beh` (up to 84) and the clamped `Qwen2.5-7B (base) / kl_late` (up to 1e3) run into the s -> 1e-3 bound on a sizeable share of resamples, i.e. the resampled curve is fit as a step. They clear the bar, but their n is only bounded from below; do not quote a point value.

### Cells that flip to graded saturation

- `isi-qwen-1` / Qwen2.5-7B-Instruct / E (n = 0.844 [0.64, 1.29], dAIC_hill = -0.288, was dAIC_lin = 19.1)
- `isi-qwen-1` / Qwen2.5-7B (base) / E_beh (n = 0.968 [0.718, 1.57], dAIC_hill = -1.82, was dAIC_lin = 37.4)
- `isi-qwen-1` / Qwen2.5-7B-Instruct / E_beh (n = 1.08 [0.826, 1.64], dAIC_hill = -1.79, was dAIC_lin = 18.7)
- `isi-clamped-qwen-1` / Qwen2.5-7B-Instruct / kl_late (n = 1.05 [0.726, 2.17], dAIC_hill = -1.49, was dAIC_lin = 27.3)
- `isi-granite-1` / granite-4.1-8b (instruct) / E (n = 1.12 [0.877, 1.51], dAIC_hill = -0.334, was dAIC_lin = 25.6)
- `isi-qwen3-1-lowgrid` / Qwen3-0.6B-Base / E (n = 1.06 [0.557, 1.87], dAIC_hill = -1.53, was dAIC_lin = 56.1)
- `isi-qwen3-1-lowgrid` / Qwen3-4B-Base / E (n = 1.25 [0.68, 2.56], dAIC_hill = 1.01, was dAIC_lin = 49.2)
- `isi-qwen3-1-lowgrid` / Qwen3-0.6B-Base / E_beh (n = 1.01 [0.659, 1.61], dAIC_hill = -1.99, was dAIC_lin = 51.8)
- `isi-full-1` / random-init (pythia-410m) / E (n = 1.36 [1.17, 3.33], dAIC_hill = 1.82, was dAIC_lin = 18.8)

### Cells that flip to 'n != 1, direction unresolved'

- `isi-qwen3-1-lowgrid` / Qwen3-1.7B-Base / E (n = 1.35 [0.67, 2.19], dAIC_hill = 4.09, was dAIC_lin = 48.7)
- `isi-qwen3-1-lowgrid` / Qwen3-1.7B-Base / E_beh (n = 0.603 [0.461, 1.1], dAIC_hill = 10.3, was dAIC_lin = 36.5)
- `isi-qwen3-1-lowgrid` / Qwen3-4B-Base / E_beh (n = 1.28 [0.837, 2.04], dAIC_hill = 2.42, was dAIC_lin = 48.3)
- `isi-full-1` / pythia-410m / E (n = 1.66 [0.808, 3.48], dAIC_hill = 4.46, was dAIC_lin = 37.1)
- `isi-full-1` / pythia-410m / E_beh (n = 1.71 [0.783, 3.77], dAIC_hill = 10.9, was dAIC_lin = 47.2)

## What this changes

1. **The clamped Qwen2.5 pair — the paper's key soundness control — survives, and is the single strongest cell in the whole set.** Under the KV-clamp the mechanistic E(k) fits give n = 1.71 [1.30, 2.13] for the base model and n = 2.52 [2.32, 2.85] for instruct, with `delta_AIC_hill` of 64 and 117 respectively. Both CIs sit clear of 1 and the cooperativity parameter buys tens of AIC units over graded saturation, so the previously reported Hill 1.7 (base) / 2.5 (instruct) contrast is *not* an artifact of the linear straw man. The clamped instruct E_vbeh channel also holds (n = 1.43 [1.10, 1.80]); clamped `kl_late` holds for base but goes graded for instruct.

2. **The unclamped Qwen2.5 pair does not survive.** In `isi-qwen-1`, instruct mechanistic E gives n = 0.844 [0.64, 1.29] with `delta_AIC_hill` = -0.29, and both behavioral channels sit at the -2 floor: graded saturation fits those curves as well as any cooperative Hill. The base-model mechanistic cell is censored (midpoint off the right edge of the grid), which is the known unclamped-base sham-null pathology already documented in `results/isi_clamped_analysis.md`. So the ignition claim on this pair rests entirely on the clamped protocol.

3. **Random-init controls now look ignition-like too.** `random-init (Qwen3-1.7B)` scores n = 1.92 [1.64, 2.32] (dAIC_hill = 38.5) on E and n = 2.47 [2.05, 3.02] (38.0) on E_beh, and `random-init (pythia-410m)` scores n = 2.10 [1.55, 3.06] (26.2) on E_beh -- as sharp as, or sharper than, several trained models. A high Hill coefficient on the unclamped protocol is therefore *not* evidence of a trained, broadcast-like mechanism on its own; the discriminating quantities are the threshold k_mid (random-init ignites at k ~ 0.2, an order of magnitude below the trained models) and the amplitude, not the sharpness.

4. **The Pythia scale ladder keeps its top end and loses its middle.** pythia-1.4b (n = 3.31) and pythia-2.8b (n = 3.64) hold comfortably on both channels; pythia-410m drops to `direction unresolved` on both; pythia-70m mechanistic E was already graded under the old baseline and stays graded. The monotone-with-scale story survives in the point estimates of n, but only the two largest models individually clear the honest bar.

5. **Qwen3 ladder: only the 8B model clears the bar** (n = 2.11 [1.18, 4.87] on E, 1.96 [1.29, 3.62] on E_beh). 0.6B/1.7B/4B fall to graded or unresolved. Note this ladder is the *unclamped* companion run, which is exactly the protocol the clamped analysis flags as pathological for base models; the clamped Qwen3 ladder (`isi-qwen3-clamped-1`) is not present locally and should be re-run through this script when it is.

6. **Qwen3.5-9B pair holds on point estimates** (base n = 1.38, instruct n = 2.73, dAIC_hill 15.5 and 51.5) with the recorded CI on n excluding 1 in both cases, but its `delta_AIC_hill` has no CI here because the raw per-prompt curves were not retained locally.

**Bottom line.** The linear baseline called 35/36 interpretable cells ignition-like; the honest n = 1 Hill baseline keeps 21/36. Every cell that flips does so in the direction of 'graded saturation already explains this', never the reverse. The headline clamped Qwen2.5 result is unaffected; several supporting cells, and the interpretation of high n as a trained-model signature, are not.
