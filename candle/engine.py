"""Shared perturbation engine (PLAN section 3).

torch-dependent: this module is exercised inside HF Jobs, not locally.

Design notes
------------
* Additive, transient pulse: h[layer, last_prompt_token] += magnitude * dir,
  applied during the prompt forward only. It persists downstream only through
  the network's own computation and the KV cache.
* Greedy decoding via a manual generation loop (full control + batching).
* Clean-in-batch: every batch's element 0 carries a zero pulse and serves as
  the clean reference for that batch. This guarantees clean and perturbed
  runs share identical kernel/GEMM shapes, so determinism guarantees apply
  cell-for-cell (a batch-1 clean vs batch-N perturbed run could differ by
  rounding alone).
* Traces: residual stream after every block, [n_layers, T, d_model], float16
  on CPU. Offset tau=0 is the pulse token (last prompt token); tau=1..T-1 are
  the first T-1 generated tokens.
* Directions: covariance-matched by default (sample N(0, C) with C estimated
  from clean prompt-token activations at the pulse layer over the prompt
  battery, then normalize to unit length); random-isotropic as option.
* Magnitude: k * median residual L2 norm at the pulse layer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def _get_layers(model):
    """Return the decoder block ModuleList for common HF architectures."""
    # "model.language_model.layers": multimodal wrappers whose text decoder
    # is nested (e.g. Qwen3.5 ForConditionalGeneration; text-only use).
    for path in ("gpt_neox.layers", "model.layers", "transformer.h",
                 "model.language_model.layers"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        return obj
    raise ValueError(f"cannot locate decoder layers on {type(model).__name__}")


@dataclass
class Pulse:
    """Additive transient pulse spec."""

    layer: int
    directions: np.ndarray  # [n_trials, d_model] unit vectors
    magnitude: float  # absolute magnitude (already k * median_norm)


@dataclass
class BatchTrace:
    """Result of one batched capture. Element 0 is always the clean run."""

    resid: np.ndarray  # [batch, n_layers, T, d_model] float16
    tokens: np.ndarray  # [batch, T] int64 token ids (tau=0 = pulse token)
    prompt_len: int

    @property
    def clean_resid(self) -> np.ndarray:
        return self.resid[0]

    def diverged_at(self, b: int) -> int | None:
        """First offset where run b's token differs from clean, else None."""
        diff = np.nonzero(self.tokens[b] != self.tokens[0])[0]
        return int(diff[0]) if diff.size else None


@dataclass
class ExtTrace:
    """Result of one extended batched capture (TIH protocols, PLAN sec 6).

    Element 0 is always the zero-pulse reference run under the SAME
    condition as the other rows (same teacher forcing, same attention
    lesion), so row-vs-row-0 comparisons isolate the pulse effect.
    """

    resid: np.ndarray  # [batch, n_layers, T, d_model] float16
    tokens: np.ndarray  # [batch, T] int64 token ids (tau=0 = pulse token)
    kl_to_ref: np.ndarray  # [batch, T] float32: KL(row_b || row_0) of the
    #                        next-token distribution at each offset tau
    own_argmax: np.ndarray  # [batch, T] int64: each row's OWN greedy argmax
    #   at every step. In mode="free" own_argmax[b, t] is the token row b
    #   emits at tau=t+1; in mode="clamp" it is the token row b WOULD have
    #   emitted had it not been teacher-forced -- the carrier of the
    #   "virtual behavioral" broadcast measure (token flips with the
    #   output-cascade route severed).
    prompt_len: int

    def diverged_at(self, b: int) -> int | None:
        """First offset where run b's token differs from row 0, else None."""
        diff = np.nonzero(self.tokens[b] != self.tokens[0])[0]
        return int(diff[0]) if diff.size else None


class PerturbationEngine:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype=torch.float16,
        random_init: bool = False,
        pulse_layer_frac: float = 0.4,
        chat_template: bool = False,
    ):
        # warn_only: prefer deterministic kernels everywhere they exist, but
        # do not hard-crash on ops lacking one -- assert_deterministic() is
        # the empirical bitwise gate that actually protects the measurements.
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.random_init = random_init
        self.chat_template = chat_template
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if chat_template and self.tokenizer.chat_template is None:
            raise ValueError(
                f"chat_template=True but {model_name} has no chat template"
            )
        if random_init:
            config = AutoConfig.from_pretrained(model_name)
            config._attn_implementation = "eager"
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_config(config)
            model = model.to(dtype)
        else:
            model = self._load_pretrained(model_name, dtype)
        self.model = model.to(device).eval()
        self.layers = _get_layers(self.model)
        self.n_layers = len(self.layers)
        cfg = self.model.config
        # multimodal wrappers keep the decoder dims in a nested text_config
        self.d_model = getattr(cfg, "hidden_size", None) or getattr(
            cfg, "text_config"
        ).hidden_size
        self.pulse_layer = int(round(pulse_layer_frac * self.n_layers))
        self.pulse_layer = min(max(self.pulse_layer, 0), self.n_layers - 1)
        # Filled by fit_directions():
        self.median_norm: float | None = None
        self._cov_chol: np.ndarray | None = None

    @staticmethod
    def _load_pretrained(model_name: str, dtype):
        """AutoModelForCausalLM with fallbacks for multimodal wrappers
        (Qwen3.5 registers only under AutoModelForImageTextToText) and for
        architectures that reject attn_implementation='eager' (hybrid
        linear-attention stacks)."""
        loaders = [AutoModelForCausalLM]
        try:
            from transformers import AutoModelForImageTextToText
            loaders.append(AutoModelForImageTextToText)
        except ImportError:
            pass
        err = None
        for loader in loaders:
            for kwargs in ({"attn_implementation": "eager"}, {}):
                try:
                    return loader.from_pretrained(
                        model_name, torch_dtype=dtype, **kwargs
                    )
                except (ValueError, KeyError) as e:
                    err = e
        raise ValueError(f"cannot load {model_name}: {err}")

    # ------------------------------------------------------------------ #
    # Direction statistics (covariance-matched sampling)
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def fit_directions(self, prompts: list[str]) -> None:
        """Estimate activation covariance + median residual norm at the
        pulse layer from clean forwards over the prompt battery."""
        acts = []
        for prompt in prompts:
            ids = self._encode(prompt)
            out = self.model(ids, output_hidden_states=True, use_cache=False)
            # hidden_states[i+1] = output of block i
            h = out.hidden_states[self.pulse_layer + 1][0]  # [seq, d]
            acts.append(h.float().cpu().numpy())
        acts = np.concatenate(acts, axis=0)  # [total_tokens, d]
        self.median_norm = float(np.median(np.linalg.norm(acts, axis=-1)))
        mu = acts.mean(axis=0, keepdims=True)
        centered = acts - mu
        cov = centered.T @ centered / max(len(centered) - 1, 1)
        cov += 1e-4 * np.trace(cov) / self.d_model * np.eye(self.d_model)
        try:
            self._cov_chol = np.linalg.cholesky(cov).astype(np.float64)
        except np.linalg.LinAlgError:
            # Extreme activation outliers (e.g. Qwen2 attention-sink
            # tokens) can leave cov numerically indefinite even after the
            # ridge. Fall back to an eigen square root: any S with
            # S S^T = cov samples the same N(0, cov) via z @ S.T.
            w, v = np.linalg.eigh((cov + cov.T) / 2.0)
            w = np.clip(w, 0.0, None)
            self._cov_chol = (v * np.sqrt(w)).astype(np.float64)

    def sample_directions(
        self, n: int, seed: int, mode: str = "cov"
    ) -> np.ndarray:
        """[n, d_model] unit-norm directions. mode: 'cov' | 'iso'."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, self.d_model))
        if mode == "cov":
            if self._cov_chol is None:
                raise RuntimeError("call fit_directions() first")
            z = z @ self._cov_chol.T
        elif mode != "iso":
            raise ValueError(f"unknown direction mode {mode!r}")
        return (z / np.linalg.norm(z, axis=-1, keepdims=True)).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Capture
    # ------------------------------------------------------------------ #

    def _encode(self, prompt: str) -> torch.Tensor:
        """Tokenize a prompt. With chat_template=True (instruct models,
        PLAN section 9), wrap the prompt as a single user turn with the
        generation prompt appended, so the last prompt token -- the pulse
        site -- is the final token of the assistant-header, the analog of
        the base model's last raw-prompt token."""
        if self.chat_template:
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
            # transformers v5 returns a BatchEncoding here, v4 a tensor
            if not torch.is_tensor(ids):
                ids = ids["input_ids"]
        else:
            ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        return ids.to(self.device)

    @torch.no_grad()
    def capture_batch(
        self, prompt: str, pulse: Pulse | None, gen_tokens: int = 64, seed: int = 0
    ) -> BatchTrace:
        """Greedy-decode a batch: element 0 clean (zero pulse), elements
        1..n perturbed with pulse.directions. Records the residual stream at
        every layer for the pulse token + the first gen_tokens-1 generated
        tokens (T = gen_tokens).

        Greedy decoding + deterministic algorithms means seed only pins
        torch's RNG state for safety; no sampling happens.
        """
        torch.manual_seed(seed)
        ids = self._encode(prompt)  # [1, seq]
        n_pert = 0 if pulse is None else len(pulse.directions)
        batch = 1 + n_pert
        ids = ids.expand(batch, -1).contiguous()
        prompt_len = ids.shape[1]
        T = gen_tokens

        # Pulse vectors: row 0 zero (clean), rest magnitude * direction.
        vec = torch.zeros(batch, self.d_model, device=self.device, dtype=self.dtype)
        if pulse is not None:
            d = torch.from_numpy(pulse.directions).to(self.device, self.dtype)
            vec[1:] = pulse.magnitude * d
        pulse_pos = prompt_len - 1  # last prompt token

        hook_state = {"active": True}

        def hook(_module, _inp, output):
            if not hook_state["active"]:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            # only fires on the prompt forward (seq dim covers pulse_pos)
            if hidden.shape[1] <= pulse_pos:
                return output
            hidden = hidden.clone()
            hidden[:, pulse_pos, :] += vec
            if isinstance(output, tuple):
                return (hidden,) + tuple(output[1:])
            return hidden

        layer_module = None if pulse is None else self.layers[pulse.layer]
        handle = layer_module.register_forward_hook(hook) if layer_module else None

        try:
            resid = torch.empty(
                batch, self.n_layers, T, self.d_model, dtype=torch.float16
            )
            tokens = torch.empty(batch, T, dtype=torch.long)

            def store(dst, hs):
                # clamp into fp16 range so bf16 values > 65504 do not become
                # inf in the stored trace (clamp is deterministic and
                # identical across clean/perturbed runs).
                for l in range(self.n_layers):
                    dst[:, l, :] = (
                        hs[l + 1][:, -1, :].float().clamp(-65504.0, 65504.0)
                    ).to(torch.float16).cpu()

            # --- prompt forward (pulse applied here) ---
            out = self.model(ids, output_hidden_states=True, use_cache=True)
            hook_state["active"] = False  # transient: never re-applied
            past = out.past_key_values
            store(resid[:, :, 0, :], out.hidden_states)
            tokens[:, 0] = ids[:, -1].cpu()
            next_ids = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            # --- greedy generation, each element independent ---
            for t in range(1, T):
                out = self.model(
                    next_ids,
                    past_key_values=past,
                    output_hidden_states=True,
                    use_cache=True,
                )
                past = out.past_key_values
                store(resid[:, :, t, :], out.hidden_states)
                tokens[:, t] = next_ids[:, 0].cpu()
                next_ids = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        finally:
            if handle is not None:
                handle.remove()

        return BatchTrace(
            resid=resid.numpy(), tokens=tokens.numpy(), prompt_len=prompt_len
        )

    # PLAN-spec convenience wrappers ----------------------------------- #

    def capture_clean(self, prompt: str, gen_tokens: int = 64, seed: int = 0):
        return self.capture_batch(prompt, None, gen_tokens=gen_tokens, seed=seed)

    def capture_perturbed(
        self, prompt: str, pulse: Pulse, gen_tokens: int = 64, seed: int = 0
    ):
        return self.capture_batch(prompt, pulse, gen_tokens=gen_tokens, seed=seed)

    # ------------------------------------------------------------------ #
    # Extended capture: KV-clamp / lobotomy protocols (TIH, PLAN sec 6)
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def capture_ext(
        self,
        prompt: str,
        pulse: Pulse | None,
        gen_tokens: int = 64,
        seed: int = 0,
        mode: str = "free",
        forced_tokens: np.ndarray | None = None,
        lobotomize: bool = False,
    ) -> ExtTrace:
        """Batched capture with per-step next-token KL and optional KV-clamp.

        mode="free": decoding identical to capture_batch (each row greedy on
          its own logits), plus KL(row || row 0) recorded per step. Row 0
          (zero pulse) is the clean run; rows 1..n free-run perturbed
          (the UNCLAMPED condition).
        mode="clamp": KV-clamp protocol. The pulse enters the KV cache at
          the pulse position via the prompt forward, but every generation
          step teacher-forces the same token stream into ALL rows:
          forced_tokens if given, else row 0's greedy argmax (row 0 is
          clean, so its greedy stream IS y_clean). The visible context is
          thus identical to clean for every row; the only carrier of the
          perturbation is the internal KV state.
        lobotomize=True (clamp only, P7 sanity check): during generation
          steps, attention to positions <= pulse position is masked out,
          severing the only route by which the pulsed KV entries can reach
          future computation. Row 0 receives the same lesion, so row-vs-row0
          comparisons isolate the pulse effect *under* the lesion (TIH must
          collapse to ~0). Requires forced_tokens = y_clean, because the
          lesioned row 0's own greedy stream is not y_clean.

        Implementation note: teacher-forced clamping is done step-by-step
        through the KV cache (NOT as one big forward over prompt+y_clean),
        so every kernel launch has exactly the same shapes as the free-mode
        run -- which is what makes the critical correctness gate meaningful
        and achievable at the bitwise level: a zero-pulse clamped row must
        reproduce the free-run clean trace bit-for-bit.
        """
        if mode not in ("free", "clamp"):
            raise ValueError(f"unknown mode {mode!r}")
        if lobotomize and mode != "clamp":
            raise ValueError("lobotomize requires mode='clamp'")
        if lobotomize and forced_tokens is None:
            raise ValueError("lobotomize requires forced_tokens (y_clean)")
        torch.manual_seed(seed)
        ids = self._encode(prompt)  # [1, seq]
        n_pert = 0 if pulse is None else len(pulse.directions)
        batch = 1 + n_pert
        ids = ids.expand(batch, -1).contiguous()
        prompt_len = ids.shape[1]
        T = gen_tokens
        forced = None
        if forced_tokens is not None:
            forced = np.asarray(forced_tokens).ravel()
            if forced.size < T:
                raise ValueError("forced_tokens shorter than gen_tokens")

        vec = torch.zeros(batch, self.d_model, device=self.device, dtype=self.dtype)
        if pulse is not None:
            d = torch.from_numpy(pulse.directions).to(self.device, self.dtype)
            vec[1:] = pulse.magnitude * d
        pulse_pos = prompt_len - 1  # last prompt token

        hook_state = {"active": True}

        def hook(_module, _inp, output):
            if not hook_state["active"]:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] <= pulse_pos:
                return output
            hidden = hidden.clone()
            hidden[:, pulse_pos, :] += vec
            if isinstance(output, tuple):
                return (hidden,) + tuple(output[1:])
            return hidden

        layer_module = None if pulse is None else self.layers[pulse.layer]
        handle = layer_module.register_forward_hook(hook) if layer_module else None

        try:
            resid = torch.empty(
                batch, self.n_layers, T, self.d_model, dtype=torch.float16
            )
            tokens = torch.empty(batch, T, dtype=torch.long)
            kl = torch.empty(batch, T, dtype=torch.float32)
            own_argmax = torch.empty(batch, T, dtype=torch.long)

            def store(dst, hs):
                for l in range(self.n_layers):
                    dst[:, l, :] = (
                        hs[l + 1][:, -1, :].float().clamp(-65504.0, 65504.0)
                    ).to(torch.float16).cpu()

            def record_kl(t, logits):
                # KL(row_b || row_0) of next-token distributions, float32.
                logp = torch.log_softmax(logits.float(), dim=-1)
                kl[:, t] = (logp.exp() * (logp - logp[0:1])).sum(dim=-1).cpu()

            def next_input(logits, t_next):
                if mode == "free":
                    return logits.argmax(dim=-1, keepdim=True)
                if forced is not None:
                    return torch.full(
                        (batch, 1), int(forced[t_next]),
                        dtype=torch.long, device=self.device,
                    )
                # teacher-force row 0's greedy token into all rows
                return (
                    logits[0:1].argmax(dim=-1, keepdim=True)
                    .expand(batch, 1).contiguous()
                )

            lob_mask = None
            if lobotomize:
                # 1 = attend, 0 = masked. Positions <= pulse_pos blocked for
                # all generation-step queries; the prompt forward itself
                # (queries <= pulse_pos) runs unlesioned.
                lob_mask = torch.ones(
                    batch, prompt_len + T, dtype=torch.long, device=self.device
                )
                lob_mask[:, : pulse_pos + 1] = 0

            # --- prompt forward (pulse applied here; never lesioned) ---
            out = self.model(ids, output_hidden_states=True, use_cache=True)
            hook_state["active"] = False  # transient: never re-applied
            past = out.past_key_values
            store(resid[:, :, 0, :], out.hidden_states)
            tokens[:, 0] = ids[:, -1].cpu()
            record_kl(0, out.logits[:, -1, :])
            own_argmax[:, 0] = out.logits[:, -1, :].argmax(dim=-1).cpu()
            next_ids = next_input(out.logits[:, -1, :], 1)

            # --- generation steps ---
            for t in range(1, T):
                kwargs = {}
                if lobotomize:
                    kwargs["attention_mask"] = lob_mask[:, : prompt_len + t]
                    kwargs["position_ids"] = torch.full(
                        (batch, 1), prompt_len + t - 1,
                        dtype=torch.long, device=self.device,
                    )
                out = self.model(
                    next_ids,
                    past_key_values=past,
                    output_hidden_states=True,
                    use_cache=True,
                    **kwargs,
                )
                past = out.past_key_values
                store(resid[:, :, t, :], out.hidden_states)
                tokens[:, t] = next_ids[:, 0].cpu()
                record_kl(t, out.logits[:, -1, :])
                own_argmax[:, t] = out.logits[:, -1, :].argmax(dim=-1).cpu()
                if t + 1 < T:
                    next_ids = next_input(out.logits[:, -1, :], t + 1)
        finally:
            if handle is not None:
                handle.remove()

        return ExtTrace(
            resid=resid.numpy(), tokens=tokens.numpy(),
            kl_to_ref=kl.numpy(), own_argmax=own_argmax.numpy(),
            prompt_len=prompt_len,
        )

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def assert_deterministic(self, prompt: str, gen_tokens: int = 16) -> None:
        """Two identical clean runs must produce bitwise-identical traces
        (PLAN section 9) before any Delta is trusted."""
        a = self.capture_clean(prompt, gen_tokens=gen_tokens, seed=0)
        b = self.capture_clean(prompt, gen_tokens=gen_tokens, seed=0)
        if not np.isfinite(a.resid.astype(np.float32)).all():
            raise AssertionError(
                f"non-finite activations in clean trace for {self.model_name} "
                f"(dtype {self.dtype}): numerical overflow -- use bfloat16"
            )
        if not np.array_equal(a.resid, b.resid):
            raise AssertionError(
                f"nondeterministic traces for {self.model_name}: "
                f"max |diff| = {np.abs(a.resid.astype(np.float32) - b.resid.astype(np.float32)).max()}"
            )
        if not np.array_equal(a.tokens, b.tokens):
            raise AssertionError(f"nondeterministic tokens for {self.model_name}")
