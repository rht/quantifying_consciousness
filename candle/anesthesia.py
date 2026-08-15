"""Anesthesia model wrappers (PLAN section 7): graded degradation applied
to a loaded model *before* measurement, so every index can be validated
against dose-dependent decline.

Phase-4 scope (double-dissociation pair):

  attn_dropout(p)     : zero the outputs of a fixed random subset of
                        attention heads (fraction p of each layer's heads),
                        same subset for the whole run. Predicted: graded
                        integration loss -> all indices move toward the
                        noise/floor regime.
  context_amnesia(w)  : sliding-window causal attention -- every query may
                        only attend the last w positions (self included).
                        Predicted: selectively kills TIH (temporal binding)
                        while sparing PCI's spatial complexity -- the
                        double dissociation.

Mechanisms
----------
attn_dropout hooks the attention block's *output projection* (GPTNeoX:
``attention.dense``; Llama-style: ``self_attn.o_proj``) with a forward
pre-hook that zeroes the pre-projection channels belonging to the selected
heads. The pre-projection tensor is the head-major concat of per-head
attention outputs (``attn_output.transpose(1, 2).reshape(b, s, H*hd)`` in
every HF eager implementation), so head h owns channels
``[h*head_size, (h+1)*head_size)``. Zeroing input channels of a Linear is
bitwise-identical to zeroing the same weight *columns* (each scalar
product term is exactly 0.0 either way, summation order unchanged), which
is what the in-job gate asserts; the head-major layout itself is probed
via HF's ``head_mask`` argument where supported.

Head subsets are *nested across doses*: one per-layer permutation of head
indices is drawn per seed, and dose p drops the first round(p * n_heads)
heads of each layer's permutation. Dose-response curves therefore reflect
increasing damage, not subset resampling noise.

context_amnesia hooks every attention module with a forward pre-hook
(with_kwargs) that edits the 4-D additive/bool attention mask the model
already built: positions with q_pos - kv_pos >= w are masked out. When the
banned set is empty (w >= sequence length) the original mask object is
passed through untouched, so a huge window is *bitwise* identical to the
unwrapped model -- that is the in-job identity gate.

The numpy helpers (head subsets, window geometry) are importable without
torch and unit-tested locally; the wrapper classes lazy-import torch and
are exercised in-job.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------- #
# numpy-only geometry (unit-tested locally, no torch)
# --------------------------------------------------------------------- #


def n_dropped(n_heads: int, p: float) -> int:
    """Number of heads zeroed at dose p: round(p * n_heads), in [0, H]."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout fraction p={p} outside [0, 1]")
    return int(np.clip(round(p * n_heads), 0, n_heads))


def head_permutation(n_layers: int, n_heads: int, seed: int = 0) -> np.ndarray:
    """[n_layers, n_heads] int array: an independent permutation of head
    indices per layer. The *prefix* of each row is the drop set, so
    subsets are nested across doses (see module docstring)."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_heads) for _ in range(n_layers)])


def head_subsets(
    n_layers: int, n_heads: int, p: float, seed: int = 0
) -> np.ndarray:
    """bool [n_layers, n_heads]: True = this head's output is zeroed at
    dose p. Exactly n_dropped(n_heads, p) True entries per layer; nested:
    the True set at a lower p is a subset of the set at any higher p
    (same seed)."""
    perm = head_permutation(n_layers, n_heads, seed)
    k = n_dropped(n_heads, p)
    mask = np.zeros((n_layers, n_heads), dtype=bool)
    for l in range(n_layers):
        mask[l, perm[l, :k]] = True
    return mask


def head_channel_indices(heads: np.ndarray, head_size: int) -> np.ndarray:
    """Flattened channel indices (head-major layout) for the given head
    indices: head h owns [h*head_size, (h+1)*head_size)."""
    heads = np.asarray(heads, dtype=np.int64).ravel()
    if heads.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(
        [np.arange(h * head_size, (h + 1) * head_size) for h in heads]
    )


def window_banned(q_len: int, kv_len: int, w: int) -> np.ndarray:
    """bool [q_len, kv_len]: True = banned by a sliding window of width w
    (each query may attend positions q_pos - w + 1 .. q_pos, i.e. w
    positions including itself). Query j corresponds to absolute position
    kv_len - q_len + j (holds for both the full prompt forward and
    single-token cached generation steps). The future (kv_pos > q_pos) is
    NOT banned here -- the model's own causal mask already handles it, and
    leaving it untouched is what makes w >= kv_len exactly a no-op."""
    if w < 1:
        raise ValueError(f"window w={w} must be >= 1")
    q_pos = np.arange(kv_len - q_len, kv_len, dtype=np.int64)[:, None]
    kv_pos = np.arange(kv_len, dtype=np.int64)[None, :]
    return (q_pos - kv_pos) >= w


# --------------------------------------------------------------------- #
# module resolution (works on a loaded torch model; no torch import
# needed at module level)
# --------------------------------------------------------------------- #

_LAYER_PATHS = ("gpt_neox.layers", "model.layers", "transformer.h")
_ATTN_NAMES = ("attention", "self_attn", "attn")
_OUT_PROJ_NAMES = ("dense", "o_proj", "out_proj", "c_proj")


def get_attn_modules(model) -> list:
    """The per-layer attention modules for common HF architectures."""
    for path in _LAYER_PATHS:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        layers = obj
        break
    else:
        raise ValueError(f"cannot locate decoder layers on {type(model).__name__}")
    attns = []
    for layer in layers:
        for name in _ATTN_NAMES:
            if hasattr(layer, name):
                attns.append(getattr(layer, name))
                break
        else:
            raise ValueError(f"cannot locate attention module on {type(layer).__name__}")
    return attns


def get_out_proj(attn_module):
    """The attention output projection Linear (input = head-major concat
    of per-head attention outputs)."""
    for name in _OUT_PROJ_NAMES:
        if hasattr(attn_module, name):
            return getattr(attn_module, name)
    raise ValueError(f"cannot locate output projection on {type(attn_module).__name__}")


# --------------------------------------------------------------------- #
# wrappers (lazy torch)
# --------------------------------------------------------------------- #


class Wrapper:
    """Base: hook bookkeeping + context-manager protocol."""

    condition = "base"
    dose: float = 0.0

    def __init__(self):
        self._handles: list = []

    def apply(self) -> "Wrapper":
        if self._handles:
            raise RuntimeError("wrapper already applied")
        self._register()
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self.apply()

    def __exit__(self, *exc):
        self.remove()
        return False

    def _register(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


class NullWrapper(Wrapper):
    """Baseline: no modification (uniform code path in runners)."""

    condition = "baseline"

    def _register(self) -> None:
        pass


class AttnDropout(Wrapper):
    """Zero the outputs of a fixed subset of attention heads.

    p         : fraction of heads zeroed per layer (round(p*H) heads).
    seed      : selects the (nested) head subsets.
    head_mask : optional explicit bool [n_layers, n_heads] override
                (used by the in-job correctness gates and tests).
    """

    condition = "attn_dropout"

    def __init__(self, model, p: float = 0.0, seed: int = 0, head_mask=None):
        super().__init__()
        import torch

        attns = get_attn_modules(model)
        cfg = model.config
        n_heads = cfg.num_attention_heads
        if cfg.hidden_size % n_heads:
            raise ValueError("hidden_size not divisible by num_attention_heads")
        head_size = cfg.hidden_size // n_heads
        if head_mask is None:
            head_mask = head_subsets(len(attns), n_heads, p, seed)
        head_mask = np.asarray(head_mask, dtype=bool)
        if head_mask.shape != (len(attns), n_heads):
            raise ValueError(
                f"head_mask shape {head_mask.shape} != {(len(attns), n_heads)}"
            )
        self.p = self.dose = float(p)
        self.seed = seed
        self.head_mask = head_mask
        self.n_heads = n_heads
        self.head_size = head_size
        self._targets = []
        for l, attn in enumerate(attns):
            heads = np.nonzero(head_mask[l])[0]
            if heads.size == 0:
                continue
            proj = get_out_proj(attn)
            idx = torch.as_tensor(
                head_channel_indices(heads, head_size), dtype=torch.long,
                device=proj.weight.device,
            )
            self._targets.append((proj, idx))

    def _register(self) -> None:
        for proj, idx in self._targets:
            self._handles.append(
                proj.register_forward_pre_hook(self._make_hook(idx))
            )

    @staticmethod
    def _make_hook(idx):
        def hook(_module, args):
            x = args[0].clone()
            x[..., idx] = 0
            return (x,) + tuple(args[1:])

        return hook


class ContextAmnesia(Wrapper):
    """Sliding-window causal attention: every query attends at most the
    last `window` positions (self included), enforced by editing the 4-D
    attention mask each attention module receives.

    Float (additive) masks get torch.finfo(dtype).min at banned cells;
    bool masks (True = attend) get banned cells cleared. An empty banned
    set passes the original mask object through untouched, so
    window >= total sequence length is bitwise-identical to no wrapper.
    """

    condition = "context_amnesia"

    def __init__(self, model, window: int):
        super().__init__()
        if int(window) < 1:
            raise ValueError(f"window {window} must be >= 1")
        self.window = int(window)
        self.dose = float(window)
        self._attns = get_attn_modules(model)
        self._banned_cache: dict = {}

    def _banned(self, q_len: int, kv_len: int, device):
        import torch

        key = (q_len, kv_len, str(device))
        hit = self._banned_cache.get(key)
        if hit is None:
            b = window_banned(q_len, kv_len, self.window)
            hit = (bool(b.any()), torch.from_numpy(b).to(device))
            self._banned_cache[key] = hit
        return hit

    def _register(self) -> None:
        import torch

        def hook(_module, args, kwargs):
            mask, where = _find_attention_mask(args, kwargs)
            if mask is None:
                raise RuntimeError(
                    "context_amnesia: attention module received no 4-D "
                    "attention mask (non-eager attention path?); cannot "
                    "apply the sliding window safely"
                )
            q_len, kv_len = mask.shape[-2], mask.shape[-1]
            any_banned, banned = self._banned(q_len, kv_len, mask.device)
            if not any_banned:
                return args, kwargs  # untouched object: identity is bitwise
            if mask.dtype == torch.bool:
                new = mask & ~banned
            else:
                new = mask.masked_fill(banned, torch.finfo(mask.dtype).min)
            return _replace_attention_mask(args, kwargs, where, new)

        for attn in self._attns:
            self._handles.append(
                attn.register_forward_pre_hook(hook, with_kwargs=True)
            )


def _find_attention_mask(args, kwargs):
    """Locate the 4-D attention mask in an attention module's call.

    Returns (mask_tensor_or_None, where) with where = ("kwargs", key) or
    ("args", index). Robust to transformers versions passing the mask
    positionally or by keyword."""
    m = kwargs.get("attention_mask")
    if m is not None and getattr(m, "ndim", 0) == 4:
        return m, ("kwargs", "attention_mask")
    for i, a in enumerate(args):
        if getattr(a, "ndim", 0) == 4:
            return a, ("args", i)
    return None, None


def _replace_attention_mask(args, kwargs, where, new):
    kind, key = where
    if kind == "kwargs":
        kwargs = dict(kwargs)
        kwargs[key] = new
        return args, kwargs
    args = list(args)
    args[key] = new
    return tuple(args), kwargs


# --------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------- #


def make_condition(model, name: str, dose: float, seed: int = 0) -> Wrapper:
    """Build a wrapper by condition name.

    name = "baseline" (dose ignored) | "attn_dropout" (dose = p) |
    "context_amnesia" (dose = window w).
    """
    if name == "baseline":
        return NullWrapper()
    if name == "attn_dropout":
        return AttnDropout(model, p=float(dose), seed=seed)
    if name == "context_amnesia":
        return ContextAmnesia(model, window=int(dose))
    raise ValueError(f"unknown anesthesia condition {name!r}")
