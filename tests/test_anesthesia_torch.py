"""Anesthesia wrapper tests, torch-dependent half.

Builds a tiny random-init GPTNeoX on CPU float32; importorskip-guarded so
the module is skipped locally (no torch) and exercised in HF Jobs. The job
runner re-asserts the same gates on the real model at bf16.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained("EleutherAI/pythia-70m")
    cfg.hidden_size = 32
    cfg.intermediate_size = 64
    cfg.num_hidden_layers = 4
    cfg.num_attention_heads = 4
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    return model.eval()


@pytest.fixture()
def ids():
    torch.manual_seed(1)
    return torch.randint(0, 1000, (1, 12))


@torch.no_grad()
def _logits(model, ids, **kw):
    return model(ids, **kw).logits.clone()


@torch.no_grad()
def test_null_wrapper_identity(tiny_model, ids):
    from candle.anesthesia import NullWrapper

    ref = _logits(tiny_model, ids)
    with NullWrapper():
        out = _logits(tiny_model, ids)
    assert torch.equal(out, ref)


@torch.no_grad()
def test_amnesia_huge_window_bitwise_identity(tiny_model, ids):
    from candle.anesthesia import ContextAmnesia

    ref = _logits(tiny_model, ids)
    with ContextAmnesia(tiny_model, window=10**6):
        out = _logits(tiny_model, ids)
    assert torch.equal(out, ref)
    # hooks removed: back to baseline
    assert torch.equal(_logits(tiny_model, ids), ref)


@torch.no_grad()
def test_amnesia_small_window_changes_output(tiny_model, ids):
    from candle.anesthesia import ContextAmnesia

    ref = _logits(tiny_model, ids)
    with ContextAmnesia(tiny_model, window=2):
        out = _logits(tiny_model, ids)
    assert not torch.equal(out, ref)


@torch.no_grad()
def test_amnesia_matches_explicit_windowed_forward(tiny_model, ids):
    """w applied via hooks == restricting the visible context by hand for
    the last token: with window w, the last query's distribution must
    equal a from-scratch forward over only its w visible tokens ...
    only exactly true without positional differences, so instead check
    the strict banded-mask semantics directly: build the mask the model
    would see and verify banned cells got dtype-min."""
    from candle.anesthesia import ContextAmnesia, get_attn_modules

    seen = {}
    cond = ContextAmnesia(tiny_model, window=3)
    attn0 = get_attn_modules(tiny_model)[0]

    def spy(_m, args, kwargs):
        from candle.anesthesia import _find_attention_mask

        mask, _ = _find_attention_mask(args, kwargs)
        seen["mask"] = None if mask is None else mask.detach().clone()
        return args, kwargs

    with cond:
        h = attn0.register_forward_pre_hook(spy, with_kwargs=True)
        try:
            _logits(tiny_model, ids)
        finally:
            h.remove()
    mask = seen["mask"]
    assert mask is not None and mask.ndim == 4
    q_len, kv_len = mask.shape[-2], mask.shape[-1]
    from candle.anesthesia import window_banned

    banned = window_banned(q_len, kv_len, 3)
    if mask.dtype == torch.bool:
        assert not mask[0, 0][torch.from_numpy(banned)].any()
    else:
        mn = torch.finfo(mask.dtype).min
        assert (mask[0, 0][torch.from_numpy(banned)] == mn).all()


@torch.no_grad()
def test_attn_dropout_p0_identity(tiny_model, ids):
    from candle.anesthesia import AttnDropout

    ref = _logits(tiny_model, ids)
    with AttnDropout(tiny_model, p=0.0, seed=0):
        out = _logits(tiny_model, ids)
    assert torch.equal(out, ref)


@torch.no_grad()
def test_attn_dropout_changes_output_and_removes_cleanly(tiny_model, ids):
    from candle.anesthesia import AttnDropout

    ref = _logits(tiny_model, ids)
    with AttnDropout(tiny_model, p=0.5, seed=0):
        out = _logits(tiny_model, ids)
    assert not torch.equal(out, ref)
    assert torch.equal(_logits(tiny_model, ids), ref)


@torch.no_grad()
def test_attn_dropout_equals_weight_column_zeroing(tiny_model, ids):
    """Channel-zeroing hook == zeroing the same dense.weight columns,
    bitwise (each product term is exactly 0.0 either way). Validates the
    hook mechanics; run per-head and multi-head."""
    from candle.anesthesia import (
        AttnDropout, get_attn_modules, get_out_proj, head_channel_indices,
    )

    n_layers = tiny_model.config.num_hidden_layers
    n_heads = tiny_model.config.num_attention_heads
    head_size = tiny_model.config.hidden_size // n_heads
    for layer, heads in [(1, [0]), (2, [1, 3]), (0, list(range(n_heads)))]:
        hm = np.zeros((n_layers, n_heads), dtype=bool)
        hm[layer, heads] = True
        with AttnDropout(tiny_model, head_mask=hm):
            a = _logits(tiny_model, ids)
        proj = get_out_proj(get_attn_modules(tiny_model)[layer])
        idx = torch.as_tensor(head_channel_indices(np.array(heads), head_size))
        saved = proj.weight[:, idx].clone()
        proj.weight[:, idx] = 0
        try:
            b = _logits(tiny_model, ids)
        finally:
            proj.weight[:, idx] = saved
        assert torch.equal(a, b), f"layer {layer} heads {heads}"


@torch.no_grad()
def test_attn_dropout_head_layout_matches_head_mask(tiny_model, ids):
    """Head-major layout probe: zeroing head h's channels must equal HF's
    head_mask zeroing that head's attention weights (head output becomes
    exactly 0 before the projection either way). Skipped if this
    transformers version does not support head_mask."""
    from candle.anesthesia import AttnDropout

    n_layers = tiny_model.config.num_hidden_layers
    n_heads = tiny_model.config.num_attention_heads
    ref = _logits(tiny_model, ids)
    layer, head = 1, 2
    head_mask_hf = torch.ones(n_layers, n_heads)
    head_mask_hf[layer, head] = 0.0
    try:
        sane = torch.equal(
            _logits(tiny_model, ids, head_mask=torch.ones_like(head_mask_hf)),
            ref)
        via_hf = _logits(tiny_model, ids, head_mask=head_mask_hf)
    except (TypeError, ValueError):
        pytest.skip("transformers version without head_mask support")
    if not sane:
        # e.g. transformers 4.57.x GPTNeoX: head_mask converted to an
        # additive min-mask but multiplied into the weights -- broken path
        pytest.skip("head_mask path broken in this transformers version")
    if torch.equal(via_hf, ref):
        pytest.skip("head_mask accepted but inert in this version")
    hm = np.zeros((n_layers, n_heads), dtype=bool)
    hm[layer, head] = True
    with AttnDropout(tiny_model, head_mask=hm):
        via_hook = _logits(tiny_model, ids)
    assert torch.equal(via_hook, via_hf)


@torch.no_grad()
def test_make_condition_factory(tiny_model):
    from candle.anesthesia import (
        AttnDropout, ContextAmnesia, NullWrapper, make_condition,
    )

    assert isinstance(make_condition(tiny_model, "baseline", 0), NullWrapper)
    c = make_condition(tiny_model, "attn_dropout", 0.3, seed=5)
    assert isinstance(c, AttnDropout) and c.p == 0.3
    c = make_condition(tiny_model, "context_amnesia", 8)
    assert isinstance(c, ContextAmnesia) and c.window == 8
    with pytest.raises(ValueError):
        make_condition(tiny_model, "weight_noise", 0.1)
