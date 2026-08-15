"""Engine tests: torch-dependent, skipped locally, exercised in HF Jobs."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

MODEL = "EleutherAI/pythia-70m"


@pytest.fixture(scope="module")
def engine():
    from candle.engine import PerturbationEngine

    return PerturbationEngine(
        MODEL,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )


def test_deterministic(engine):
    engine.assert_deterministic("The quick brown fox", gen_tokens=8)


def test_zero_pulse_equals_clean(engine):
    from candle.engine import Pulse

    prompt = "Once upon a time"
    zero = Pulse(
        layer=engine.pulse_layer,
        directions=np.zeros((2, engine.d_model), dtype=np.float32),
        magnitude=0.0,
    )
    tr = engine.capture_batch(prompt, zero, gen_tokens=8)
    assert tr.resid.shape[0] == 3
    # zero pulse in-batch must match the in-batch clean bitwise
    assert np.array_equal(tr.resid[1], tr.resid[0])
    assert np.array_equal(tr.tokens[1], tr.tokens[0])
    assert tr.diverged_at(1) is None


def test_pulse_produces_downstream_response(engine):
    from candle.engine import Pulse

    prompt = "Once upon a time"
    engine.fit_directions([prompt, "def f(x):"])
    dirs = engine.sample_directions(2, seed=0, mode="cov")
    pulse = Pulse(
        layer=engine.pulse_layer, directions=dirs, magnitude=engine.median_norm
    )
    tr = engine.capture_batch(prompt, pulse, gen_tokens=8)
    delta0 = np.abs(
        tr.resid[1].astype(np.float32) - tr.resid[0].astype(np.float32)
    )
    # response present at the pulse cell and only in layers >= pulse layer at tau=0
    assert delta0[engine.pulse_layer, 0].max() > 0
    assert delta0[: engine.pulse_layer, 0].max() == 0


def test_directions_unit_norm(engine):
    engine.fit_directions(["hello world"])
    for mode in ("cov", "iso"):
        d = engine.sample_directions(5, seed=1, mode=mode)
        assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-5)
    # seeded reproducibility
    assert np.array_equal(
        engine.sample_directions(3, seed=2), engine.sample_directions(3, seed=2)
    )
