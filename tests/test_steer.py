import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from clas_steer.collect import LangStats
from clas_steer.steer import SteerConfig, SteeringController, build_vector, source_direction

D, L_ = 32, 4


def make_stats(seed=0, probe_layer=2):
    g = torch.Generator().manual_seed(seed)
    codes = ["a", "b", "c"]
    lang_mean = torch.randn(3, L_, D, generator=g)
    sem = torch.randn(40, L_, D, generator=g)
    sem[:, :, :3] *= 10          # three dominant content directions
    probes = {probe_layer: {"W": torch.randn(D, 3, generator=g), "b": torch.zeros(3), "acc_val": 1.0}}
    return LangStats(codes, lang_mean, torch.ones(3), sem, probes, {})


def tiny_model(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = Qwen2Config(hidden_size=D, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=120, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).to(dtype).eval()


def test_diffmean_vector_unit_and_pair():
    st = make_stats()
    v = build_vector(st, SteerConfig(layers=[1]), 1, "a", "b")
    assert torch.allclose(v.norm(), torch.tensor(1.0), atol=1e-5)
    ref = st.mu("b", 1) - st.mu("a", 1)
    assert torch.allclose(v, ref / ref.norm(), atol=1e-5)
    with pytest.raises(ValueError):
        build_vector(st, SteerConfig(layers=[1]), 1, None, "b")
    vr = build_vector(st, SteerConfig(layers=[1], mode="vs_rest"), 1, None, "b")
    assert vr.shape == (D,)


def test_orthogonal_projection_removes_content_subspace():
    st = make_stats()
    cfg = SteerConfig(layers=[1], orth_k=3)
    v = build_vector(st, cfg, 1, "a", "b")
    U = st.basis(1, 3)
    assert (U @ v).abs().max() < 1e-5
    assert torch.allclose(v.norm(), torch.tensor(1.0), atol=1e-5)
    # k above the true rank still gives a valid unit vector
    assert torch.isfinite(build_vector(st, SteerConfig(layers=[1], orth_k=20), 1, "a", "b")).all()


class Out:
    pass


def capture(model, ids, ctrl=None):
    """Layer outputs seen AFTER any steering hook (hooks run in registration order)."""
    got = {}
    hs = [model.model.layers[i].register_forward_hook(
        lambda m, a, o, i=i: got.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach().clone()))
        for i in range(L_)]
    with torch.no_grad():
        logits = model(ids).logits
    for h in hs:
        h.remove()
    o = Out(); o.logits = logits; o.layer = got
    return o


def run_with(model, ids, cfg, items, stats=None, record=False):
    stats = stats or make_stats()
    ctrl = SteeringController(stats, cfg, record_trace=record).attach(model)
    ctrl.set_batch(items)
    out = capture(model, ids)
    ctrl.detach()
    return out, ctrl


def test_hook_adds_alpha_times_vector_and_detaches():
    m = tiny_model()
    ids = torch.randint(0, 120, (2, 7))
    base = capture(m, ids)
    items = [{"src": "a", "tgt": "b"}, {"src": "c", "tgt": "b"}]
    cfg = SteerConfig(layers=[1], alpha=3.0)
    out, _ = run_with(m, ids, cfg, items)
    # layer 1 output (hidden_states[2]) must differ by exactly alpha*v at every position
    st = make_stats()
    for r, it in enumerate(items):
        v = build_vector(st, cfg, 1, it["src"], it["tgt"])
        d = out.layer[1][r] - base.layer[1][r]
        assert torch.allclose(d, (3.0 * v).expand_as(d), atol=1e-4)
    # hooks removed -> identical to baseline
    again = capture(m, ids)
    assert torch.equal(again.logits, base.logits)


def test_positions_modes():
    m = tiny_model()
    ids = torch.randint(0, 120, (1, 5))
    base = capture(m, ids).logits
    items = [{"src": "a", "tgt": "b"}]
    out, _ = run_with(m, ids, SteerConfig(layers=[1], alpha=3.0, positions="generated"), items)
    assert torch.equal(out.logits, base)       # prefill only (S>1): 'generated' mode must not touch it
    out, _ = run_with(m, ids, SteerConfig(layers=[1], alpha=3.0, positions="prompt"), items)
    assert not torch.equal(out.logits, base)


def test_gate_fades_when_probe_says_target():
    st = make_stats()
    m = tiny_model()
    ids = torch.randint(0, 120, (1, 6))
    items = [{"src": "a", "tgt": "b"}]
    # probe with huge bias for class 'b' (idx 1): p_target = 1 everywhere -> alpha_t = alpha*floor
    st.probes[2] = {"W": torch.zeros(D, 3), "b": torch.tensor([0.0, 50.0, 0.0]), "acc_val": 1.0}
    base = capture(m, ids)
    cfg = SteerConfig(layers=[2], alpha=4.0, gate=True, gate_floor=0.25)
    out, _ = run_with(m, ids, cfg, items, stats=st)
    v = build_vector(st, cfg, 2, "a", "b")
    d = out.layer[2][0] - base.layer[2][0]
    assert torch.allclose(d, (4.0 * 0.25 * v).expand_as(d), atol=1e-4)
    # probe says 'a' (source): gate open -> full alpha
    st.probes[2] = {"W": torch.zeros(D, 3), "b": torch.tensor([50.0, 0.0, 0.0]), "acc_val": 1.0}
    out, _ = run_with(m, ids, cfg, items, stats=st)
    d = out.layer[2][0] - base.layer[2][0]
    assert torch.allclose(d, (4.0 * v).expand_as(d), atol=1e-3)


def test_gate_requires_probe_layer():
    with pytest.raises(ValueError):
        SteeringController(make_stats(), SteerConfig(layers=[0], gate=True))


def test_ablate_source_removes_component():
    st = make_stats()
    m = tiny_model()
    ids = torch.randint(0, 120, (1, 6))
    items = [{"src": "a", "tgt": "b"}]
    cfg = SteerConfig(layers=[1], alpha=0.0, ablate_src=True)
    out, _ = run_with(m, ids, cfg, items, stats=st)
    s = source_direction(st, 1, "a")
    assert (out.layer[1][0] @ s).abs().max() < 1e-4


def test_trace_recorded_and_row_mismatch_raises():
    st = make_stats()
    m = tiny_model()
    ids = torch.randint(0, 120, (2, 6))
    items = [{"src": "a", "tgt": "b"}] * 2
    _, ctrl = run_with(m, ids, SteerConfig(layers=[2], alpha=1.0), items, stats=st, record=True)
    assert len(ctrl.trace) == 1 and ctrl.trace[0]["p_tgt"].shape == (2,)
    with pytest.raises(RuntimeError):
        run_with(m, ids, SteerConfig(layers=[2], alpha=1.0), items[:1], stats=st)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dtype_safe_close_to_fp32(dtype):
    st = make_stats()
    m32 = tiny_model(torch.float32)
    mlo = tiny_model(torch.float32).to(dtype)
    ids = torch.randint(0, 120, (2, 7))
    items = [{"src": "a", "tgt": "b"}, {"src": "c", "tgt": "a"}]
    cfg = SteerConfig(layers=[2], alpha=2.0, gate=True, orth_k=2, ablate_src=True)
    o32, _ = run_with(m32, ids, cfg, items, stats=st)
    olo, _ = run_with(mlo, ids, cfg, items, stats=st)
    assert olo.logits.dtype == dtype and torch.isfinite(olo.logits.float()).all()
    tol = 0.35 if dtype == torch.bfloat16 else 0.05
    assert (o32.logits - olo.logits.float()).abs().max() < tol


def test_fp16_overflow_is_clamped():
    st = make_stats()
    m = tiny_model(torch.float16)
    ids = torch.randint(0, 120, (1, 5))
    out, _ = run_with(m, ids, SteerConfig(layers=[1], alpha=1e6), [{"src": "a", "tgt": "b"}], stats=st)
    assert torch.isfinite(out.layer[1].float()).all()


def test_tag_unique_per_flag():
    tags = {SteerConfig(layers=[3], alpha=2, **kw).tag() for kw in
            [{}, {"orth_k": 4}, {"gate": True}, {"ablate_src": True}, {"mode": "vs_rest"}, {"positions": "prompt"}]}
    assert len(tags) == 6
