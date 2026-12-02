import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import Qwen2Config, Qwen2ForCausalLM

from clas_steer.c2_stage import build_arms, family_verdict, kill_verdict
from clas_steer.collect import LangStats
from clas_steer.decision import (Arm, DecisionController, dual_stream_active, gate_lambda, generate_decision,
                                 mix_logp, score_heads, scope_for, select_heads, truncated_jsd)

D, L_, V = 32, 4, 120
CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "c2_night.yaml").read_text())


class Enc(dict):
    def to(self, dev):
        return Enc({k: v.to(dev) for k, v in self.items()})


class FakeTok:
    """Char-level tokenizer with left padding; ids 1..99, pad 0."""
    pad_token_id, eos_token_id, padding_side = 0, None, "left"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "U:" + msgs[0]["content"] + "\nA:"

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        ids = [[1 + ord(c) % 98 for c in t] for t in texts]
        n = max(map(len, ids))
        x = torch.zeros(len(ids), n, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for i, r in enumerate(ids):
            x[i, n - len(r):] = torch.tensor(r)
            m[i, n - len(r):] = 1
        return Enc(input_ids=x, attention_mask=m)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(33 + int(i) % 90) for i in ids if int(i) != 0)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(hidden_size=D, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=V, max_position_embeddings=256)
    m = Qwen2ForCausalLM(cfg).eval()
    m.generation_config.eos_token_id = None
    return m


def make_stats(seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = ["en", "fr", "de"]
    return LangStats(codes, torch.randn(3, L_, D, generator=g), torch.ones(3), torch.randn(10, L_, D, generator=g), {}, {})


ITEMS = [{"src": "fr", "tgt": "de", "prompt": "bonjour le monde"}, {"src": "en", "tgt": "de", "prompt": "hi"},
         {"src": "fr", "tgt": "de", "prompt": "une question un peu plus longue"}]


def hf_ref(model, tok, items, n):
    outs = []
    for it in items:
        enc = tok([tok.apply_chat_template([{"role": "user", "content": it["prompt"]}])])
        g = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=0)
        outs.append(tok.decode(g[0, enc["input_ids"].shape[1]:]))
    return outs


def test_truncated_jsd_properties():
    a = torch.log_softmax(torch.randn(3, V), -1)
    assert torch.allclose(truncated_jsd(a, a), torch.zeros(3), atol=1e-6)
    one = torch.full((1, V), -30.0); one[0, 3] = 0.0
    two = torch.full((1, V), -30.0); two[0, 7] = 0.0
    assert truncated_jsd(one, two)[0] > 0.99
    b = torch.log_softmax(torch.randn(3, V), -1)
    d1, d2 = truncated_jsd(a, b), truncated_jsd(b, a)
    assert torch.allclose(d1, d2, atol=1e-6) and (d1 >= 0).all() and (d1 <= 1 + 1e-6).all()


def test_gate_lambda_grows_with_conflict_and_mix_endpoints():
    d = torch.tensor([0.0, 0.05, 0.3, 1.0])
    lam = gate_lambda(d, 0.15, 0.1)
    assert abs(lam[0] - 0.1) < 1e-6 and (lam[1:] > lam[:-1]).all() and lam[-1] <= 1.0
    lo, li = torch.log_softmax(torch.randn(2, V), -1), torch.log_softmax(torch.randn(2, V), -1)
    assert torch.allclose(mix_logp(lo, li, torch.zeros(2)), lo)
    assert torch.allclose(mix_logp(lo, li, torch.ones(2)), li)


def test_scope_table():
    base = Arm(name="b", family="b", alpha=1.0)
    assert [scope_for(base, s, "int") for s in range(3)] == ["all"] * 3
    st = Arm(name="s", family="s", alpha=1.0, steps_k=3)
    assert [scope_for(st, s, "int") for s in range(5)] == ["last", "all", "all", "none", "none"]
    assert scope_for(st, 0, "orig") == "none"
    g = Arm(name="g", family="g", alpha=1.0, gate=True, steps_k=2)
    assert [dual_stream_active(g, s) for s in range(4)] == [True, True, False, False]
    assert dual_stream_active(Arm(name="g", family="g", alpha=1.0, gate=True), 50)
    assert not dual_stream_active(base, 0)


def test_manual_loop_matches_hf_generate_with_left_padding():
    m, tok = tiny_model(), FakeTok()
    mine = generate_decision(m, tok, ITEMS, None, Arm(name="n", family="n", alpha=0.0), max_new_tokens=6, batch_size=3)
    assert mine == hf_ref(m, tok, ITEMS, 6)


def test_manual_loop_applies_the_models_repetition_penalty_like_hf_generate():
    # Qwen2.5-Instruct ships repetition_penalty=1.05 and model.generate applies it even when greedy
    m, tok = tiny_model(), FakeTok()
    m.generation_config.repetition_penalty = 1.5
    mine = generate_decision(m, tok, ITEMS, None, Arm(name="n", family="n", alpha=0.0), max_new_tokens=6, batch_size=3)
    assert mine == hf_ref(m, tok, ITEMS, 6)


def test_decision_window_limits_hook_calls_and_gate_trace():
    m, tok, st = tiny_model(), FakeTok(), make_stats()
    arm = Arm(name="a", family="a", alpha=6.0, steps_k=2, gate=True, heads=True, beta=0.0, layer=1, seed=1)
    ctrl = DecisionController(st, arm, 1, [(1, 0), (2, 1)]).attach(m)
    trace = []
    generate_decision(m, tok, ITEMS, ctrl, arm, max_new_tokens=6, batch_size=3, trace=trace)
    ctrl.detach()
    assert ctrl.calls["delta"] == 2 and ctrl.calls["q"] == 2 * 2      # 2 forwards x 2 hooked layers (delta: 1 layer)
    assert [t["step"] for t in trace] == [0, 1]
    assert all(0 <= t["lam"] <= 1 and 0 <= t["jsd"] <= 1 for t in trace)
    assert len(m.model.layers[1]._forward_hooks) == 0 and len(m.model.layers[1].self_attn.q_proj._forward_hooks) == 0


def test_intervention_changes_logits_and_inactive_window_does_not():
    m, tok, st = tiny_model(), FakeTok(), make_stats()
    plain = generate_decision(m, tok, ITEMS, None, Arm(name="n", family="n", alpha=0.0), max_new_tokens=8, batch_size=3)
    big = Arm(name="a", family="a", alpha=60.0, layer=1)
    ctrl = DecisionController(st, big, 1).attach(m)
    steered = generate_decision(m, tok, ITEMS, ctrl, big, max_new_tokens=8, batch_size=3)
    ctrl.detach()
    assert steered != plain
    # head scale only: beta=1 attaches no q hooks and matches the plain loop exactly
    hb = Arm(name="h", family="h", alpha=0.0, heads=True, beta=1.0, layer=1)
    c2 = DecisionController(st, hb, 1, [(1, 0)]).attach(m)
    assert generate_decision(m, tok, ITEMS, c2, hb, max_new_tokens=8, batch_size=3) == plain
    c2.detach()


def test_gate_with_identical_branches_equals_plain():
    m, tok, st = tiny_model(), FakeTok(), make_stats()
    plain = generate_decision(m, tok, ITEMS, None, Arm(name="n", family="n", alpha=0.0), max_new_tokens=6, batch_size=3)
    arm = Arm(name="g", family="g", alpha=0.0, gate=True, layer=1)      # no hooks -> both streams identical
    ctrl = DecisionController(st, arm, 1).attach(m)
    tr = []
    out = generate_decision(m, tok, ITEMS, ctrl, arm, max_new_tokens=6, batch_size=3, trace=tr)
    ctrl.detach()
    assert out == plain and all(t["jsd"] < 1e-5 for t in tr) and len(tr) == 6


def test_score_heads_shape_and_selection():
    m, tok, st = tiny_model(), FakeTok(), make_stats()
    sc = score_heads(m, tok, ["abc def", "xyz uvw", "hello", "monde"], st, "en", layer_min_frac=0.5, batch_size=2)
    assert len(sc) == 2 * 4 and all((l >= 2) for l, _ in sc) and np.isfinite(list(sc.values())).all()
    sel = select_heads(sc, 0.25, min_score=-1e9)
    assert len(sel) == 2 and sel[0] == max(sc, key=sc.get)
    assert all(sc[h] > 0 for h in select_heads(sc, 1.0))


def test_family_verdict_and_kill():
    rng = np.random.default_rng(0)
    base = 0.50 + rng.normal(0, 0.01, 500)
    win = family_verdict(0.50, base, [0.60, 0.61, 0.59], [0.60 + rng.normal(0, 0.01, 500) for _ in range(3)])
    assert win["beats"] and win["ci_excludes_0"] and win["n_seeds"] == 3
    lose = family_verdict(0.50, base, [0.505, 0.49, 0.51], [0.50 + rng.normal(0, 0.01, 500) for _ in range(3)])
    assert not lose["beats"]
    assert kill_verdict([dict(lose, family="x")]) == {"kill": True, "winners": [], "n_families": 1}
    assert kill_verdict([dict(lose, family="x"), dict(win, family="y")])["winners"] == ["y"]


def test_arm_plan_per_session():
    a1, a2 = build_arms(CFG, 1, 16, 8.0), build_arms(CFG, 2, 16, 8.0)
    n1, n2 = [a.name for a in a1], [a.name for a in a2]
    assert n1[:2] == ["base", "none"] and n2[:2] == ["base", "none"]
    assert all(not a.gate for a in a1) and any(a.heads for a in a1) and any(a.steps_k for a in a1)
    assert any(a.gate and not a.heads for a in a2) and any(a.gate and a.heads and a.steps_k for a in a2)
    assert not any(a.steps_k and not a.gate for a in a2) and not any(a.heads and not a.gate for a in a2)
    assert len(n1) == 2 + 2 + 3 * 3 and len(n2) == 2 + 2 + 3 * 4
    seeds_in_order = [a.seed for a in a1 if a.seed is not None]
    assert seeds_in_order == sorted(seeds_in_order, key=[42, 123, 2024].index)
    assert {a.seed for a in a1 if a.heads} == {42, 123, 2024}
    assert all(a.alpha == 0 for a in a1 if a.family.startswith("heads_alone"))


def test_yaml_language_codes_are_strings():
    assert "no" in CFG["langs"] and all(isinstance(c, str) for c in CFG["langs"])
    assert "Respond in" not in yaml.safe_dump(CFG)
