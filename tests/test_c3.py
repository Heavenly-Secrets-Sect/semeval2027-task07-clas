"""C3: pair subsets, arm plans, pins, access fallback, bootstrap/agreement metrics, random direction, Combo hooks.
Tiny random models only (seconds, no downloads)."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from clas_steer import access as A
from clas_steer import c3_stage as C
from clas_steer import langs as L
from clas_steer.metrics import bootstrap_items, bootstrap_lss, kendall_tau, make_resamples, question_counts, weighted_kappa
from clas_steer.steer import SteerConfig, build_vector

ROOT = Path(__file__).resolve().parents[1]
SEL = yaml.safe_load((ROOT / "configs" / "c3_select.yaml").read_text())
REP = yaml.safe_load((ROOT / "configs" / "c3_report.yaml").read_text())


def test_pairs_file_matches_generator_and_design():
    pf = C.load_pairs()
    assert pf["report"] == C.make_report_pairs()
    rep = pf["report"]
    by = Counter(t for t, _, _ in rep)
    assert by == {"t1": 30, "t2": 30, "t3": 21}
    t1 = [(s, t) for tr, s, t in rep if tr == "t1"]
    assert all(s != t for s, t in t1) and len(set(t1)) == 30
    assert Counter(s for s, _ in t1) == Counter({c: 3 for c in L.HIGH}) == Counter(t for _, t in t1)
    t2 = [(s, t) for tr, s, t in rep if tr == "t2"]
    assert Counter(t for _, t in t2) == Counter({c: 3 for c in L.LOW}) and all(s in L.HIGH for s, _ in t2)
    t3 = [(s, t) for tr, s, t in rep if tr == "t3"]
    assert Counter(t for _, t in t3) == Counter({"ja": 7, "ru": 7, "de": 7}) and all(s != t for s, t in t3)
    sel = pf["selection"]
    assert Counter(t for t, _, _ in sel) == {"t1": 4, "t2": 4, "t3": 4} and all(s != t for _, s, t in sel)
    langs = set(SEL["langs"])
    assert all(s in langs and t in langs for _, s, t in sel + rep)


def test_item_plans_selection_and_report():
    pf = C.load_pairs()
    sel = C.item_plan(pf["selection"], pf["selection_questions"])
    assert len(sel) == 360 and {q for *_, q in sel} == set(range(30))
    rep = C.item_plan(pf["report"], pf["report_questions"], per_pair=10, rotate=True)
    assert len(rep) == 810
    qs = Counter(q for *_, q in rep)
    assert set(qs) == set(range(30, 70)) and max(qs.values()) - min(qs.values()) <= 10
    assert not set(qs) & set(range(30))                                   # held-out never touches selection questions
    assert len(C.item_plan(pf["selection"], (0, 30), limit_q=10)) == 120


def test_select_arms_grid_lape_and_components():
    A_ = C.build_select_A(SEL, 32, anchor={"layer": 10, "alpha": 12})
    names = [a.name for a in A_]
    assert names[:3] == ["none", "prompt_ref", "lape_r5"]
    grid = [a for a in A_ if a.role == "grid"]
    assert len(grid) == 20 and sorted({a.layer for a in grid}) == [6, 9, 12, 16]
    assert grid[0].ratio == 0.5                                            # priority order
    assert {a.name for a in A_ if a.kind == "lape"} == {"lape_r1", "lape_r3", "lape_r5", "lape_r8"}
    assert "anchor_dm_l10_a12" in names
    assert C.grid_layers(28, SEL["grid"]["layer_fracs"]) == [5, 8, 10, 14]   # Qwen: C1 best L10 inside the grid
    norms = [float(i + 1) for i in range(32)]
    A_ = [C.resolve_alpha(a, norms) for a in A_]
    g = next(a for a in A_ if a.name == "dm_l12_r2")
    assert g.alpha == pytest.approx(2 * 13.0)
    assert next(a for a in A_ if a.role == "anchor").alpha == 12           # raw alpha kept
    base = next(a for a in A_ if a.name == "dm_l9_r0.5")
    B = C.build_select_B(SEL, base)
    bn = [b.name for b in B]
    assert bn == ["gate_m1", "gate_m1.5", "orth_k8", "gate_orth_m1", "vs_rest", "rand_dir_s42", "rand_dir_s123",
                  "rand_dir_s2024", "heads_b0_s42", "heads_b0_s123", "heads_b0_s2024", "cgate_t0.05"]
    assert all(b.layer == 9 and b.phase == "B" for b in B)
    assert next(b for b in B if b.name == "gate_m1.5").alpha == pytest.approx(1.5 * base.alpha)
    assert {b.role for b in B if b.manual} == {"exploratory"}
    assert C.edge_flags(base, [a for a in A_ if a.role == "grid"]) == []
    corner = next(a for a in A_ if a.name == "dm_l6_r2")
    assert C.edge_flags(corner, [a for a in A_ if a.role == "grid"]) == ["lowest_layer", "largest_ratio"]


def test_pick_base_tiebreak():
    rows = [{"arm": "a", "lss": 0.5, "lfs": 0.4, "or": 0.9}, {"arm": "b", "lss": 0.5, "lfs": 0.6, "or": 0.8},
            {"arm": "lape", "lss": 0.9, "lfs": 0.9, "or": 0.9}]
    assert C.pick_base(rows, {"a", "b"})["arm"] == "b"
    with pytest.raises(RuntimeError):
        C.pick_base(rows, {"zzz"})


NULL_PIN = {"layer": None, "layer_frac": None, "ratio": None, "lape_rate": None, "proposed": None}


def _null_report_cfg(tmp_path):
    """c3_report.yaml with every pin null (the committed one is filled since 2026-12-05: tests/test_c3r2.py)."""
    cfg = yaml.safe_load((ROOT / "configs" / "c3_report.yaml").read_text())
    cfg["pins"] = {k: dict(NULL_PIN) for k in cfg["pins"]}
    p = tmp_path / "c3_report_null.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_report_pins_fail_fast_and_arms():
    for k in REP["pins"]:
        with pytest.raises(C.PinMissing, match="PIN REQUIRED"):
            C.check_pins(NULL_PIN, k)
    pin = {"layer_frac": 0.28125, "ratio": 1.0, "lape_rate": 5, "proposed": {"gate_mult": 1.5, "orth": True, "heads": False, "cgate": False}}
    C.check_pins(pin, "llama")
    arms = C.build_report(REP, pin, 32)
    names = [a.name for a in arms]
    assert names == ["none", "prompt_ref", "dm_best", "lape_best", "proposed", "proposed_no_gate", "proposed_no_orth",
                     "rand_dir_s42", "vs_rest"]
    p = next(a for a in arms if a.name == "proposed")
    assert p.gate and p.orth_k == 8 and p.ratio == 1.5 and p.layer == 9
    assert not next(a for a in arms if a.name == "proposed_no_gate").gate
    killed = dict(pin, proposed={})
    assert "proposed" not in [a.name for a in C.build_report(REP, killed, 32)]
    only = C.build_report(REP, pin, 32, only=["none", "dm_best", "proposed"])
    assert [a.name for a in only] == ["none", "dm_best", "proposed"]


def test_report_stage_refuses_without_pins(tmp_path):
    rc = C.run("c3_report", str(_null_report_cfg(tmp_path)), tmp_path / "out", tmp_path / "work", 1)
    assert rc == 8
    assert "PIN_REQUIRED" in (tmp_path / "out" / "summary.json").read_text()


def test_priors_and_kinds():
    p = C.build_priors(SEL, 96)
    assert p["gen_hf_96"] == pytest.approx(0.40) and p["gen_cgate_96"] == pytest.approx(0.88)
    p4 = C.build_priors(REP, 384)
    assert p4["gen_hf_384"] == pytest.approx(0.48 * 4 * 1.15) and p4["judge_logit"] == pytest.approx(0.78 * 1.8)   # measured c3-r1b rates
    a = C.dm_arm("x", 3, ratio=1.0, cgate_tau=0.05)
    assert C.gen_kind(a, 96) == "gen_cgate_96" and C.gen_kind(C.C3Arm("none", "none"), 96) == "gen_hf_96"


def test_session_manifest():
    assert set(SEL["sessions"]) == {1, 2, 3, 4, 5}
    assert SEL["sessions"][1]["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert SEL["sessions"][2]["model"] == "CohereLabs/tiny-aya-global"
    assert SEL["sessions"][5]["role"] == "agreement"
    assert SEL["sessions"][1]["fallbacks"] == []                           # owner policy: no mirror by default
    assert len(C.build_agreement(SEL, 28)) == 11
    # kaggle-run.yml now points at c3-r1b (c3_grid): checked in tests/test_c3b.py


# ---------------------------------------------------------------- access
def test_access_fallback_and_banner(tmp_path):
    class GatedRepoError(Exception):
        pass
    calls, logs = [], []

    def dl(mid, dest, token):
        calls.append(mid)
        if mid.startswith("meta-llama"):
            raise GatedRepoError("403 Client Error: Access to model is restricted")
        dest.mkdir(parents=True)
        (dest / "config.json").write_text("{}")
        (dest / "model-00001.safetensors").write_text("w")
    ok = lambda d: None  # noqa: E731
    acc = A.resolve_model("meta-llama/Llama-3.1-8B-Instruct", ["unsloth/Llama-3.1-8B-Instruct"], "tok", tmp_path,
                          log=logs.append, downloader=dl, validator=ok)
    assert acc.fallback and acc.used == "unsloth/Llama-3.1-8B-Instruct" and Path(acc.path).is_dir()
    text = "\n".join(logs)
    assert "GATED ACCESS DENIED: meta-llama/Llama-3.1-8B-Instruct" in text and "FALLBACK IN USE" in text
    assert "tok" not in text.replace("token", "")                           # the token value is never logged
    with pytest.raises(A.GatedAccessDenied):
        A.resolve_model("meta-llama/Llama-3.1-8B-Instruct", [], None, tmp_path / "x", log=logs.append, downloader=dl,
                        validator=ok)
    # cached snapshot: no second download
    n = len(calls)
    A.resolve_model("unsloth/Llama-3.1-8B-Instruct", [], None, tmp_path, log=logs.append, downloader=dl, validator=ok)
    assert len(calls) == n


def test_access_non_access_errors_propagate(tmp_path):
    def dl(mid, dest, token):
        raise ConnectionError("network unreachable")
    with pytest.raises(ConnectionError):
        A.resolve_model("org/model", ["other/model"], None, tmp_path, log=lambda *a: None, downloader=dl,
                        validator=lambda d: None)


def test_scrub_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    A.scrub_token()
    import os
    assert "HF_TOKEN" not in os.environ


# ---------------------------------------------------------------- metrics
def test_bootstrap_items_equals_grid_bootstrap_on_full_grid():
    rng = np.random.default_rng(1)
    P, Q, B = 3, 8, 200
    lfs, orr, lq = (rng.random((P, Q)) for _ in range(3))
    idx = make_resamples(Q, B, seed=0)
    counts = np.zeros((B, Q))
    for b in range(B):
        counts[b] = np.bincount(idx[b], minlength=Q)
    h_grid, *_ = bootstrap_lss(lfs, orr, lq, idx)
    qpos = np.tile(np.arange(Q), P)
    h_items, *_ = bootstrap_items(lfs.ravel(), orr.ravel(), lq.ravel(), qpos, counts)
    assert np.allclose(h_grid, h_items)
    c = question_counts(40, 50, seed=0)
    assert c.shape == (50, 40) and (c.sum(1) == 40).all()


def test_kendall_and_kappa():
    assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1.0 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
    assert weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert weighted_kappa([0, 0, 2, 2], [2, 2, 0, 0]) < 0


# ---------------------------------------------------------------- hooks
def test_random_direction_is_unit_deterministic_and_seeded():
    from clas_steer.collect import LangStats
    g = torch.Generator().manual_seed(0)
    st = LangStats(["en", "fr", "de"], torch.randn(3, 4, 16, generator=g), torch.ones(3), torch.randn(5, 4, 16, generator=g), {}, {},
                   {"median": [1.0, 2.0, 3.0, 4.0], "mean": [1.0] * 4, "p90": [1.0] * 4})
    a = build_vector(st, SteerConfig(layers=[2], mode="random", seed=42), 2, "fr", "de")
    b = build_vector(st, SteerConfig(layers=[2], mode="random", seed=42), 2, "fr", "de")
    c = build_vector(st, SteerConfig(layers=[2], mode="random", seed=123), 2, "fr", "de")
    assert torch.allclose(a, b) and not torch.allclose(a, c) and a.norm() == pytest.approx(1.0, abs=1e-5)
    assert st.layer_norm(2) == 3.0
    assert SteerConfig(layers=[2], mode="random", seed=7).tag() == "dm_L2_a5_rand7"


def test_collect_stats_records_norms_and_combo_scope():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from clas_steer.collect import collect_stats
    from clas_steer.decision import Arm as DArm, DecisionController, generate_decision
    from clas_steer.steer import SteeringController
    from test_decision import FakeTok, ITEMS
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                                     num_key_value_heads=2, vocab_size=120, max_position_embeddings=256)).eval()
    m.generation_config.eos_token_id = None
    tok = FakeTok()

    class Tok2(FakeTok):
        def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, truncation=False, max_length=None):
            enc = super().__call__(texts)
            return enc
    sents = {c: [f"{c} sentence number {i}" for i in range(6)] for c in ("en", "fr", "de")}
    st = collect_stats(m, Tok2(), sents, probe_layers=[1], n_sent=6, max_len=32, batch_size=3, log=lambda *a: None)
    assert len(st.norm_stats["median"]) == 4 and all(x > 0 for x in st.norm_stats["median"])
    steer = SteeringController(st, SteerConfig(layers=[1], alpha=2.0))
    dec = DecisionController(st, DArm(name="h", family="h", alpha=0.0, heads=True, beta=0.0, layer=1), 1, [(2, 0), (3, 1)])
    combo = C.Combo(steer, dec).attach(m)
    trace = []
    try:
        generate_decision(m, tok, ITEMS, combo, DArm(name="x", family="x", alpha=2.0, gate=True, tau=0.05, layer=1),
                          max_new_tokens=3, batch_size=4, trace=trace)
    finally:
        combo.detach()
    assert combo.calls["delta"] > 0 and combo.calls["q"] > 0 and trace
    combo.scope = "none"
    assert steer.scope == "none" and dec.scope == "none"


def test_report_tables_on_synthetic_scores(tmp_path):
    import json
    pf = C.load_pairs()
    plan = C.item_plan(pf["selection"], (0, 30))
    universe = list(range(30))
    qpos = {q: i for i, q in enumerate(universe)}
    counts = question_counts(30, 200, seed=0)
    base = C.dm_arm("dm_l9_r0.5", 9, ratio=0.5, alpha=5.0, role="grid", family="grid")
    arms = [C.C3Arm("none", "none"), base] + C.build_select_B(SEL, base)[:2] + C.build_select_B(SEL, base)[5:8]
    rng = np.random.default_rng(0)
    for jk, shift in (("proxy", 0.0), ("qwen3", 0.05)):
        d = tmp_path / "scores" / jk
        d.mkdir(parents=True)
        for k, a in enumerate(arms):
            p_lfs = 0.0 if a.name == "none" else min(0.9, 0.3 + 0.1 * k)
            items = [{"track": tr, "src": s, "tgt": t, "qidx": q, "lfs": float(rng.random() < p_lfs),
                      "or": 1.0, "lq": 0.5 + shift, "or_raw": 2, "lq_raw": int(rng.integers(0, 3))} for tr, s, t, q in plan]
            (d / f"{a.name}.json").write_text(json.dumps({"items": items}))
    rows, boots, items_by = C.arm_rows(arms, tmp_path / "scores" / "proxy", tmp_path / "gens", counts, qpos, base.name)
    assert len(rows) == len(arms) and all(r["n_items"] == 360 for r in rows)
    r0 = next(r for r in rows if r["arm"] == "none")
    assert r0["lss"] == 0.0 and r0["delta_vs_base"] < 0 and r0["ci_excludes_0"]
    assert all(r["lss_t1"] != "" and r["lss_t3"] != "" for r in rows)
    fam = C.family_table(rows, boots, base.name)
    rd = next(f for f in fam if f["family"] == "rand_dir")
    assert rd["n_seeds"] == 3 and rd["note"] == "control"
    assert {f["family"] for f in fam} == {"gate_m1", "gate_m1.5", "rand_dir"}   # multipliers are separate rows
    ag = C.judge_agreement(arms, tmp_path / "scores", ["proxy", "qwen3"])
    assert ag and ag[0]["n_arms"] == len(arms) and ag[0]["or_exact_agree"] == 1.0
    assert len(C.per_target(items_by)) == len(arms) * len({t for _, _, t in pf["selection"]})
    C.write_csv(tmp_path / "x.csv", rows)
    assert (tmp_path / "x.csv").read_text().startswith("model_used,fallback,arm,")


def test_unsupported_model_moves_to_next_fallback(tmp_path):
    logs = []

    def dl(mid, dest, token):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}")
        (dest / "model-00001.safetensors").write_text("w")

    def val(dest):
        if "tiny-aya" in str(dest):
            raise ValueError("model type cohere2 not recognised")
    acc = A.resolve_model("CohereLabs/tiny-aya-global", ["Qwen/Qwen2.5-3B-Instruct"], None, tmp_path, log=logs.append,
                          downloader=dl, validator=val)
    assert acc.fallback and acc.used == "Qwen/Qwen2.5-3B-Instruct" and acc.reason.startswith("unsupported")
    assert any("MODEL UNSUPPORTED: CohereLabs/tiny-aya-global" in m for m in logs)
    # a model that failed its real load in the smoke gate is skipped on the retry
    with pytest.raises(A.GatedAccessDenied):
        A.resolve_model("CohereLabs/tiny-aya-global", ["Qwen/Qwen2.5-3B-Instruct"], None, tmp_path, log=logs.append,
                        downloader=dl, validator=val, skip={"Qwen/Qwen2.5-3B-Instruct"})


def test_mirror_policy_off_by_default():
    s1 = SEL["sessions"][1]
    assert A.candidates(s1, env={}) == []
    assert A.candidates(s1, env={"ALLOW_LLAMA_MIRROR": "1"}) == ["unsloth/Llama-3.1-8B-Instruct"]
    assert A.candidates(SEL["sessions"][2], env={}) == ["Qwen/Qwen2.5-3B-Instruct"]
    for k in (1, 2, 5):
        assert A.candidates(REP["sessions"][k], env={}) == []
    km = (ROOT / "kaggle-run.yml").read_text()
    assert "ALLOW_LLAMA_MIRROR=1" not in km.split("run:")[1]


def test_rows_carry_model_used_and_fallback(tmp_path):
    import json
    plan = C.item_plan(C.load_pairs()["selection"], (0, 30))
    counts = question_counts(30, 50, seed=0)
    d = tmp_path / "s"
    d.mkdir()
    a = C.C3Arm("none", "none")
    items = [{"track": tr, "src": s_, "tgt": t, "qidx": q, "lfs": 0.0, "or": 1.0, "lq": 1.0} for tr, s_, t, q in plan]
    (d / "none.json").write_text(json.dumps({"items": items}))
    meta = {"model_used": "Qwen/Qwen2.5-3B-Instruct", "fallback": True}
    rows, _, by = C.arm_rows([a], d, tmp_path, counts, {q: q for q in range(30)}, meta=meta)
    assert rows[0]["model_used"] == "Qwen/Qwen2.5-3B-Instruct" and rows[0]["fallback"] is True
    assert all(r["fallback"] is True for r in C.per_target(by, meta))
