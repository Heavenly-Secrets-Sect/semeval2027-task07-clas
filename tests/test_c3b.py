"""c3-r1b: low-layer grid sessions with gate twins, fixed explanation judge, missing ratings, pin writer.
Stubs and synthetic files only (milliseconds, no downloads)."""
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from clas_steer import c3_stage as C
from clas_steer import judge as J
from clas_steer import pins as P
from clas_steer.metrics import question_counts

ROOT = Path(__file__).resolve().parents[1]
GRID = yaml.safe_load((ROOT / "configs" / "c3_grid.yaml").read_text())
REP = yaml.safe_load((ROOT / "configs" / "c3_report.yaml").read_text())


def test_grid_manifest_and_arms():
    S = GRID["sessions"]
    assert set(S) == set(range(1, 9)) and S[7]["role"] == "agreement" and S[8]["role"] == "select"
    assert GRID["judges"]["qwen3_cot"]["cot_tokens"] == 512
    r1_base = {"meta-llama/Llama-3.1-8B-Instruct": [6, 0.5], "mistralai/Mistral-7B-Instruct-v0.3": [6, 0.5],
               "Qwen/Qwen2.5-7B-Instruct": [8, 0.5]}
    for k in range(1, 7):
        s = S[k]
        assert s["role"] == "grid" and s["anchors"] == [r1_base[s["model"]]]     # c3-r1 base re-run in every session
        arms = C.build_grid_session(GRID, s)
        dm = [a for a in arms if a.kind == "dm" and not a.gate]
        assert all(a.layer >= 2 for a in dm)
        assert {a.ratio for a in dm} >= {0.375}
        twins = [a for a in arms if a.gate]
        assert len(twins) == len(dm) and all(t.gate_floor == 0.1 for t in twins)
        assert len(arms) <= 25                                                # <= ~5 h per session
    a1 = C.build_grid_session(GRID, S[1])
    assert [a.name for a in a1[:3]] == ["none", "dm_l6_r0.5", "gate_m1_l6_r0.5"]
    assert a1[1].role == "anchor" and a1[3].role == "grid" and a1[4].role == "gate_twin"
    # both halves of a model cover layers 2-5 x {0.25, 0.375, 0.5, 0.75} and the intermediate ratios at L6
    pts = {(a.layer, a.ratio) for k in (1, 2) for a in C.build_grid_session(GRID, S[k]) if a.kind == "dm" and not a.gate}
    assert {(l, r) for l in (2, 3, 4, 5) for r in (0.25, 0.375, 0.5, 0.75)} <= pts and {(6, 0.375), (6, 0.75)} <= pts
    km = yaml.safe_load((ROOT / "kaggle-run.yml").read_text())
    assert km["sessions"] == 8 and "STAGE=c3_grid" in km["run"] and km["secrets"] == ["HF_TOKEN"]
    assert km["budget_hours"] == 11.5


def test_edge_floor_and_report_pin_layer():
    g = [C.dm_arm(f"dm_l{l}_r{r}", l, ratio=r) for l in (2, 3) for r in (0.25, 0.5)]
    assert C.edge_flags(C.dm_arm("x", 2, ratio=0.5), g) == ["largest_ratio"]       # layer 2 = floor, not an edge
    pin = {"layer": 4, "layer_frac": None, "ratio": 0.375, "lape_rate": 8, "proposed": {"gate_mult": 1.0, "orth": False}}
    C.check_pins(pin, "llama")
    arms = C.build_report(REP, pin, 32)
    assert next(a for a in arms if a.name == "dm_best").layer == 4
    p = next(a for a in arms if a.name == "proposed")
    assert p.gate and p.ratio == 0.375 and p.layer == 4
    with pytest.raises(C.PinMissing):
        C.check_pins({"ratio": 0.5, "lape_rate": 8, "proposed": {}}, "x")


def test_missing_ratings_are_excluded_not_zero(tmp_path):
    pf = C.load_pairs()
    plan = C.item_plan(pf["selection"], (0, 30))
    qpos = {q: q for q in range(30)}
    counts = question_counts(30, 100, seed=0)
    a = C.dm_arm("dm_l4_r0.5", 4, ratio=0.5, alpha=1.0)
    items = [{"track": tr, "src": s, "tgt": t, "qidx": q, "lfs": 1.0, "or": 1.0, "lq": None if q % 2 else 1.0}
             for tr, s, t, q in plan]
    d = tmp_path / "s"
    d.mkdir()
    (d / f"{a.name}.json").write_text(json.dumps({"items": items}))
    rows, _, _ = C.arm_rows([a], d, tmp_path, counts, qpos)
    assert rows[0]["lq"] == 1.0 and rows[0]["n_missing_rating"] == 180 and rows[0]["n_items"] == 180


def test_twin_table():
    rows = [{"arm": "dm_l4_r0.5", "family": "grid", "lss": 0.8, "layer": 4, "ratio": 0.5},
            {"arm": "gate_m1_l4_r0.5", "family": "gate_twin", "lss": 0.85, "layer": 4, "ratio": 0.5}]
    boots = {"dm_l4_r0.5": np.full(200, 0.8), "gate_m1_l4_r0.5": np.full(200, 0.85) + np.linspace(0, 0.01, 200)}
    t = C.twin_table(rows, boots)
    assert t[0]["base"] == "dm_l4_r0.5" and t[0]["ci_excludes_0"] and t[0]["delta"] == pytest.approx(0.05)


# ---------------------------------------------------------------- fixed explanation judge (stub model)
class _Tok:
    pad_token_id = 0
    padding_side = "left"

    def encode(self, s, add_special_tokens=False):
        return [ord(s[-1])]

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "P:" + msgs[1]["content"][-6:]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        ids = torch.tensor([[len(t)] for t in texts])

        class E(dict):
            def to(self, d):
                return self
        e = E(input_ids=ids, attention_mask=torch.ones_like(ids))
        self.last = list(texts)
        return e

    def decode(self, ids, skip_special_tokens=True):
        return self.out[int(ids[0])]


class _Model(torch.nn.Module):
    """generate -> explanation index; forward -> logits favouring '2' only when the text ends with the forced prefix."""

    def __init__(self, tok, mass_ok=True):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.tok, self.mass_ok = tok, mass_ok

    def generate(self, input_ids, attention_mask=None, **kw):
        n = input_ids.shape[0]
        return torch.cat([input_ids, torch.arange(n)[:, None]], 1)

    def forward(self, input_ids=None, attention_mask=None):
        V = 128
        lg = torch.full((input_ids.shape[0], 1, V), -20.0)
        for j, t in enumerate(self.tok.last):
            if t.endswith(J.FORCED_PREFIX) and self.mass_ok:
                lg[j, 0, ord("2")] = 20.0
            else:
                lg[j, 0, ord("x")] = 20.0
        return type("O", (), {"logits": lg})()


def test_cot_judge_forced_prefix_and_missing():
    tok = _Tok()
    tok.out = {0: "Good answer. Rating: [[1]]", 1: "A very long explanation that never ends", 2: "Fine. Rating: ["}
    items = [{"src_name": "English", "tgt_name": "German", "question": "q", "response": f"r{i}"} for i in range(3)]
    j = J.Judge(_Model(tok), tok, mode="cot", batch_size=8, cot_tokens=512)
    res = j.score(items, "or")
    assert res[0] == (1, 1.0) and res[1][0] == 2 and res[2][0] == 2
    assert [m["src"] for m in j.meta] == ["parsed", "forced", "forced"]
    pc = J.parse_counts(j.meta)
    assert pc["parse_rate"] == pytest.approx(1 / 3) and pc["rated_rate"] == 1.0
    j2 = J.Judge(_Model(tok, mass_ok=False), tok, mode="cot", batch_size=8)
    res2 = j2.score(items, "or")
    assert res2[0] == (1, 1.0) and res2[1] == (None, None)                    # missing stays missing, never 0
    assert J.parse_counts(j2.meta)["missing"] == 2
    assert J.strip_partial_rating("ok. Rating: [") == "ok."


def test_logit_judge_reports_digit_mass():
    tok = _Tok()
    items = [{"src_name": "English", "tgt_name": "German", "question": "q", "response": "r"}]
    j = J.Judge(_Model(tok), tok, mode="logit")
    assert j.score(items, "lq")[0][0] == 2 and j.meta[0]["src"] == "logit" and j.meta[0]["mass"] > 0.99
    j = J.Judge(_Model(tok, mass_ok=False), tok, mode="logit")
    j.score(items, "lq")
    assert J.parse_counts(j.meta)["mean_digit_mass"] < 0.5                    # the smoke gate fails on this


# ---------------------------------------------------------------- pin writer
def _zip(path, summary, results, components=(), baseline=None, twins=(), n_layers=32):
    def tocsv(rows):
        if not rows:
            return ""
        b = io.StringIO()
        w = csv.DictWriter(b, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        return b.getvalue()
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("out/summary.json", json.dumps(summary))
        z.writestr("out/results_proxy.csv", tocsv(results))
        z.writestr("out/norms.json", json.dumps({"n_layers": n_layers}))
        if components:
            z.writestr("out/components_proxy.csv", tocsv(list(components)))
        if twins:
            z.writestr("out/twins_proxy.csv", tocsv(list(twins)))
        if baseline:
            z.writestr("out/baseline.json", json.dumps(baseline))
    return path


def _r(arm, lss, lfs=0.9, or_=0.9):
    return {"arm": arm, "lss": lss, "lfs": lfs, "or": or_}


def _comp(g1, lo1, orth=-0.01):
    return [{"family": "gate_m1", "gain": g1, "ci_lo": lo1}, {"family": "gate_m1.5", "gain": -0.1, "ci_lo": -0.2},
            {"family": "orth_k8", "gain": orth, "ci_lo": -0.02}]


def _r1(tmp, name, model, grid, comp, best_lape="lape_r8", fallback=False):
    return _zip(tmp / name, {"stage": "c3_select", "session": 1, "role": "select", "model_used": model, "fallback": fallback,
                             "status": "DONE"}, [_r(a, v) for a, v in grid], comp, {"arm": "dm_l6_r0.5", "best_lape": {"arm": best_lape}})


def test_pins_end_to_end(tmp_path):
    LL, AYA, MI = "meta-llama/Llama-3.1-8B-Instruct", "CohereLabs/tiny-aya-global", "mistralai/Mistral-7B-Instruct-v0.3"
    g1 = [("dm_l6_r0.25", 0.77), ("dm_l6_r0.5", 0.889), ("dm_l6_r1", 0.28), ("dm_l9_r0.5", 0.72), ("lape_r8", 0.72)]
    z = [_r1(tmp_path, "l1.zip", LL, g1, _comp(0.025, 0.009)),
         _r1(tmp_path, "a1.zip", AYA, [("dm_l9_r0.25", 0.7), ("dm_l9_r0.5", 0.75), ("dm_l9_r1", 0.5), ("dm_l6_r0.5", 0.6),
                                        ("dm_l12_r0.5", 0.6)], _comp(0.004, -0.01), best_lape="lape_r1"),
         _r1(tmp_path, "q3b.zip", "Qwen/Qwen2.5-3B-Instruct", g1, _comp(0.5, 0.4), fallback=True),   # ignored
         _zip(tmp_path / "l1b.zip", {"stage": "c3_grid", "session": 1, "role": "grid", "model_used": LL, "status": "DONE"},
              [_r("dm_l6_r0.5", 0.885), _r("dm_l4_r0.25", 0.8), _r("dm_l4_r0.375", 0.91), _r("dm_l4_r0.5", 0.9),
               _r("dm_l3_r0.375", 0.85), _r("gate_m1_l4_r0.375", 0.93)],
              twins=[{"twin": "gate_m1_l4_r0.375", "base": "dm_l4_r0.375", "delta": 0.02, "d_lo": 0.001, "d_hi": 0.04}]),
         _zip(tmp_path / "m1b.zip", {"stage": "c3_grid", "session": 3, "role": "grid", "model_used": MI, "status": "DONE"},
              [_r("dm_l6_r0.5", 0.70)]),
         _r1(tmp_path, "m1.zip", MI, [("dm_l6_r0.5", 0.75), ("dm_l9_r0.5", 0.6)], _comp(0.0, -0.1))]
    res = P.build_pins(z)
    assert res["pins"]["llama"] == {"layer": 4, "ratio": 0.375, "lape_rate": 8, "proposed": res["proposed"]}
    assert res["provenance"]["llama"]["gate_twin_at_base"]["delta"] == 0.02
    assert res["proposed"] == {"gate_mult": 1.0, "orth": False, "heads": False, "cgate": False}
    assert "aya" in res["pins"] and res["pins"]["aya"]["layer"] == 9
    assert "moved" in res["errors"]["mistral"]                               # anchor 0.75 -> 0.70: refused
    assert any(i["fallback"] for i in res["ignored"])
    # write into a copy of the report config, then the stage-level pin check accepts llama and still refuses mistral
    cfgp = tmp_path / "c3_report.yaml"
    cfgp.write_text((ROOT / "configs" / "c3_report.yaml").read_text())
    P.write_yaml(cfgp, res["pins"])
    pins = yaml.safe_load(cfgp.read_text())["pins"]
    C.check_pins(pins["llama"], "llama")
    assert C.build_report(REP, pins["llama"], 32)[2].layer == 4
    with pytest.raises(C.PinMissing):
        C.check_pins(pins["mistral"], "mistral")


def test_pins_refuse_edge_and_missing_aya(tmp_path):
    LL = "meta-llama/Llama-3.1-8B-Instruct"
    z = [_r1(tmp_path, "l1.zip", LL, [("dm_l6_r0.5", 0.889), ("dm_l9_r0.5", 0.7), ("dm_l6_r1", 0.3)], _comp(0.025, 0.009))]
    res = P.build_pins(z)
    assert "lowest_layer" in res["errors"]["llama"] and "smallest_ratio_at_layer" in res["errors"]["llama"]
    assert res["proposed"] is None and "aya" in res["proposed_reasons"]["error"]
    assert P.main([str(p) for p in z]) == 1


# ---------------------------------------------------------------- checker round (2026-12-04)
def test_output_sanity_and_finite_watch():
    assert C.is_empty_output("") and C.is_empty_output(" ... 123 �") and not C.is_empty_output("la la la la")
    ok, info = C.output_sanity(["Hallo Welt", "", "!!!", "ja ja ja"], True)
    assert ok and info["empty_rate"] == 0.5                                   # collapse text is a result, not a failure
    ok, info = C.output_sanity(["", "", "x"], True)
    assert not ok and "empty" in info["reason"]
    ok, info = C.output_sanity(["fine"], False)
    assert not ok and "non-finite" in info["reason"]

    class Inf(torch.nn.Module):
        def forward(self, x):
            return x * float("inf")

    m = torch.nn.Module()
    m.model = torch.nn.Module()
    m.model.layers = torch.nn.ModuleList([torch.nn.Identity(), Inf(), torch.nn.Identity()])
    w = C.FiniteWatch(m, [1])
    x = torch.ones(1, 2)
    for l in m.model.layers:
        x = l(x)
    assert not w.finite
    w.close()
    assert not m.model.layers[1]._forward_hooks


def test_smoke_point_is_lowest_layer_highest_ratio():
    S = GRID["sessions"]
    assert C.smoke_point(GRID, S[1], "grid", None, 32) == (2, 0.75)
    assert C.smoke_point(GRID, S[6], "grid", None, 28) == (4, 0.75)
    SEL = yaml.safe_load((ROOT / "configs" / "c3_select.yaml").read_text())
    assert C.smoke_point(SEL, SEL["sessions"][1], "select", None, 32) == (6, 2.0)
    assert C.smoke_point(GRID, S[7], "agreement", None, 28) == (10, 2.0)
    pin = {"layer": 4, "ratio": 0.5, "lape_rate": 8, "proposed": {"gate_mult": 1.5}}
    assert C.smoke_point(REP, REP["sessions"][1], "report", pin, 32) == (4, 0.75)


def test_pins_clear_errored_and_latest_done_selection(tmp_path):
    LL, AYA = "meta-llama/Llama-3.1-8B-Instruct", "CohereLabs/tiny-aya-global"
    cfgp = tmp_path / "c3_report.yaml"
    txt = (ROOT / "configs" / "c3_report.yaml").read_text()
    txt = txt.replace("  llama:   {layer_frac: null", '  llama:   {"layer": 6, "ratio": 0.5, "lape_rate": 8, "proposed": {}, "x": null')
    cfgp.write_text(txt)
    P.write_yaml(cfgp, {}, clear={"llama"})
    assert yaml.safe_load(cfgp.read_text())["pins"]["llama"]["layer"] is None   # an old pin never survives a failure
    # two aya selections: the older one DONE with a passing gate, a newer FAILED one -> the DONE one is used
    import time as _t
    good = _r1(tmp_path, "a_old.zip", AYA, [("dm_l9_r0.5", 0.7), ("dm_l6_r0.5", 0.6), ("dm_l12_r0.5", 0.6),
                                             ("dm_l9_r0.25", 0.5), ("dm_l9_r1", 0.4)], _comp(0.03, 0.01))
    _t.sleep(2.1)
    bad = _zip(tmp_path / "a_new.zip", {"stage": "c3_select", "session": 2, "role": "select", "model_used": AYA,
                                         "status": "INCOMPLETE"}, [_r("dm_l9_r0.5", 0.1)], _comp(-0.5, -0.6),
               {"arm": "dm_l9_r0.5", "best_lape": {"arm": "lape_r1"}})
    ll = _r1(tmp_path, "l.zip", LL, [("dm_l6_r0.5", 0.889), ("dm_l9_r0.5", 0.7), ("dm_l6_r0.25", 0.7), ("dm_l6_r1", 0.3),
                                      ("dm_l2_r0.5", 0.5)], _comp(0.025, 0.009))
    res = P.build_pins([bad, good, ll])
    assert res["proposed"]["gate_mult"] == 1.0 and res["provenance"]["aya"]["lss_proxy_q0_29"] == 0.7


def test_token_type_ids_never_reach_the_model():
    """tiny-aya-global (Cohere2) tokenizers return token_type_ids; c3-r1-s2 died on them in generate()."""
    from clas_steer import model as M

    class TT:
        pad_token_id, eos_token, pad_token, padding_side = 0, "e", "p", "left"

        def __call__(self, texts, **kw):
            from transformers import BatchEncoding
            ids = torch.ones(len(texts), 3, dtype=torch.long)
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                                  "token_type_ids": torch.zeros_like(ids)})

        def apply_chat_template(self, msgs, **kw):
            return msgs[-1]["content"]

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

        def encode(self, s, add_special_tokens=False):
            return [ord(s[-1])]

    seen = []

    class Gen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def generate(self, **kw):
            seen.append(set(kw))
            return torch.cat([kw["input_ids"], kw["input_ids"][:, :1]], 1)

        def forward(self, **kw):
            seen.append(set(kw))
            return type("O", (), {"logits": torch.zeros(kw["input_ids"].shape[0], 3, 64)})()

    tok, m = TT(), Gen()
    assert "token_type_ids" not in M.encode(tok, ["a", "b"], return_tensors="pt")
    M.generate(m, tok, [{"prompt": "a"}, {"prompt": "b"}], max_new_tokens=1)
    j = J.Judge(m, tok, mode="logit")
    j.score([{"src_name": "English", "tgt_name": "German", "question": "q", "response": "r"}], "or")
    assert seen and all("token_type_ids" not in k for k in seen)
    import re as _re
    for f in (ROOT / "src" / "clas_steer").glob("*.py"):                      # no raw tokenizer encode left anywhere
        src = f.read_text()
        assert not _re.search(r"(?<![\w.])tok\(|self\.tok\(", src.replace("def encode(tok", "")) or f.name == "model.py", f.name


def test_aya_select_session_design():
    s = GRID["sessions"][8]
    assert s["model"] == "CohereLabs/tiny-aya-global" and s["fallbacks"] == [] and s["role"] == "select"
    cfg = dict(GRID, **{k: s[k] for k in ("grid", "lape", "components")})
    A_ = C.build_select_A(cfg, 36)
    grid = [a for a in A_ if a.role == "grid"]
    assert len(grid) == 36 and min(a.layer for a in grid) == 2
    assert {a.name for a in A_ if a.kind == "lape"} == {"lape_r1", "lape_r3", "lape_r5", "lape_r8"}
    B = C.build_select_B(cfg, C.resolve_alpha(grid[0], [1.0] * 36))
    assert [b.name for b in B] == ["gate_m1", "gate_m1.5", "orth_k8", "gate_orth_m1", "vs_rest", "rand_dir_s42",
                                   "rand_dir_s123", "rand_dir_s2024"]
    assert C.smoke_point(cfg, s, "select", None, 36) == (2, 1.0)
