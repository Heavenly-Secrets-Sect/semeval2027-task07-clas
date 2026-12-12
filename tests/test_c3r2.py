"""c3-r2 release checks: committed pins, report arms, plan estimate, judge smoke on UNSTEERED outputs, LQ CoT budget,
exact environment pins, manifest. Stubs and config files only (milliseconds, no downloads)."""
import inspect
import re
from pathlib import Path

import pytest
import torch
import yaml

from clas_steer import c3_stage as C
from clas_steer import judge as J

ROOT = Path(__file__).resolve().parents[1]
REP = yaml.safe_load((ROOT / "configs" / "c3_report.yaml").read_text())
GRID = yaml.safe_load((ROOT / "configs" / "c3_grid.yaml").read_text())
GATE1 = {"gate_mult": 1.0, "orth": False, "heads": False, "cgate": False}


def test_committed_pins_are_the_pin_writer_output():
    want = {"llama": (6, 0.375, 8), "aya": (7, 0.5, 8), "qwen": (8, 0.375, 8), "mistral": (6, 0.5, 3)}
    for k, (l, r, lape) in want.items():
        p = REP["pins"][k]
        C.check_pins(p, k)
        assert (p["layer"], p["ratio"], p["lape_rate"], p["proposed"]) == (l, r, lape, GATE1)


def test_report_arms_and_smoke_point_per_session():
    full = ["none", "prompt_ref", "dm_best", "lape_best", "proposed", "rand_dir_s42", "vs_rest"]
    for k, s in REP["sessions"].items():
        pin = REP["pins"][s["pins"]]
        arms = C.build_report(REP, pin, 32, only=s.get("only_arms"))
        assert [a.name for a in arms] == (["none", "dm_best", "proposed"] if k == 5 else full)
        dm = next(a for a in arms if a.name == "dm_best")
        pr = next(a for a in arms if a.name == "proposed")
        assert dm.layer == pr.layer == pin["layer"] and dm.ratio == pr.ratio == pin["ratio"]
        assert pr.gate and not dm.gate and pr.orth_k == 0
        assert C.smoke_point(REP, s, "report", pin, 32) == (pin["layer"], pin["ratio"])
        assert s["fallbacks"] == []                                   # no fallback model ever stands in (exit 7)


def test_plan_estimate_fits_the_session_cap():
    # budget_hours 11.5 -> HARD_STOP 10.25 h; planned work (setup + generation + primary judge) <= 8.5 h
    for k, s in REP["sessions"].items():
        n_arms = len(C.build_report(REP, REP["pins"][s["pins"]], 32, only=s.get("only_arms")))
        e = C.report_estimate(REP, n_arms, 810)
        assert e["planned_h"] <= 8.5 and e["total_h"] <= 10.25, (k, e)
    p = C.build_priors(REP, 384)
    assert p["gen_hf_384"] == pytest.approx(0.48 * 4 * 1.15)
    assert C.build_priors(REP, 96)["gen_hf_96"] == pytest.approx(0.48)       # long factor only beyond 128 tokens


# ---------------------------------------------------------------- explanation judge: LQ budget + smoke on plain outputs
class _Tok:
    pad_token_id = 0
    padding_side = "left"

    def encode(self, s, add_special_tokens=False):
        return [ord(s[-1])]

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "P:" + msgs[1]["content"]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        class E(dict):
            def to(self, d):
                return self
        ids = torch.tensor([[i] for i in range(len(texts))])
        return E(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, skip_special_tokens=True):
        return self.out[int(ids[0])]


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.max_new = []

    def generate(self, input_ids, attention_mask=None, max_new_tokens=None, **kw):
        self.max_new.append(max_new_tokens)
        return torch.cat([input_ids, input_ids], 1)

    def forward(self, input_ids=None, attention_mask=None):
        lg = torch.full((input_ids.shape[0], 1, 128), -20.0)
        lg[:, 0, ord("x")] = 20.0                                       # forced reads have no digit mass -> missing
        return type("O", (), {"logits": lg})()


def test_cot_lq_gets_1024_tokens_or_keeps_512():
    tok, m = _Tok(), _Model()
    tok.out = {0: "ok. Rating: [[2]]"}
    items = [{"src_name": "English", "tgt_name": "German", "question": "q", "response": "r"}]
    j = C.make_judge(m, tok, GRID["judges"]["qwen3_cot"])
    j.score(items, "or")
    j.score(items, "lq")
    assert m.max_new == [512, 1024]
    assert J.Judge(m, tok, mode="cot", cot_tokens=300, cot_tokens_lq=None).tokens_for("lq") == 300
    assert GRID["judges"]["qwen3_cot"]["cot_tokens_lq"] == 1024


def test_judge_smoke_decides_on_unsteered_outputs():
    """c3-r1b s7: the smoke judged only the degenerate steered batch (short explanations, natural parse 8/8) and
    passed, while natural LQ parses on normal answers were 33-65%. The gate now runs on UNSTEERED outputs."""
    cot = {"mode": "cot", "min_parse_rate": 0.9}
    plain_pc = {"parse_rate": 0.5, "rated_rate": 1.0, "forced": 4, "missing": 0, "n": 8, "mean_digit_mass": None}
    steer_pc = {"parse_rate": 0.0, "rated_rate": 1.0, "forced": 8, "missing": 0, "n": 8, "mean_digit_mass": None}
    assert "natural parse rate" in C.judge_smoke_error(cot, "unsteered", plain_pc)
    assert C.judge_smoke_error(cot, "steered", steer_pc) is None             # forced reads allowed on degenerate text
    assert "rated rate" in C.judge_smoke_error(cot, "steered", dict(steer_pc, rated_rate=0.5))
    logit = {"mode": "logit"}
    assert C.judge_smoke_error(logit, "unsteered", {"rated_rate": 1.0, "mean_digit_mass": 0.98}) is None
    assert "mass" in C.judge_smoke_error(logit, "steered", {"rated_rate": 1.0, "mean_digit_mass": 0.2})
    items = [{"src": "en", "tgt": "fr", "question": "q"}] * 2
    sets = C.judge_smoke_sets(items, ["plain a", "plain b"], ["steer a", "steer b"])
    assert list(sets) == ["unsteered", "steered"] and sets["unsteered"][0]["response"] == "plain a"
    src = inspect.getsource(C.smoke_gate)
    assert "judge_smoke_sets(big_s[:8], plain_big, big_out[:8])" in src
    assert re.search(r"plain_big = generate\(model, tok, big_s\[:8\], None, max_new_tokens=T", src)


def test_smoke_runs_every_report_arm():
    src = inspect.getsource(C.smoke_gate) + inspect.getsource(C._run_body)
    assert 'cfg["_smoke_arms"] = lambda nl: build_report(cfg, pin, nl, only=sess.get("only_arms"))' in src
    assert "for a in smoke_arms:" in src and "max_new_tokens=T, batch_size=8" in src


# ---------------------------------------------------------------- environment + manifest
def test_requirements_exactly_pinned_to_c3r1b():
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", line)
            assert m, f"unpinned requirement: {line}"
            pins[m.group(1)] = m.group(2)
    assert pins["transformers"] == "4.57.6" and pins["huggingface_hub"] == "0.36.2" and pins["numpy"] == "2.1.3"
    sh = (ROOT / "run_kaggle.sh").read_text()
    assert "pip install -q fasttext==0.9.3" in sh and " -U" not in sh and "--upgrade" not in sh


def test_manifest_is_current_round():
    """c3-r2 was released from d59fbaa; the manifest now holds the next round (ff-r1, tests/test_ff.py)."""
    m = yaml.safe_load((ROOT / "kaggle-run.yml").read_text())
    assert m["run"] in ("STAGE=c3_report bash run_kaggle.sh {session}", "STAGE=ff_smoke bash run_kaggle.sh {session}")
    assert m["budget_hours"] == 11.5 and m["secrets"] == ["HF_TOKEN"] and m["accelerator"] == "gpu"
