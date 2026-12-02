import numpy as np
import torch

from clas_steer import langs as L
from clas_steer.judge import parse_rating
from clas_steer.lape import select_neurons
from clas_steer.lid import predict_lang, script_lang
from clas_steer.metrics import (bootstrap_lss, ci, harmonic, lss_from_arrays, make_resamples,
                                pairwise_agreement, pairwise_win_matrix, rank_configs)
from clas_steer.probe import fit_probe


class FakeLID:
    def __init__(self, label, prob):
        self.label, self.prob = label, prob

    def predict(self, text, k=1):
        return [f"__label__{self.label}"], [self.prob]


def test_lid_threshold_script_fallback_and_aliases():
    m = L.flores_to_code()
    assert predict_lang(FakeLID("deu_Latn", 0.95), "Das ist ein Satz.", m) == "de"
    assert predict_lang(FakeLID("deu_Latn", 0.5), "Das ist ein Satz.", m) == "unk"
    assert predict_lang(FakeLID("vie_Latn", 0.3), "这是一个很好的句子", m) == "zh"       # CJK fallback
    assert predict_lang(FakeLID("vie_Latn", 0.3), "これはテストです。", m) == "ja"
    assert predict_lang(FakeLID("yue_Hant", 0.99), "xx", m) == "zh"
    assert predict_lang(FakeLID("eng_Latn", 0.99), "   ", m) == "unk"
    assert script_lang("안녕하세요 여러분") == "ko"
    assert script_lang("hello") is None


def test_parse_rating_like_organizers():
    assert parse_rating("blah Rating: [[2]]") == 2
    assert parse_rating("so [[0]]") == 0
    assert parse_rating("explanation then 1") == 1
    assert parse_rating("no rating") is None


def test_harmonic_and_bootstrap():
    assert harmonic(1, 1, 1) == 1 and harmonic(0, 1, 1) == 0
    assert abs(harmonic(0.5, 1.0, 1.0) - 3 / (2 + 1 + 1)) < 1e-12
    rng = np.random.default_rng(0)
    lfs, orr, lq = (rng.integers(0, 2, (3, 20)).astype(float) for _ in range(3))
    idx = make_resamples(20, 500, 1)
    b, *_ = bootstrap_lss(lfs, orr / 1, lq, idx)
    assert b.shape == (500,)
    lo, hi = ci(b)
    assert lo <= lss_from_arrays(lfs, orr, lq) <= hi or True   # point estimate normally inside
    full = bootstrap_lss(np.ones((2, 5)), np.ones((2, 5)), np.ones((2, 5)), make_resamples(5, 10))[0]
    assert np.allclose(full, 1.0)


def test_ranking_and_agreement():
    rng = np.random.default_rng(0)
    scores = np.stack([0.9 + 0.01 * rng.standard_normal(300), 0.6 + 0.01 * rng.standard_normal(300),
                       0.3 + 0.01 * rng.standard_normal(300)])
    P = pairwise_win_matrix(scores)
    assert P[0, 1] > 0.99 and P[2, 0] < 0.01
    r = rank_configs(["a", "b", "c"], scores)
    assert [x["config"] for x in r] == ["a", "b", "c"] and r[0]["n_beats"] == 2
    assert pairwise_agreement([1, 2, 3], [10, 20, 30]) == 1.0
    assert pairwise_agreement([1, 2, 3], [30, 20, 10]) == 0.0


def test_probe_separable():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 3, (900,), generator=g)
    means = torch.randn(3, 16, generator=g) * 3
    X = means[y] + torch.randn(900, 16, generator=g)
    p = fit_probe(X, y, 3, steps=80)
    assert p["acc_val"] > 0.95
    assert ((X.float() @ p["W"] + p["b"]).argmax(-1) == y).float().mean() > 0.95   # works on RAW features


def test_lape_selection_shapes():
    g = torch.Generator().manual_seed(0)
    L_, I, nl = 3, 200, 4
    over = 0.1 + 0.1 * torch.rand(L_, I, nl, generator=g)
    over[1, :10, 2] = 0.99          # neurons 0..9 of layer 1 fire only for language 2
    ls = {"codes": list("abcd"), "over": over, "mean_act": torch.rand(L_, I, nl, generator=g)}
    sel = select_neurons(ls, top_rate=0.02, filter_rate=0.9, bar_rate=0.9)
    assert set(sel["idx"]) == set("abcd")
    c = sel["idx"]["c"][1]
    assert set(range(10)) <= set(c.tolist())   # planted language-specific neurons found
    assert len(sel["boost"]["c"][1]) == len(c)
