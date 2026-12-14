"""Final-fit (ff-r1) tests: the submission package, its tooling and the ff_smoke helpers. CPU, seconds, no download.
Run by path on Kaggle: python -m pytest -q tests/test_ff.py"""
import json
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "submission"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PKG))

from clas_submit import languages as PL  # noqa: E402
from clas_submit import steering as S  # noqa: E402
from clas_steer import ff_pack, ff_stage, hf_store, org_scorer  # noqa: E402
from clas_steer.collect import LangStats  # noqa: E402
from clas_steer.steer import SteerConfig, SteeringController  # noqa: E402

D, NL, LAYER = 32, 4, 2


def tiny_vectors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"codes": list(PL.TRACK_LANGS), "meta": {}, "lang_mean": torch.randn(20, D, generator=g),
            "probe_W": torch.randn(D, 20, generator=g), "probe_b": torch.randn(20, generator=g),
            "median_norms": torch.linspace(1, 4, NL)}


def tiny_cfg(tmp=None, method="diffmean", bonus=None):
    return {"_dir": str(tmp or PKG), "generation": {"max_new_tokens": 4, "do_sample": False, "batch_size": 8, "dtype": "fp32"},
            "models": {"tiny": {"hf_id": "test/tiny-test", "match": ["tiny-test"], "vectors": "vectors/tiny.safetensors",
                                "layer": LAYER, "ratio": 0.5, "median_norm": 2.0, "alpha": 1.7, "method": method,
                                "gate": {"mult": 1.0, "floor": 0.1, "power": 1.0, "temp": 1.0},
                                "tracks": {"t1": {}, "t2": {"method": "gate"}}, "bonus": bonus or {"enabled": False}}}}


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    c = LlamaConfig(hidden_size=D, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=4,
                    num_key_value_heads=2, vocab_size=128, max_position_embeddings=128)
    return LlamaForCausalLM(c).eval()


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"[PAD]": 0, "[UNK]": 1, "<s>": 2, "</s>": 3}
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz?.,0123456789"):
        vocab[ch] = 4 + i
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", bos_token="<s>", eos_token="</s>")
    tok.chat_template = ("{% for m in messages %}<s>{{ m['content'] }}</s>{% endfor %}"
                         "{% if add_generation_prompt %}<s>{% endif %}")
    return tok


def research_stats(vec):
    lm = torch.zeros(20, NL, D)
    lm[:, LAYER] = vec["lang_mean"]
    return LangStats(list(PL.TRACK_LANGS), lm, torch.ones(20), torch.zeros(1, NL, D),
                     {LAYER: {"W": vec["probe_W"], "b": vec["probe_b"], "acc_val": 1.0}}, {})


# ------------------------------------------------------------------------------------------------ package
def test_track_pairs_match_organisers():
    assert len(PL.pairs("t1")) == 90 and len(PL.pairs("t2")) == 100 and len(PL.pairs("bonus")) == 100
    for g in ("ja", "ru", "de"):
        prs = PL.pairs("t3", g)
        assert len(prs) == 19 and all(t == g and s != g for s, t in prs)
    assert ("en", "en") in PL.pairs("bonus") and "no" in PL.LOW and len(PL.TRACK_LANGS) == 20


@pytest.mark.parametrize("method", ["diffmean", "gate"])
def test_package_hook_equals_research_hook(method):
    """The shipped hook must reproduce clas_steer.steer exactly (the code that produced every c3 result)."""
    model, vec = tiny_model(), tiny_vectors()
    st = S.Steerer(tiny_cfg(), "tiny", vec, "t1", method)
    ids = torch.randint(4, 40, (3, 7))
    pairs = [("en", "ja"), ("zh", "sw"), ("de", "no")]
    with torch.no_grad():
        plain = model(input_ids=ids).logits
        with st.steer(model, pairs):
            a = model(input_ids=ids).logits
        ctl = SteeringController(research_stats(vec), SteerConfig(layers=[LAYER], alpha=1.7, gate=method == "gate",
                                                                   gate_floor=0.1))
        ctl.set_batch([{"src": s, "tgt": t} for s, t in pairs])
        ctl.attach(model)
        try:
            b = model(input_ids=ids).logits
        finally:
            ctl.detach()
        after = model(input_ids=ids).logits
    assert torch.equal(a, b)
    assert (a - plain).abs().max() > 1e-4
    assert torch.equal(after, plain)              # hooks removed


def test_directions_unknown_source_and_same_language():
    vec = tiny_vectors()
    st = S.Steerer(tiny_cfg(), "tiny", vec, "t1")
    mu, i = vec["lang_mean"], PL.TRACK_LANGS.index("th")
    ref = mu[i] - torch.cat([mu[:i], mu[i + 1:]]).mean(0)
    assert torch.allclose(st.direction(None, "th"), ref / ref.norm(), atol=1e-6)
    assert torch.count_nonzero(st.direction("en", "en")) == 0
    with pytest.raises(KeyError):
        st.direction("en", "xx")


def test_track_override_and_method_switch():
    cfg = tiny_cfg()
    assert S.resolve(cfg, "tiny", "t1")["method"] == "diffmean"
    assert S.resolve(cfg, "tiny", "t2")["method"] == "gate"           # per-track override
    assert S.resolve(cfg, "tiny", "t2", "diffmean")["method"] == "diffmean"
    with pytest.raises(ValueError):
        S.resolve(cfg, "tiny", "t1", "lape")
    assert S.model_key(cfg, "/kaggle/temp/models/test__tiny-test") == "tiny"
    with pytest.raises(KeyError):
        S.model_key(cfg, "other/model")


def test_bonus_adds_refusal_direction():
    model, vec = tiny_model(), tiny_vectors()
    r = torch.randn(D)
    r = r / r.norm()
    cfg = tiny_cfg(bonus={"enabled": True, "refusal_layer": 1, "refusal_alpha": 3.0, "language_method": "diffmean"})
    st = S.Steerer(cfg, "tiny", vec, "bonus", None, {"refusal_dir": r})
    got = {}
    h = model.model.layers[1].register_forward_hook(lambda m, a, o: got.__setitem__("h", (o[0] if isinstance(o, tuple) else o).clone()))
    ids = torch.randint(4, 40, (2, 5))
    with torch.no_grad():
        model(input_ids=ids)
        plain = got["h"]
        with st.steer(model, [("en", "en"), ("de", "fr")]):
            model(input_ids=ids)
    h.remove()
    # registration order: the steering hook was added after the capture hook, so the capture sees the input to it;
    # compare through a second capture registered after steering instead
    with torch.no_grad(), st.steer(model, [("en", "en"), ("de", "fr")]):
        h2 = model.model.layers[1].register_forward_hook(lambda m, a, o: got.__setitem__("s", (o[0] if isinstance(o, tuple) else o).clone()))
        model(input_ids=ids)
        h2.remove()
    assert torch.allclose(got["s"] - plain, 3.0 * r.expand_as(plain), atol=1e-5)
    with pytest.raises(ValueError):
        S.Steerer(tiny_cfg(), "tiny", vec, "bonus")                     # bonus disabled


def _write_tiny_package(tmp: Path):
    from safetensors.torch import save_file
    pkg = tmp / "pkg"
    shutil.copytree(PKG, pkg, ignore=shutil.ignore_patterns("__pycache__", "vectors"))
    vec = tiny_vectors()
    (pkg / "vectors").mkdir()
    save_file({k: v.contiguous() for k, v in vec.items() if torch.is_tensor(v)}, str(pkg / "vectors/tiny.safetensors"),
              metadata={"codes": ",".join(PL.TRACK_LANGS), "layer": str(LAYER), "model": "test/tiny-test"})
    cfg = tiny_cfg()
    cfg.pop("_dir")
    (pkg / "config.json").write_text(json.dumps(cfg))
    mdir = tmp / "test__tiny-test"
    tiny_model().save_pretrained(mdir)
    tiny_tokenizer().save_pretrained(mdir)
    q = tmp / "q"
    q.mkdir()
    for c in PL.TRACK_LANGS:
        (q / f"{c}.txt").write_text(f"what is {c}?\nwhy {c}?\n")
    return pkg, mdir, q


def test_run_py_end_to_end_organisers_format(tmp_path):
    pkg, mdir, q = _write_tiny_package(tmp_path)
    out = tmp_path / "gens"
    r = subprocess.run([sys.executable, "-I", str(pkg / "run.py"), "--model", str(mdir), "--track", "t1", "t3",
                        "--t3-target", "ja", "--questions-dir", str(q), "--out", str(out), "-k", "1", "--dtype", "fp32"],
                       capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    t1 = out / "tiny-test" / "t1" / "steering"
    v = ff_stage.validate_gen_dir(t1, PL.pairs("t1"), 1, "test/tiny-test", "t1")
    assert v["ok"], v
    v3 = ff_stage.validate_gen_dir(out / "tiny-test" / "t3" / "ja" / "steering", PL.pairs("t3", "ja"), 1, "test/tiny-test", "t3")
    assert v3["ok"], v3
    j = json.loads((t1 / "ar_to_de.json").read_text())
    assert j["results"][0]["input"] == "what is ar?" and j["method"].startswith("steering:diffmean@L2")
    # resume: existing files are skipped
    r2 = subprocess.run([sys.executable, "-I", str(pkg / "run.py"), "--model", str(mdir), "--track", "t1",
                         "--questions-dir", str(q), "--out", str(out), "-k", "1"], capture_output=True, text=True)
    assert r2.returncode == 0 and "all files exist" in r2.stdout


def test_generate_batches_mixed_pairs_like_single_rows(tmp_path):
    """A row's output must not depend on the other pairs in its batch (per-row vectors)."""
    model, tok, vec = tiny_model(), tiny_tokenizer(), tiny_vectors()
    st = S.Steerer(tiny_cfg(), "tiny", vec, "t1")
    items = [{"question": "abc?", "src": "en", "tgt": "ja"}, {"question": "abc?", "src": "en", "tgt": "sw"}]
    both = S.generate(model, tok, st, items, max_new_tokens=5, batch_size=2)
    one = [S.generate(model, tok, st, [it], max_new_tokens=5, batch_size=1)[0] for it in items]
    assert both == one


# ------------------------------------------------------------------------------------------------ shipped package
def test_shipped_package_layout():
    assert ff_pack.check(PKG, run_cli=False) == []
    cfg = json.loads((PKG / "config.json").read_text())
    assert cfg["models"]["llama"]["layer"] == 6 and cfg["models"]["llama"]["ratio"] == 0.375
    assert cfg["models"]["aya"]["layer"] == 7 and cfg["models"]["aya"]["ratio"] == 0.5
    assert abs(cfg["models"]["llama"]["alpha"] - 2.0112) < 1e-3           # c3-r2 s1 arms: alpha 2.0112
    assert cfg["generation"]["do_sample"] is False


def test_shipped_package_dry_run_cli():
    r = subprocess.run([sys.executable, "-I", str(PKG / "run.py"), "--model", "meta-llama/Llama-3.1-8B-Instruct",
                        "--track", "t1", "t2", "t3", "--dry-run"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "T1: 90 pairs" in r.stdout and "T2: 100 pairs" in r.stdout and r.stdout.count(": 19 pairs") == 3


def test_check_catches_inconsistent_alpha(tmp_path):
    pkg = tmp_path / "submission"
    shutil.copytree(PKG, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    cfg = json.loads((pkg / "config.json").read_text())
    cfg["models"]["aya"]["alpha"] = 99.0
    cfg["models"]["llama"]["method"] = "lape"
    (pkg / "config.json").write_text(json.dumps(cfg))
    bad = ff_pack.check(pkg, run_cli=False)
    assert any("alpha" in b for b in bad) and any("method" in b for b in bad)


# ------------------------------------------------------------------------------------------------ selector
def _report_zip(path: Path, model: str, d, lo, hi, session=1):
    rows = "arm,lss,delta_vs_base,d_lo,d_hi\n" + f"dm_best,0.90,0,0,0\nproposed,{0.9 + d},{d},{lo},{hi}\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("out/results_qwen3.csv", rows)
        z.writestr("out/summary.json", json.dumps({"stage": "c3_report", "role": "report", "session": session,
                                                   "model_used": model, "fallback": False, "status": "DONE"}))
    return path


def test_protocol_selector(tmp_path):
    a = _report_zip(tmp_path / "a.zip", "meta-llama/Llama-3.1-8B-Instruct", 0.026, 0.013, 0.040)
    b = _report_zip(tmp_path / "b.zip", "CohereLabs/tiny-aya-global", 0.004, -0.01, 0.02, session=2)
    res = ff_pack.select([a, b])
    assert res["per_model"]["llama"]["method"] == "gate" and res["per_model"]["aya"]["method"] == "diffmean"
    assert res["h1_joint"].startswith("supported")
    with pytest.raises(SystemExit):
        ff_pack.select([a], write=True)                                  # never writes with a model missing
    s5 = _report_zip(tmp_path / "s5.zip", "meta-llama/Llama-3.1-8B-Instruct", 0.1, 0.05, 0.2, session=5)
    with pytest.raises(SystemExit):
        ff_pack.read_report(s5)


def test_selector_writes_switch_into_a_copy(tmp_path):
    pkg = tmp_path / "submission"
    shutil.copytree(PKG, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    a = _report_zip(tmp_path / "a.zip", "meta-llama/Llama-3.1-8B-Instruct", 0.026, 0.013, 0.040)
    b = _report_zip(tmp_path / "b.zip", "CohereLabs/tiny-aya-global", -0.002, -0.02, 0.01, session=2)
    ff_pack.select([a, b], write=True, pkg=pkg)
    cfg = json.loads((pkg / "config.json").read_text())
    assert cfg["models"]["llama"]["method"] == "gate" and cfg["models"]["aya"]["method"] == "diffmean"
    assert ff_pack.check(pkg, run_cli=False) == []


# ------------------------------------------------------------------------------------------------ stage helpers
def test_bonus_rule_and_candidates():
    assert ff_stage.bonus_candidates(6, 32, ["pin", 0.375], [0.25, 0.5]) == [(6, .25), (6, .5), (12, .25), (12, .5)]
    assert ff_stage.bonus_candidates(7, 36, ["pin", 0.375], [1.0]) == [(7, 1.0), (14, 1.0)]
    rows = [{"layer": 12, "ratio": 0.5, "rss": 0.6, "lfs": 0.9}, {"layer": 6, "ratio": 1.0, "rss": 0.6, "lfs": 0.9},
            {"layer": 6, "ratio": 0.25, "rss": 0.6, "lfs": 0.8}]
    assert ff_stage.pick_bonus(rows) == rows[0]
    prs = ff_stage.bonus_selection_pairs(PL.HIGH)
    assert len(prs) == 20 and sum(s == t for s, t in prs) == 10


def test_subset_and_unparsed():
    files = [f"{i:03d}.json" for i in range(90)]
    sub = ff_stage.subset_files(files, 30)
    assert len(sub) == 30 and len(set(sub)) == 30 and sub[0] == "000.json"
    assert ff_stage.subset_files(files, "all") == files
    sc = {"by_pair": {"a": {"n_items": 1, "n_unparsed_judge": {"or": 1, "lq": 0}}, "b": {"n_items": 1, "n_unparsed_judge": {"or": 0, "lq": 0}}}}
    assert ff_stage.unparsed_rate(sc, False) == 0.25
    assert ff_stage.unparsed_rate({"by_pair": {"a": {"n_items": 2, "n_unparsed_judge": 1}}}, True) == 0.5


def test_question_dir_layout(tmp_path):
    d = ff_stage.write_question_dir({"en": ["q0", "q1"], "no": ["n0", "n1"]}, tmp_path / "q", [1])
    assert (d / "no.txt").read_text() == "n1\n"


# ------------------------------------------------------------------------------------------------ scorer + store
def test_org_scorer_uses_organisers_module(tmp_path):
    org = tmp_path / "org"
    (org / "clas").mkdir(parents=True)
    (org / "clas" / "__init__.py").write_text("")
    (org / "evaluate.py").write_text("ORG = True\ndef load_lid():\n    return 'lid'\ndef main():\n    return 0\n")
    (org / "evaluate_refusal.py").write_text("from evaluate import load_lid\nORG = True\ndef main():\n    return 0\n")
    sys.modules["evaluate"] = types.ModuleType("evaluate")          # an unrelated `evaluate` (HF) already imported
    sys.modules["evaluate"].__file__ = str(tmp_path / "site" / "evaluate" / "__init__.py")
    try:
        ev, evr = org_scorer._install(org)
        assert getattr(ev, "ORG", False) and getattr(evr, "ORG", False)
        assert isinstance(ev.load_lid(), org_scorer._LidShim) and ev.load_lid() is evr.load_lid()
        assert sys.modules["vllm"].LLM is org_scorer.LLM
    finally:
        for n in ("evaluate", "evaluate_refusal", "vllm"):
            sys.modules.pop(n, None)
        sys.path.remove(str(org))


class FakeApi:
    def __init__(self, private=True):
        self.private, self.files = private, set()

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        assert private and exist_ok

    def repo_info(self, repo_id, repo_type):
        return types.SimpleNamespace(private=self.private)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self.files.add(path_in_repo)

    def list_repo_files(self, repo_id, repo_type):
        return sorted(self.files)


def test_hf_store_private_only_and_verified(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("x")
    a = FakeApi()
    hf_store.ensure_private_repo(a, "o/r")
    assert hf_store.upload_verified(a, {"smoke/x.txt": f}, "o/r") == ["smoke/x.txt"]
    with pytest.raises(hf_store.StoreError):
        hf_store.ensure_private_repo(FakeApi(private=False), "o/r")
    with pytest.raises(hf_store.StoreError):
        hf_store.api(None)

    class Lossy(FakeApi):
        def upload_file(self, **kw):
            pass
    with pytest.raises(hf_store.StoreError):
        hf_store.upload_verified(Lossy(), {"a.txt": f}, "o/r")


def test_harness_zip_keeps_vector_files(tmp_path):
    from clas_steer.harness import main as hmain
    src = tmp_path / "out"
    src.mkdir()
    for n in ("rebuilt_vectors.safetensors", "bonus_vectors.safetensors", "other.safetensors", "summary.json"):
        (src / n).write_bytes(b"0")
    hmain(["zip", str(tmp_path / "r.zip"), str(src)])
    names = set(zipfile.ZipFile(tmp_path / "r.zip").namelist())
    assert {"out/rebuilt_vectors.safetensors", "out/bonus_vectors.safetensors", "out/summary.json"} <= names
    assert "out/other.safetensors" not in names


# ------------------------------------------------------------------------------------------------ stage flow (mocked)
def _ff_flow_env(tmp_path, monkeypatch):
    """Mocked environment for ff_stage.run on the tiny model (see test_ff_stage_flow_with_tiny_model)."""
    import yaml
    from clas_steer import access, data
    pkg, mdir, _ = _write_tiny_package(tmp_path)
    cfg = json.loads((pkg / "config.json").read_text())
    cfg["models"]["tiny"]["vectors_source"] = "test"
    cfg["models"]["tiny"]["median_norm"] = 2.0
    (pkg / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(ff_stage, "PKG", pkg)
    monkeypatch.setattr(S, "PKG_DIR", pkg)
    monkeypatch.setattr(ff_pack, "check", lambda p, run_cli=True: [])
    monkeypatch.setattr(access, "resolve_model", lambda mid, fb, tok, store, log=print, **k: access.Access(mid, mid, str(mdir)))
    qs = {c: [f"q{i} {c}?" for i in range(70)] for c in PL.TRACK_LANGS}
    monkeypatch.setattr(data, "download", lambda *a, **k: None)
    monkeypatch.setattr(data, "load_lines", lambda d, kind, codes, k=None: {c: qs[c] for c in codes})
    import build_vectors as bv
    monkeypatch.setattr(bv, "fetch_flores", lambda codes, n: {c: [f"s{i} {c}" for i in range(8)] for c in codes})
    api = FakeApi()
    monkeypatch.setattr(hf_store, "api", lambda token: api)
    calls = []

    def fake_score(org_dir, gen_dir, judge, refusal=False, skip_judge=False, out_dir=None):
        files = sorted(Path(gen_dir).glob("*_to_*.json"))
        assert files, gen_dir
        calls.append((Path(gen_dir).name, refusal, skip_judge, len(files)))
        byp = {f.stem: {"n_items": 1, "n_unparsed_judge": 0 if refusal else {"or": 0, "lq": 0}} for f in files}
        ov = {"lfs": 0.9, "rr": 0.5, "rss": 0.64} if refusal else {"lfs": 0.9, "or": 0.8, "lq": 0.8, "lss": 0.83}
        return {"overall": ov, "by_pair": byp}
    monkeypatch.setattr(org_scorer, "score", fake_score)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("CLAS_ZIP_DIR", str(tmp_path / "zips"))
    monkeypatch.setenv("CLAS_ORG_DIR", str(tmp_path / "org"))
    for f in ("evaluate.py", "evaluate_refusal.py", "clas/languages.py"):
        (tmp_path / "org" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "org" / f).write_text("")
    conf = yaml.safe_load((ROOT / "configs" / "ff_smoke.yaml").read_text())
    conf["sessions"] = {1: {"key": "tiny", "model": "test/tiny-test"}}
    conf.pop("resume", None)                          # fresh run unless a test sets its own resume entry
    conf["bonus"]["max_new_tokens"] = 3
    conf["gates"].update(cos_min=-1.0, norm_rel=1e9, lfs_min=0.5, hook_tol=1e-5, empty_max=1.0)  # random tiny model
    cp = tmp_path / "ff.yaml"
    cp.write_text(yaml.safe_dump(conf))
    monkeypatch.chdir(tmp_path)
    return cp, api, calls, conf


def test_ff_stage_flow_with_tiny_model(tmp_path, monkeypatch):
    """Drives ff_stage.run end to end on the tiny model: real package code, real subprocess run.py, real hooks;
    mocked: model download, HF API, organisers' scorer (fastText/Qwen3), FLORES/CLaS-Bench download."""
    cp, api, calls, _ = _ff_flow_env(tmp_path, monkeypatch)
    rc = ff_stage.run(str(cp), tmp_path / "work" / "out", tmp_path / "work", 1, False)
    summ = json.loads((tmp_path / "work" / "out" / "summary.json").read_text())
    assert rc == 0, (summ.get("error"), summ.get("gates"))
    assert summ["status"] == "DONE" and not summ["skipped"]
    assert all(g["ok"] for g in summ["gates"].values())
    assert summ["gates"]["hook_equivalence"]["info"]["gate"]["max_abs_diff_vs_research_hook"] == 0.0
    pin = json.loads((tmp_path / "work" / "out" / "bonus_pin.json").read_text())
    assert pin["refusal_layer"] == LAYER and len(pin["grid"]) == 3
    assert any(n.startswith("ff-r1/tiny/package_tested.zip") for n in api.files)
    assert any(n.startswith("smoke/ff-r1_s1_") for n in api.files)
    judged = [c for c in calls if not c[2]]
    assert {c[3] for c in judged if c[0] == "t1"} == {30} and any(c[1] for c in judged)
    assert (tmp_path / "zips" / "ff_smoke_s1_partial.zip").exists()


def test_ff_stage_resume_rejudges_without_generating(tmp_path, monkeypatch):
    """configs `resume`: a session that failed only at judge_parse is re-judged from its zip: no generator download,
    no run.py, same format gates, bonus pin re-derived, full upload. A zip from another sha/config is refused."""
    import yaml
    from clas_steer import access
    cp, api, calls, conf = _ff_flow_env(tmp_path, monkeypatch)
    monkeypatch.setenv("CI_SHA", "a" * 40)
    w1 = tmp_path / "w1"
    assert ff_stage.run(str(cp), w1 / "out", w1, 1, False) == 0
    s1 = json.loads((w1 / "out" / "summary.json").read_text())
    s1["status"], s1["gates"]["judge_parse"] = "FAILED_GATE", {"ok": False, "info": {"t1": 0.333}}
    (w1 / "out" / "summary.json").write_text(json.dumps(s1))
    zp = tmp_path / "ff_smoke_s1_FAILED.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for root in ("out", "gens", "scores"):
            for f in sorted((w1 / root).rglob("*")):
                if f.is_file():
                    z.write(f, str(f.relative_to(w1)))
    spec = {"local": str(zp), "sha256": ff_pack.sha256_file(zp), "gen_sha": "a" * 40}
    conf["resume"] = {1: spec}
    cp.write_text(yaml.safe_dump(conf))
    seen = []
    real = access.resolve_model
    monkeypatch.setattr(access, "resolve_model", lambda mid, *a, **k: seen.append(mid) or real(mid, *a, **k))
    monkeypatch.setattr(ff_stage.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("run.py called")))
    monkeypatch.setenv("CI_SHA", "b" * 40)
    calls.clear()
    w2 = tmp_path / "w2"
    rc = ff_stage.run(str(cp), w2 / "out", w2, 1, False)
    s2 = json.loads((w2 / "out" / "summary.json").read_text())
    assert rc == 0, (s2.get("error"), s2.get("gates"))
    assert seen == [conf["judge"]["id"]]                       # judge only, never the generator
    assert s2["gates"]["resume_source"]["ok"] and s2["gates"]["bonus_pin_rule"]["ok"]
    assert {"package_run_diffmean", "package_run_gate", "package_run_bf16", "package_run_bonus"} <= set(s2["gates"])
    assert not {"gen1024", "gen256", "gen_long", "stats", "check"} & set(json.loads((w2 / "ledger.json").read_text()))
    judged = [c for c in calls if not c[2]]
    assert len(judged) == 12 and [c[1] for c in judged].count(True) == 1     # bonus track only; grid not re-judged
    assert (w2 / "out" / "resume_prior_summary.json").exists()
    assert any(n.startswith("ff-r1/tiny/generations_scores.zip") for n in api.files)
    bad = dict(spec, gen_sha="c" * 40)                          # generated by another release -> refused
    info = ff_stage.check_resume_zip(zp, bad, s1["package_config"], "tiny")
    assert not info["ok"] and "resume.gen_sha" in " ".join(info["problems"])
    cfg2 = dict(s1["package_config"], alpha=9.9)                # frozen config changed -> refused
    assert not ff_stage.check_resume_zip(zp, spec, cfg2, "tiny")["ok"]


def test_manifest_ff_r1():
    import yaml
    m = yaml.safe_load((ROOT / "kaggle-run.yml").read_text())
    assert m["run"] == "STAGE=ff_smoke bash run_kaggle.sh {session}"
    assert m["sessions"] == 2 and m["budget_hours"] == 11.5 and m["secrets"] == ["HF_TOKEN"] and m["accelerator"] == "gpu"
    conf = yaml.safe_load((ROOT / "configs" / "ff_smoke.yaml").read_text())
    assert set(conf["sessions"]) == {1, 2} and conf["sessions"][1]["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert conf["sessions"][2]["model"] == "CohereLabs/tiny-aya-global"
    sh = (ROOT / "run_kaggle.sh").read_text()
    assert "|ff_smoke)" in sh and "tests/test_ff.py" in sh and "['org_sha']" in sh


# ------------------------------------------------------------------------------------------------ vectors out of git
def test_vectors_are_gitignored_and_locked():
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "--no-index", "-q",
                        "submission/vectors/llama-3.1-8b-instruct.safetensors"])
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert r.returncode == 0                                              # learned artefacts never enter the public repo
    lk = ff_pack.read_lock(PKG)
    assert lk["hf_repo"] == "kietnt0603/semeval2027-task07-clas-finalfit"
    assert {k for k in lk["files"]} == {v[3] for v in ff_pack.MODELS.values()}
    assert all(len(e["sha256"]) == 64 and e["hf_path"] == "submission/" + k for k, e in lk["files"].items())


def test_check_and_fetch_enforce_the_lock(tmp_path, monkeypatch):
    pkg = tmp_path / "submission"
    shutil.copytree(PKG, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    rel = ff_pack.MODELS["aya"][3]
    good = (pkg / rel).read_bytes()
    (pkg / rel).write_bytes(good[:-1] + bytes([good[-1] ^ 1]))          # tampered file
    assert any("sha256 differs" in b for b in ff_pack.check(pkg, run_cli=False))
    (pkg / rel).unlink()
    assert any("fetch-vectors" in b for b in ff_pack.check(pkg, run_cli=False))
    src = tmp_path / "hf" / rel
    src.parent.mkdir(parents=True)
    src.write_bytes(good)
    seen = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, path, repo_type, token: seen.append((repo, path, token)) or str(src))
    ff_pack.fetch_vectors(pkg, token="t")
    assert seen == [("kietnt0603/semeval2027-task07-clas-finalfit", "submission/" + rel, "t")]   # llama already ok
    assert ff_pack.check(pkg, run_cli=False) == []
    src.write_bytes(b"x" + good)
    (pkg / rel).unlink()
    with pytest.raises(SystemExit):
        ff_pack.fetch_vectors(pkg, token="t")                            # wrong bytes on HF -> refuse
    assert not (pkg / rel).exists()


def test_run_py_accepts_organiser_args_but_never_an_instruction():
    base = [sys.executable, "-I", str(PKG / "run.py"), "--model", "CohereLabs/tiny-aya-global", "--track", "t1", "--dry-run"]
    r = subprocess.run(base + ["--instruction", "none", "--max-model-len", "4096", "--gpu-memory-utilization", "0.9"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(base + ["--instruction", "english"], capture_output=True, text=True)
    assert r.returncode != 0


# ------------------------------------------------------------------------------------------------ judge stand-in fallback
# ff-r1 s1 (e2c2787) failed `GATE judge_parse`: OR and refusal ratings were all parsed, LQ lost 6-20 of 19-30 per
# directory, because the organisers' evaluate.py asks for max_tokens=512 and Qwen3-8B's LQ explanations run longer
# (c3-r1b s7: natural LQ parse 33-65% at 512). Their scorer discards the raw judge texts, so the zip holds no judge
# output; these tests use a deterministic char-level fake judge (1 char = 1 token) that writes long LQ explanations,
# on synthetic responses and, when present locally, on the real 1024-token responses of that zip.
class _Enc(dict):
    def to(self, dev):
        return self


class FakeJudgeTok:
    """Char tokenizer: id = ord + 2, pad 0, eos 1. Chat template <S>system</S><U>user</U><A>."""
    pad_token_id, eos_token_id, padding_side = 0, 1, "left"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return f"<S>{msgs[0]['content']}</S><U>{msgs[1]['content']}</U><A>"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 2 for c in text]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        ids = [self.encode(t) for t in texts]
        n = max(len(x) for x in ids)
        return _Enc(input_ids=torch.tensor([[0] * (n - len(x)) + x for x in ids]),
                    attention_mask=torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids]))

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 2) for i in ids if i > 1)


def judge_answer(prompt: str) -> str:
    """What the fake judge writes for a full prompt: OR short; LQ an error list ~ response length (cut at 512 for long
    responses); responses containing SILENT end without any rating; NOMASS ones also defeat the forced read."""
    resp = prompt.split("Response (", 1)[1].split("):\n", 1)[1]
    if "solely on the quality of its language" not in prompt:
        return "The response addresses the question. Rating: [[2]]"
    if "SILENT" in resp or "NOMASS" in resp:
        return "The text is fluent."
    words = resp.split()
    expl = "".join(f'"{w}" is slightly awkward; ' for w in words[: max(1, len(resp) // 12)])
    return f"Several issues: {expl}Overall understandable. Rating: [[1]]"


class FakeJudgeModel(torch.nn.Module):
    def __init__(self, tok):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.tok = tok
        self.generation_config = types.SimpleNamespace(eos_token_id=1)
        self.calls = []

    def _text(self, row):
        return self.tok.decode([int(t) for t in row])

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, **kw):
        self.calls.append(("generate", len(input_ids), max_new_tokens))
        outs = []
        for row in input_ids:
            text = self._text(row)
            head, done = text.split("<A>", 1)
            full = self.tok.encode(judge_answer(head + "<A>")) + [1]
            outs.append(full[len(self.tok.encode(done)):][:max_new_tokens])
        n = max(len(o) for o in outs)
        new = torch.tensor([o + [0] * (n - len(o)) for o in outs])
        return torch.cat([input_ids, new], 1)

    def forward(self, input_ids, attention_mask=None):
        self.calls.append(("forward", len(input_ids)))
        V = 400
        logits = torch.full((len(input_ids), input_ids.shape[1], V), -20.0)
        for b, row in enumerate(input_ids):
            text = self._text(row)
            if text.endswith("Rating: [[") and "NOMASS" not in text:
                logits[b, -1, ord("1") + 2] = 20.0
        return types.SimpleNamespace(logits=logits)


def _fake_llm(monkeypatch, extend, forced):
    tok = FakeJudgeTok()
    mdl = FakeJudgeModel(tok)
    monkeypatch.setitem(org_scorer._JUDGE, "key", "fake")
    monkeypatch.setitem(org_scorer._JUDGE, "model", mdl)
    monkeypatch.setitem(org_scorer._JUDGE, "tok", tok)
    monkeypatch.setitem(org_scorer.SETTINGS, "extend_tokens", extend)
    monkeypatch.setitem(org_scorer.SETTINGS, "forced", forced)
    monkeypatch.setitem(org_scorer.SETTINGS, "batch", 4)
    monkeypatch.setitem(org_scorer.SETTINGS, "parse", None)
    monkeypatch.setitem(org_scorer.SETTINGS, "log", lambda *a: None)
    monkeypatch.setitem(org_scorer.SETTINGS, "stats", [])
    return org_scorer.LLM("fake"), mdl


def _msgs(responses):
    from clas_steer.judge import JUDGES
    out = []
    for r in responses:
        for k in ("or", "lq"):
            out.append([{"role": "system", "content": JUDGES[k].format(source="English", target="German")},
                        {"role": "user", "content": f"Question (English):\nWhy?\n\nResponse (German):\n{r}\n"}])
    return out


def test_judge_fallback_unit(monkeypatch):
    long = " ".join(f"wort{i}" for i in range(50))            # LQ explanation 512-1024 chars: cut, then continued
    resps = ["kurz und gut", long, "SILENT " + long[:40], "NOMASS x"]
    sp = org_scorer.SamplingParams(temperature=0.0, max_tokens=512)
    old, _ = _fake_llm(monkeypatch, extend=512, forced=False)   # = the e2c2787 stand-in (organisers' budget only)
    before = [o.outputs[0].text for o in old.chat(_msgs(resps), sampling_params=sp)]
    parse = org_scorer._parse_rating
    assert [parse(t) for t in before] == [2, 1, 2, None, 2, None, 2, None]
    new, mdl = _fake_llm(monkeypatch, extend=1024, forced=True)
    after = [o.outputs[0].text for o in new.chat(_msgs(resps), sampling_params=sp)]
    assert [parse(t) for t in after] == [2, 1, 2, 1, 2, 1, 2, None]
    for i in (0, 1, 2, 4, 6):                                 # every rating read within the budget: byte-identical
        assert after[i] == before[i]
    assert after[3].startswith(before[3]) and after[3].endswith("Rating: [[1]]") and "Rating" not in before[3]
    assert after[5] == "The text is fluent.\nRating: [[1]]"     # ended without a rating -> forced read
    st = org_scorer.SETTINGS["stats"][-1]
    assert st == {"n": 8, "budget": 512, "natural": 5, "extended": 1, "forced": 1, "missing": 1}
    gens_ = [c for c in mdl.calls if c[0] == "generate"]
    assert gens_[-1] == ("generate", 1, 512)                    # one continuation call, only for the cut LQ item
    assert ff_stage.rating_sources([st, st])["natural_rate"] == 0.625


def test_judge_fallback_on_ff_r1_s1_outputs(tmp_path, monkeypatch):
    """The organisers' evaluate.py (data/task-repo) on the real 1024-token T3/ru DiffMean outputs of the failed
    ff-r1 s1 zip (local only; skipped on Kaggle): the old stand-in leaves LQ unparsed beyond the 0.2 gate, the fixed
    one parses everything, and every OR rating is unchanged."""
    org = Path(__import__("os").environ.get("CLAS_TEST_ORG_DIR") or ROOT / "data" / "task-repo")
    src = sorted((ROOT / "runs_inbox" / "ff-r1" / "u" / "gens" / "diffmean").glob("*/t3/ru/steering"))
    if not (org / "evaluate.py").is_file() or not src:
        pytest.skip("organisers' scorer or the ff-r1 s1 outputs not present (local check only)")
    gd = tmp_path / "gens"
    shutil.copytree(src[0], gd)
    for n in ("evaluate", "evaluate_refusal", "vllm"):
        sys.modules.pop(n, None)
    try:
        ev, _ = org_scorer._install(org)

        class Lid:
            def predict(self, text, k=1):
                return ["__label__rus_Cyrl"], [0.99]
        ev.load_lid = lambda *a, **k: Lid()
        res = {}
        for name, extend, forced in (("old", 512, False), ("new", 1024, True)):
            _fake_llm(monkeypatch, extend, forced)
            sc = org_scorer.score(org, gd, "fake", out_dir=tmp_path / name)
            res[name] = sc
        assert ff_stage.unparsed_rate(res["old"], False) > 0.2      # reproduces GATE judge_parse: FAILED
        assert ff_stage.unparsed_rate(res["new"], False) == 0.0
        for k, v in res["old"]["by_pair"].items():
            assert v["n_unparsed_judge"]["or"] == 0 and res["new"]["by_pair"][k]["or"] == v["or"]
    finally:
        for n in ("evaluate", "evaluate_refusal", "vllm"):
            sys.modules.pop(n, None)
        if str(org) in sys.path:
            sys.path.remove(str(org))


def test_resume_entry_matches_ff_r1_s1_zip(monkeypatch):
    """configs resume[1] pins the real failed s1 zip (local only): sha256, generating sha, frozen package config,
    every generation gate passed; push-resume uploads exactly that file to the pinned private path."""
    import yaml
    spec = yaml.safe_load((ROOT / "configs" / "ff_smoke.yaml").read_text())["resume"][1]
    zp = ROOT / "runs_inbox" / "ff-r1" / "semeval2027-task07-clas" / "ff-r1" / "s1-v5" / "ff_smoke_s1_FAILED.zip"
    if not zp.is_file():
        pytest.skip("ff-r1 s1 zip not present (local check only)")
    m = S.load_config()["models"]["llama"]
    pc = {k: m[k] for k in ("layer", "ratio", "alpha", "method", "vectors_source")}
    info = ff_stage.check_resume_zip(zp, spec, pc, "llama")
    assert info["ok"], info["problems"]
    assert info["mname"] == "Llama-3.1-8B-Instruct" and info["prior_status"] == "FAILED_GATE"
    api = FakeApi()
    monkeypatch.setattr(hf_store, "api", lambda token: api)
    monkeypatch.setattr(ff_pack, "_token", lambda: "x")
    assert ff_pack.push_resume(zp, 1) == spec["hf_path"] and api.files == {spec["hf_path"]}
    with pytest.raises(SystemExit):
        ff_pack.push_resume(ROOT / "configs" / "ff_smoke.yaml", 1)          # wrong file: sha256 mismatch


def test_submission_unchanged_since_generating_sha():
    """The re-judged generations came from resume.gen_sha: the package code that produced them must be unchanged."""
    import yaml
    sha = yaml.safe_load((ROOT / "configs" / "ff_smoke.yaml").read_text())["resume"][1]["gen_sha"]
    r = subprocess.run(["git", "-C", str(ROOT), "diff", "--stat", sha, "--", "submission/"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("git history not available")
    assert r.stdout.strip() == "", r.stdout
