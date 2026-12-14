"""Run the organisers' scorers (evaluate.py, evaluate_refusal.py from d-gurgurov/CLaS-SemEval-2027) unchanged, on a
Kaggle T4 session that has no vLLM.

Their main() builds `vllm.LLM(model=..., dtype="bfloat16", ...)` and calls `.chat(msgs, sampling_params=...,
chat_template_kwargs={"enable_thinking": False})`. We put a stand-in `vllm` module in sys.modules whose LLM is a
transformers model (4-bit nf4 by default: Qwen3-8B in bf16 does not fit a T4, and T4 has no bf16) with greedy
batched generation and the same max_tokens. Everything else (prompts, rating parse, LFS, aggregation, scores.json)
is the organisers' own code. One more shim: their fastText call `lid.predict` breaks under numpy 2 with some
fasttext builds; the stand-in model object falls back to the raw binding (same label, same probability).
Differences to the official run: judge quantisation (nf4 vs bf16) and HF vs vLLM decoding; treat judge scores as a
pipeline check, not as official numbers.

Rating fallback (fix 2026-12-14, ff-r1 s1 `GATE judge_parse: FAILED`): their evaluate.py:207 asks for max_tokens=512.
Qwen3-8B's LQ explanations often do not reach "Rating: [[s]]" within 512 tokens (c3-r1b s7: natural LQ parse 33-65%
at 512; ff-r1 s1 at 1024-token answers: OR 0 unparsed, refusal 0 unparsed, LQ 6-20 of 19-30 per directory). Phase 1
is exactly their request (same budget; its rating is kept whenever their parse_rating reads it). Only an output whose
rating their parser cannot read is (2) continued, if it was cut at the budget, up to SETTINGS["extend_tokens"] in
total, and then (3) completed with the forced prefix '\nRating: [[' whose next-token digit distribution is read
(the c3 explanation-judge rule: argmax digit if its mass >= min_mass, else left unparsed = missing). SETTINGS["stats"]
counts natural (phase 1) / extended / forced / missing per call so the share that the official 512-token run
would have lost stays visible. Outputs parsed in phase 1 (all OR and refusal calls of ff-r1 s1) are byte-identical
to the unpatched stand-in, so nothing selected by it (the bonus pin) changes.
"""
from __future__ import annotations

import gc
import importlib
import re
import sys
import types
from pathlib import Path

import torch

_JUDGE = {"key": None, "model": None, "tok": None}
SETTINGS = {"quant": "4bit", "batch": 16, "log": print, "extend_tokens": 1024, "forced": True, "min_mass": 0.5,
            "parse": None, "stats": []}
FORCED_PREFIX = "\nRating: [["


def _parse_rating(text: str):
    """Copy of the organisers' parse_rating (evaluate.py / evaluate_refusal.py, identical); _install() replaces it with
    their own function."""
    for pattern in (r"Rating:\s*\[\[([012])\]\]", r"\[\[([012])\]\]", r"\b([012])\b\s*$"):
        m = re.search(pattern, text.strip())
        if m:
            return int(m.group(1))
    return None


def _strip_partial(text: str) -> str:
    """Drop a dangling unfinished 'Rating: [' so the forced prefix is not doubled (= judge.strip_partial_rating)."""
    return re.sub(r"\s*Rating:?\s*\[*\s*$", "", text.rstrip())


class SamplingParams:
    def __init__(self, temperature=0.0, max_tokens=512, seed=0, **kw):
        self.temperature, self.max_tokens, self.seed, self.kw = temperature, max_tokens, seed, kw


class _Completion:
    def __init__(self, text):
        self.text = text


class _RequestOutput:
    def __init__(self, text):
        self.outputs = [_Completion(text)]


class LLM:
    """vllm.LLM stand-in. Loading is cached across main() calls (one judge load per session phase)."""

    def __init__(self, model, **kw):
        from .model import load_model

        if _JUDGE["key"] != model:
            free_judge()
            SETTINGS["log"](f"org_scorer: loading judge {model} quant={SETTINGS['quant']} (vLLM args ignored: {sorted(kw)})")
            m, t = load_model(model, "auto", SETTINGS["quant"])
            _JUDGE.update(key=model, model=m, tok=t)
        self.model, self.tok = _JUDGE["model"], _JUDGE["tok"]

    def _texts(self, messages, chat_template_kwargs):
        ctk = dict(chat_template_kwargs or {})
        texts = []
        for msg in messages:
            try:
                texts.append(self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **ctk))
            except TypeError:
                texts.append(self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        return texts

    def _stop_ids(self):
        ids = {self.tok.eos_token_id, self.tok.pad_token_id}
        gc_ = getattr(self.model, "generation_config", None)
        e = getattr(gc_, "eos_token_id", None)
        ids.update(e if isinstance(e, (list, tuple)) else [e])
        return {int(i) for i in ids if i is not None}

    @torch.no_grad()
    def _generate(self, texts, max_new, what="judged"):
        """Greedy batched generation, shortest prompts first. Returns [(text, cut)] with cut = the budget ended it."""
        from .model import encode, model_device

        tok, model = self.tok, self.model
        tok.padding_side = "left"
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [("", False)] * len(texts)
        bs = int(SETTINGS["batch"])
        dev = model_device(model)
        stops = self._stop_ids()
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            enc = encode(tok, [texts[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            gen = model.generate(**enc, max_new_tokens=int(max_new), do_sample=False, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(b):
                ids = gen[j, enc["input_ids"].shape[1]:].tolist()
                cut = len(ids) >= int(max_new) and not any(t in stops for t in ids)
                out[i] = (tok.decode(ids, skip_special_tokens=True), cut)
            if (s // bs) % 10 == 0:
                SETTINGS["log"](f"org_scorer: {what} {min(s + bs, len(order))}/{len(order)}")
        return out

    @torch.no_grad()
    def _forced(self, texts):
        """Digit read after the forced prefix: [(digit | None, mass on '0','1','2')]."""
        from .model import encode, model_device

        tok, model = self.tok, self.model
        tok.padding_side = "left"
        dig = [tok.encode(str(d), add_special_tokens=False)[-1] for d in (0, 1, 2)]
        res, bs, dev = [], int(SETTINGS["batch"]), model_device(model)
        for s in range(0, len(texts), bs):
            enc = encode(tok, texts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            p = torch.softmax(model(**enc).logits[:, -1].float(), -1)[:, dig].cpu()
            for row in p:
                mass = float(row.sum())
                res.append((int(row.argmax()) if mass >= float(SETTINGS["min_mass"]) else None, mass))
        return res

    def chat(self, messages, sampling_params=None, chat_template_kwargs=None, **kw):
        sp = sampling_params or SamplingParams()
        parse = SETTINGS.get("parse") or _parse_rating
        texts = self._texts(messages, chat_template_kwargs)
        first = self._generate(texts, int(sp.max_tokens))            # phase 1 = the organisers' request
        out = [t for t, _ in first]
        st = {"n": len(texts), "budget": int(sp.max_tokens), "natural": 0, "extended": 0, "forced": 0, "missing": 0}
        todo = []
        for i, t in enumerate(out):
            if parse(t) is not None:
                st["natural"] += 1
            else:
                todo.append(i)
        extra = int(SETTINGS.get("extend_tokens") or 0) - int(sp.max_tokens)
        cont = [i for i in todo if first[i][1]] if extra > 0 else []
        if cont:                                                     # phase 2: continue explanations cut at the budget
            more = self._generate([texts[i] + out[i] for i in cont], extra, what="continued")
            for i, (t, _) in zip(cont, more):
                out[i] = out[i] + t
        left = []
        for i in todo:
            if parse(out[i]) is not None:
                st["extended"] += 1
            else:
                left.append(i)
        if left and SETTINGS.get("forced", True):                    # phase 3: forced 'Rating: [[' digit read
            for i, (d, mass) in zip(left, self._forced([texts[i] + _strip_partial(out[i]) + FORCED_PREFIX for i in left])):
                if d is not None:
                    out[i] = _strip_partial(out[i]) + FORCED_PREFIX + f"{d}]]"
                    st["forced"] += 1
                else:
                    st["missing"] += 1
        else:
            st["missing"] += len(left)
        SETTINGS["stats"].append(st)
        SETTINGS["log"](f"org_scorer: ratings {st}")
        return [_RequestOutput(t) for t in out]


def free_judge():
    _JUDGE.update(key=None, model=None, tok=None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _LidShim:
    def __init__(self, lid):
        self.lid = lid

    def predict(self, text, k=1):
        from .lid import _ft_predict

        label, prob = _ft_predict(self.lid, text)
        return [label], [prob]


def _install(org_dir: Path):
    fake = types.ModuleType("vllm")
    fake.LLM, fake.SamplingParams = LLM, SamplingParams
    sys.modules["vllm"] = fake
    if str(org_dir) not in sys.path:
        sys.path.insert(0, str(org_dir))
    for name in ("evaluate", "evaluate_refusal"):     # Kaggle ships HF `evaluate`: never let it shadow the scorer
        m = sys.modules.get(name)
        if m is not None and Path(getattr(m, "__file__", "") or "").resolve().parent != Path(org_dir).resolve():
            del sys.modules[name]
    ev = importlib.import_module("evaluate")
    if not getattr(ev, "_ff_patched", False):
        orig, memo = ev.load_lid, {}

        def load_lid_once(*a, **k):                    # one 1.2 GB fastText load per session, not one per directory
            if "lid" not in memo:
                memo["lid"] = _LidShim(orig(*a, **k))
            return memo["lid"]
        ev.load_lid = load_lid_once
        ev._ff_patched = True
    evr = importlib.import_module("evaluate_refusal")
    evr.load_lid = ev.load_lid
    SETTINGS["parse"] = getattr(ev, "parse_rating", None) or _parse_rating     # their parser decides "rated"
    if Path(ev.__file__).resolve().parent != Path(org_dir).resolve():
        raise RuntimeError(f"imported {ev.__file__}, not the organisers' evaluate.py in {org_dir}")
    return ev, evr


def score(org_dir, gen_dir, judge_model, refusal=False, skip_judge=False, out_dir=None) -> dict:
    """Run the organisers' main() on one generation directory; returns their scores.json content."""
    import json

    ev, evr = _install(Path(org_dir))
    mod = evr if refusal else ev
    argv = ["evaluate_refusal.py" if refusal else "evaluate.py", "--gen-dir", str(gen_dir),
            "--judge-model", str(judge_model)]
    if out_dir:
        argv += ["--out-dir", str(out_dir)]
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    if skip_judge:
        argv.append("--skip-judge")
    old = sys.argv
    sys.argv = argv
    try:
        rc = mod.main()
    finally:
        sys.argv = old
    if rc not in (0, None):
        raise RuntimeError(f"organisers' scorer returned {rc} on {gen_dir}")
    return json.loads((Path(out_dir or gen_dir) / "scores.json").read_text(encoding="utf-8"))
