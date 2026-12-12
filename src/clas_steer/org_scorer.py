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
"""
from __future__ import annotations

import gc
import importlib
import sys
import types
from pathlib import Path

import torch

_JUDGE = {"key": None, "model": None, "tok": None}
SETTINGS = {"quant": "4bit", "batch": 16, "log": print}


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

    @torch.no_grad()
    def chat(self, messages, sampling_params=None, chat_template_kwargs=None, **kw):
        from .model import encode, model_device

        sp = sampling_params or SamplingParams()
        tok, model = self.tok, self.model
        tok.padding_side = "left"
        ctk = dict(chat_template_kwargs or {})
        texts = []
        for msg in messages:
            try:
                texts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **ctk))
            except TypeError:
                texts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [""] * len(texts)
        bs = int(SETTINGS["batch"])
        dev = model_device(model)
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            enc = encode(tok, [texts[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            gen = model.generate(**enc, max_new_tokens=int(sp.max_tokens), do_sample=False, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(b):
                out[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            if (s // bs) % 10 == 0:
                SETTINGS["log"](f"org_scorer: judged {min(s + bs, len(order))}/{len(order)}")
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
