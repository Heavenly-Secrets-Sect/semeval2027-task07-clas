"""Inference-time language steering for CLaS (team Annie&Leon).

Method (frozen primary, "diffmean"): at ONE decoder layer L (pinned per model), add
    alpha * unit(mu_target,L - mu_source,L)
to the residual stream (the decoder layer's output) at EVERY position, prompt and generated tokens alike.
mu_x,L is the mean hidden state of language x at layer L over FLORES-200 sentences (first token excluded);
alpha = ratio x (median per-token residual norm at L). Nothing is trained into the model; the input is the bare
question in the model's chat template (no system prompt, no target-language instruction).

Option ("gate", switched in config.json): the same vector, scaled per position by
    g_t = floor + (1 - floor) * (1 - p_target(h_t))
where p_target is a linear language-ID probe (softmax over the 20 task languages) on the hidden state at L
before the addition. It steers less where the state already reads as the target language.

Source language unknown (fallback, "vs_rest"): unit(mu_target - mean of the other 19 language means).

Bonus (refusal, optional): additionally add alpha_r * r at layer L_r, where r = unit(mean last-prompt-token state
with a refusal instruction - mean without it), fitted on CLaS-Bench validation questions. The language vector
is used only when source != target.

All arithmetic runs in fp32 and is cast back to the layer dtype (fp16 results are clamped to the finite range).
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch

from . import languages as L

PKG_DIR = Path(__file__).resolve().parents[1]
METHODS = ("diffmean", "gate")


# ------------------------------------------------------------------------------------------------ config + vectors
def load_config(path=None) -> dict:
    p = Path(path) if path else PKG_DIR / "config.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["_dir"] = str(p.resolve().parent)
    return cfg


def model_key(cfg: dict, model_id: str, key: str | None = None) -> str:
    """Config key of a model: explicit `key`, else the first model whose `match` substrings occur in model_id
    (case-insensitive; works for HF ids and local snapshot directories)."""
    if key:
        if key not in cfg["models"]:
            raise KeyError(f"model key {key!r} not in config ({sorted(cfg['models'])})")
        return key
    mid = str(model_id).lower()
    for k, m in cfg["models"].items():
        if any(s.lower() in mid for s in m["match"]):
            return k
    raise KeyError(f"no steering config for model {model_id!r}; known: "
                   f"{ {k: m['hf_id'] for k, m in cfg['models'].items()} } (pass --model-key)")


def resolve(cfg: dict, key: str, track: str, method: str | None = None) -> dict:
    """Effective settings of one (model, track): model defaults, then tracks[track] overrides, then `method`."""
    m = cfg["models"][key]
    eff = {k: v for k, v in m.items() if k not in ("tracks", "bonus")}
    eff.update(m.get("tracks", {}).get(track, {}) or {})
    if method and method != "config":
        eff["method"] = method
    if eff["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {eff['method']!r}")
    eff["bonus"] = dict(m.get("bonus") or {})
    eff["track"] = track
    return eff


def load_vectors(cfg: dict, key: str) -> dict:
    from safetensors.torch import load_file
    from safetensors import safe_open

    path = Path(cfg["_dir"]) / cfg["models"][key]["vectors"]
    t = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    codes = meta.get("codes", "").split(",")
    if codes != L.TRACK_LANGS:
        raise ValueError(f"{path.name}: language order {codes} != {L.TRACK_LANGS}")
    out = {"codes": codes, "meta": meta, **{k: v.float() for k, v in t.items()}}
    if int(meta["layer"]) != int(cfg["models"][key]["layer"]):
        raise ValueError(f"{path.name} holds layer {meta['layer']}, config pins layer {cfg['models'][key]['layer']}")
    return out


# ------------------------------------------------------------------------------------------------ model helpers
def get_layers(model) -> torch.nn.ModuleList:
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers", "transformer.h"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
        except AttributeError:
            continue
        if isinstance(obj, torch.nn.ModuleList):
            return obj
    raise RuntimeError("cannot locate the decoder layers of this model")


def chat_text(tok, question: str) -> str:
    """The model input: the bare question as one user turn in the model's own chat template. No system prompt and
    no instruction of any kind is added (the task forbids target-language instructions)."""
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)


def encode(tok, texts, **kw):
    enc = tok(texts, **kw)
    enc.pop("token_type_ids", None)          # Cohere2 / tiny-aya tokenizers return them; generate() rejects them
    return enc


def pick_dtype(name: str = "auto") -> torch.dtype:
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    if torch.cuda.is_available():            # A100/H100 (sm80+): bf16; T4 (sm75): fp16 (what our vectors were fitted in)
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def load_model(model_id: str, dtype: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    td = pick_dtype(dtype)
    kw = {"torch_dtype": td}
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if not torch.cuda.is_available():
        model.to("cpu")
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


# ------------------------------------------------------------------------------------------------ steering
class Steerer:
    """Holds the vectors of one model and applies them through forward hooks.

        st = Steerer(cfg, key, vectors, track="t1")              # or Steerer.for_model(model_id, track="t1")
        with st.steer(model, [(src, tgt), ...]):                 # one (src, tgt) per batch row, src may be None
            model.generate(...)
    """

    def __init__(self, cfg: dict, key: str, vectors: dict, track: str = "t1", method: str | None = None,
                 bonus_vectors: dict | None = None):
        self.cfg, self.key, self.vec = cfg, key, vectors
        self.eff = resolve(cfg, key, track, method)
        self.layer = int(self.eff["layer"])
        self.alpha = float(self.eff["alpha"])
        self.idx = {c: i for i, c in enumerate(vectors["codes"])}
        self.bonus = track == "bonus"
        self.bvec = bonus_vectors
        if self.eff["method"] == "gate" and "probe_W" not in vectors:
            raise ValueError(f"method gate needs probe_W/probe_b in the vectors of {key}")
        if self.bonus:
            b = self.eff["bonus"]
            if not b.get("enabled"):
                raise ValueError(f"bonus track is not enabled for {key} in config.json")
            if bonus_vectors is None or "refusal_dir" not in bonus_vectors:
                raise ValueError(f"bonus track needs the refusal vector file of {key}")
            self.r_layer, self.r_alpha = int(b["refusal_layer"]), float(b["refusal_alpha"])
            self.lang_method = b.get("language_method", "diffmean")
        self.calls = 0

    @classmethod
    def for_model(cls, model_id: str, track: str = "t1", method: str | None = None, config_path=None,
                  key: str | None = None):
        cfg = load_config(config_path)
        k = model_key(cfg, model_id, key)
        bv = None
        if track == "bonus":
            bv = load_bonus_vectors(cfg, k)
        return cls(cfg, k, load_vectors(cfg, k), track, method, bv)

    # language direction for one row (fp32 [d]); zero when src == tgt (bonus same-language pairs)
    def direction(self, src, tgt) -> torch.Tensor:
        mu = self.vec["lang_mean"]
        if tgt not in self.idx:
            raise KeyError(f"no vector for target language {tgt!r}")
        if src == tgt:
            return torch.zeros(mu.shape[1])
        t = mu[self.idx[tgt]]
        if src is None:                                   # source unknown: target vs the mean of the 19 others
            rest = [i for c, i in self.idx.items() if c != tgt]
            v = t - mu[rest].mean(0)
        else:
            if src not in self.idx:
                raise KeyError(f"no vector for source language {src!r}")
            v = t - mu[self.idx[src]]
        return v / (v.norm() + 1e-8)

    def _rows(self, pairs, device):
        V = torch.stack([self.direction(s, t) for s, t in pairs]).to(device)
        tg = torch.tensor([self.idx[t] for _, t in pairs], device=device)
        return V, tg

    def _hook(self, pairs, gate: bool):
        cache = {}
        W = self.vec.get("probe_W")
        b = self.vec.get("probe_b")
        gc = self.eff.get("gate", {})
        floor, power, temp = float(gc.get("floor", 0.1)), float(gc.get("power", 1.0)), float(gc.get("temp", 1.0))
        alpha = self.alpha * (float(gc.get("mult", 1.0)) if gate else 1.0)
        rdir = None if not self.bonus else self.bvec["refusal_dir"]

        def add_language(hf, dev):
            if dev not in cache:
                V, tg = self._rows(pairs, dev)
                cache[dev] = (V, tg, None if W is None else W.to(dev), None if b is None else b.to(dev))
            V, tg, Wd, bd = cache[dev]
            B, S, _ = hf.shape
            if V.shape[0] != B:
                raise RuntimeError(f"{V.shape[0]} steering rows for a batch of {B}")
            if gate:
                p = torch.softmax((hf @ Wd + bd) / temp, -1)
                pt = p.gather(-1, tg[:, None, None].expand(B, S, 1)).squeeze(-1)
                g = floor + (1 - floor) * (1 - pt).clamp(0, 1) ** power
                return hf + (alpha * g)[..., None] * V[:, None, :]
            return hf + alpha * V[:, None, :]

        def make(layer):
            def hook(mod, args, out):
                self.calls += 1
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                hf = h.float()
                new = hf
                if layer == self.layer:
                    new = add_language(new, h.device)
                if rdir is not None and layer == self.r_layer:
                    new = new + self.r_alpha * rdir.to(h.device)[None, None, :]
                if h.dtype == torch.float16:
                    new = new.clamp(-65000.0, 65000.0)
                new = new.to(h.dtype)
                return (new,) + tuple(out[1:]) if is_t else new
            return hook
        return make

    @contextmanager
    def steer(self, model, pairs):
        """Hooks active for one batch; `pairs` has one (src, tgt) per row (src None = unknown)."""
        gate = (self.lang_method if self.bonus else self.eff["method"]) == "gate"
        make = self._hook(list(pairs), gate)
        layers = get_layers(model)
        want = {self.layer} | ({self.r_layer} if self.bonus else set())
        handles = [layers[l].register_forward_hook(make(l)) for l in sorted(want)]
        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    def describe(self) -> str:
        e = self.eff
        if self.bonus:
            return (f"steering:refusal@L{self.r_layer}a{self.r_alpha:.4g}+{self.lang_method}"
                    f"@L{self.layer}r{e['ratio']:g}")
        return f"steering:{e['method']}@L{self.layer}r{e['ratio']:g}"


def load_bonus_vectors(cfg: dict, key: str):
    from safetensors.torch import load_file

    b = cfg["models"][key].get("bonus") or {}
    if not b.get("vectors"):
        return None
    t = load_file(str(Path(cfg["_dir"]) / b["vectors"]))
    name = f"refusal_dir_L{int(b['refusal_layer'])}"
    if name not in t:
        raise KeyError(f"{b['vectors']} has no {name}")
    return {"refusal_dir": t[name].float()}


# ------------------------------------------------------------------------------------------------ generation
@torch.no_grad()
def generate(model, tok, steerer: Steerer | None, items: list, max_new_tokens: int = 1024, batch_size: int = 32,
             progress=None) -> list:
    """Greedy generation. items: dicts with 'question', 'src' (may be None), 'tgt'. Rows of different language
    pairs share a batch (each row gets its own vector); batches are formed over length-sorted inputs."""
    tok.padding_side = "left"
    dev = next(model.parameters()).device
    texts = [chat_text(tok, it["question"]) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(texts[i]))
    out = [""] * len(items)
    for s in range(0, len(order), batch_size):
        b = order[s:s + batch_size]
        enc = encode(tok, [texts[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                  pad_token_id=tok.pad_token_id)
        if steerer is None:
            gen = model.generate(**enc, **kw)
        else:
            with steerer.steer(model, [(items[i].get("src"), items[i]["tgt"]) for i in b]):
                gen = model.generate(**enc, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j, i in enumerate(b):
            out[i] = tok.decode(new[j], skip_special_tokens=True).strip()
        if progress:
            progress(min(s + batch_size, len(order)), len(order))
    return out
