"""LAPE baseline (language-activation probability entropy), re-implemented from the organizers'
CLaS-Bench code (identification/lape_identify.py + 3-lape_generate.py, MIT):
  1. per language and MLP neuron: P(act_fn(gate) > 0) and mean activation over tokens;
  2. entropy of the normalised probabilities across languages; keep neurons that fire often for some
     language (> filter quantile), take the lowest-entropy `top_rate` fraction;
  3. a neuron belongs to language X if its probability for X exceeds the activation-bar quantile;
  4. intervention (target only, 'additive'): act[:, :, idx] += strength * (mean_act_target - mean_act_others).
"""
from __future__ import annotations

import torch

from .model import encode, get_layers, model_device


@torch.no_grad()
def collect_lape(model, tok, sentences: dict, n_sent=256, max_len=64, batch_size=32, log=print) -> dict:
    codes = list(sentences)
    layers = get_layers(model)
    L = len(layers)
    I = layers[0].mlp.act_fn  # noqa: F841 (existence check)
    inter = model.config.get_text_config().intermediate_size
    over = torch.zeros(L, inter, len(codes), dtype=torch.float64)
    asum = torch.zeros(L, inter, len(codes), dtype=torch.float64)
    cnt = torch.zeros(len(codes), dtype=torch.float64)
    st = {"mask": None, "ci": 0}

    def mk(li):
        def hook(mod, args, out):
            m = st["mask"].to(out.device)[..., None]
            a = out.float()
            over[li, :, st["ci"]] += ((a > 0) & (m > 0)).sum((0, 1)).double().cpu()
            asum[li, :, st["ci"]] += (a * m).sum((0, 1)).double().cpu()
        return hook

    hs = [layers[l].mlp.act_fn.register_forward_hook(mk(l)) for l in range(L)]
    tok.padding_side = "right"
    dev = model_device(model)
    try:
        for ci, c in enumerate(codes):
            st["ci"] = ci
            sents = sentences[c][:n_sent]
            for s in range(0, len(sents), batch_size):
                enc = encode(tok, sents[s:s + batch_size], return_tensors="pt", padding=True, truncation=True,
                          max_length=max_len)
                m = enc["attention_mask"].clone().float()
                m[torch.arange(m.shape[0]), m.argmax(1)] = 0.0
                st["mask"] = m
                model(**{k: v.to(dev) for k, v in enc.items()})
                cnt[ci] += float(m.sum())
            log(f"lape stats {c}")
    finally:
        for h in hs:
            h.remove()
    return {"codes": codes, "over": (over / cnt).float(), "mean_act": (asum / cnt).float()}


def select_neurons(lstats: dict, top_rate: float = 0.03, filter_rate: float = 0.95,
                   bar_rate: float = 0.95) -> dict:
    """-> {code: [LongTensor idx per layer]} and boost {code: [FloatTensor per layer]}."""
    probs = lstats["over"]                       # [L,I,nl]
    L, I, nl = probs.shape
    norm = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
    ent = -(norm * torch.where(norm > 0, norm.log(), torch.zeros_like(norm))).sum(-1)  # [L,I]
    flat = probs.flatten()
    k = lambda q: flat.kthvalue(max(1, round(len(flat) * q))).values.item()  # noqa: E731
    thr = k(filter_rate)
    ent[(probs > thr).sum(-1) == 0] = float("inf")
    n_sel = round(ent.numel() * top_rate)
    _, index = ent.flatten().topk(n_sel, largest=False)
    row, col = index // I, index % I
    sel = probs[row, col]                        # [n,nl]
    bar = k(bar_rate)
    out, boost = {}, {}
    for li, code in enumerate(lstats["codes"]):
        keep = sel[:, li] > bar
        r, c = row[keep], col[keep]
        out[code] = [c[r == l].sort().values for l in range(L)]
        ma = lstats["mean_act"]
        others = [j for j in range(nl) if j != li]
        boost[code] = [(ma[l, out[code][l], li] - ma[l][out[code][l]][:, others].mean(-1)) for l in range(L)]
    return {"idx": out, "boost": boost}


class LapeController:
    def __init__(self, selection: dict, strength: float = 1.0, layers=None):
        self.sel, self.strength, self.layers, self.handles = selection, strength, layers, []
        self.tgt = None
        self.trace = []

    def tag(self):
        return f"lape_s{self.strength:g}"

    def group_key(self, item):
        return item["tgt"]

    def set_batch(self, items):
        self.tgt = items[0]["tgt"]

    def _hook(self, l):
        def hook(mod, args, out):
            idx = self.sel["idx"][self.tgt][l]
            if idx.numel() == 0:
                return out
            b = self.sel["boost"][self.tgt][l].to(out.device, torch.float32)
            new = out.float()
            new[..., idx.to(out.device)] += self.strength * b
            if out.dtype == torch.float16:
                new = new.clamp(-65000.0, 65000.0)
            return new.to(out.dtype)
        return hook

    def attach(self, model):
        ls = get_layers(model)
        rng = self.layers if self.layers is not None else range(len(ls))
        self.handles = [ls[l].mlp.act_fn.register_forward_hook(self._hook(l)) for l in rng]
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    __enter__ = lambda self: self  # noqa: E731
    def __exit__(self, *a): self.detach()
