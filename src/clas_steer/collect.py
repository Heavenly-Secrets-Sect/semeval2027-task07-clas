"""Activation statistics from parallel FLORES sentences.

For every language: token-weighted mean of the residual stream at EVERY layer (DiffMean source);
for the content subspace: per-sentence means averaged over languages (parallel sentences share
meaning, so what is left after averaging languages is language-free content);
for the gate: a linear language-ID probe per requested layer, fitted on sampled token states.
The first real token of each sentence (attention sink, massive norm) is excluded from all stats.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .model import encode, get_layers, model_device
from .probe import fit_probe


class LangStats:
    def __init__(self, codes, lang_mean, lang_tokens, sem_mean, probes, meta, norm_stats=None):
        self.codes = list(codes)
        self.norm_stats = norm_stats    # {"median": [L], "mean": [L]} per-token residual L2 norm (C3: alpha = ratio x median)
        self.lang_mean = lang_mean      # [nl, L, d] fp32
        self.lang_tokens = lang_tokens  # [nl]
        self.sem_mean = sem_mean        # [n_sent, L, d] fp32, mean over languages of sentence means
        self.probes = probes            # {layer: {"W","b","acc_val",...}}
        self.meta = meta
        self._basis: dict = {}

    def layer_norm(self, layer: int, kind: str = "median") -> float:
        if not self.norm_stats:
            raise ValueError("stats were collected without token norms (pre-C3 cache): delete cache/stats.pt")
        return float(self.norm_stats[kind][layer])

    @property
    def n_layers(self):
        return self.lang_mean.shape[1]

    def idx(self, code):
        return self.codes.index(code)

    def mu(self, code, layer):
        return self.lang_mean[self.idx(code), layer]

    def mu_rest(self, code, layer, exclude=()):
        keep = [i for i, c in enumerate(self.codes) if c != code and c not in exclude]
        return self.lang_mean[keep, layer].mean(0)

    def basis(self, layer: int, k: int) -> torch.Tensor:
        """Top-k PCs [k,d] of the language-averaged sentence means at `layer` (content subspace)."""
        key = (layer, k)
        if key not in self._basis:
            X = self.sem_mean[:, layer]
            X = X - X.mean(0, keepdim=True)
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
            self._basis[key] = Vh[:k].contiguous()
        return self._basis[key]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"codes": self.codes, "lang_mean": self.lang_mean, "lang_tokens": self.lang_tokens,
                    "sem_mean": self.sem_mean, "probes": self.probes, "meta": self.meta,
                    "norm_stats": self.norm_stats}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(d["codes"], d["lang_mean"], d["lang_tokens"], d["sem_mean"], d["probes"], d["meta"],
                   d.get("norm_stats"))


@torch.no_grad()
def collect_stats(model, tok, sentences: dict, probe_layers=(), n_sent: int = 256, max_len: int = 64,
                  batch_size: int = 32, probe_tokens_per_sent: int = 6, probe_steps: int = 150,
                  seed: int = 0, log=print, meta=None) -> LangStats:
    """sentences: {code: [str,...]} parallel across codes (same order). Uses the first n_sent."""
    codes = list(sentences)
    layers = get_layers(model)
    L = len(layers)
    d = model.config.get_text_config().hidden_size if hasattr(model.config, "get_text_config") else model.config.hidden_size
    dev = model_device(model)
    tok.padding_side = "right"
    g = torch.Generator().manual_seed(seed)
    state = {"mask": None, "sent": None, "samples": {}}

    lang_sum = torch.zeros(len(codes), L, d, dtype=torch.float64)
    lang_cnt = torch.zeros(len(codes), dtype=torch.float64)
    sem_sum = torch.zeros(n_sent, L, d, dtype=torch.float32)
    probe_X = {l: [] for l in probe_layers}
    probe_y = {l: [] for l in probe_layers}
    cur = {"li": 0, "off": 0}
    norm_vals = [[] for _ in range(L)]                        # per-token residual norms (sink excluded), fp16 on CPU

    def make_hook(li):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            m = state["mask"].to(h.device)                    # [B,S] float
            hf = h.float()
            ssum = (hf * m[..., None]).sum(1)                 # [B,d]
            cnt = m.sum(1).clamp_min(1)
            state["sent"][:, li] = (ssum / cnt[:, None]).cpu()
            nrm = hf.norm(dim=-1)                              # [B,S]
            norm_vals[li].append(nrm[m > 0].half().cpu())
            if li in probe_X:
                B, S = m.shape
                k = min(probe_tokens_per_sent, S)
                pos = torch.multinomial(m.cpu() + 1e-9, k, replacement=False, generator=g)
                rows = torch.arange(B)[:, None].expand(-1, k)
                sel = m.cpu()[rows, pos] > 0
                feats = hf.cpu()[rows, pos][sel]
                state["samples"][li] = feats.half()
                state["samples_sel"] = sel
        return hook

    handles = [layers[l].register_forward_hook(make_hook(l)) for l in range(L)]
    try:
        for ci, c in enumerate(codes):
            sents = sentences[c][:n_sent]
            for s in range(0, len(sents), batch_size):
                chunk = sents[s:s + batch_size]
                enc = encode(tok, chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                am = enc["attention_mask"].clone().float()
                first = am.argmax(1)  # first real token (right padding => 0, kept general)
                m = am.clone()
                m[torch.arange(m.shape[0]), first] = 0.0      # drop attention sink
                if m.sum() == 0:
                    continue
                state["mask"] = m
                state["sent"] = torch.zeros(len(chunk), L, d)
                state["samples"] = {}
                model(**{k: v.to(dev) for k, v in enc.items()})
                lang_sum[ci] += (state["sent"].double() * m.sum(1).clamp_min(1)[:, None, None].double()).sum(0)
                lang_cnt[ci] += float(m.sum())
                sem_sum[s:s + len(chunk)] += state["sent"]
                for l in probe_X:
                    f = state["samples"][l]
                    probe_X[l].append(f)
                    probe_y[l].append(torch.full((f.shape[0],), ci, dtype=torch.long))
            log(f"collected {c}: {int(lang_cnt[ci])} tokens")
    finally:
        for h in handles:
            h.remove()

    lang_mean = (lang_sum / lang_cnt[:, None, None]).float()
    norm_stats = {"median": [], "mean": [], "p90": []}
    for li in range(L):
        v = torch.cat(norm_vals[li]).float() if norm_vals[li] else torch.zeros(1)
        norm_stats["median"].append(float(v.median()))
        norm_stats["mean"].append(float(v.mean()))
        norm_stats["p90"].append(float(torch.quantile(v[: 2_000_000], 0.9)))
    sem_mean = sem_sum / len(codes)
    probes = {}
    for l in probe_X:
        X = torch.cat(probe_X[l]); y = torch.cat(probe_y[l])
        dv = "cuda" if torch.cuda.is_available() else "cpu"
        p = fit_probe(X, y, len(codes), steps=probe_steps, seed=seed, device=dv)
        probes[l] = p
        log(f"probe layer {l}: val acc {p['acc_val']:.3f} (n={X.shape[0]})")
    m = {"n_sent": n_sent, "max_len": max_len, "d": d, "L": L}
    m.update(meta or {})
    return LangStats(codes, lang_mean, lang_cnt.long(), sem_mean, probes, m, norm_stats)
