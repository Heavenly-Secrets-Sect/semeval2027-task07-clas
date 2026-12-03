"""Residual-stream steering hooks: DiffMean, probe-gated alpha, content-orthogonal projection.

Everything is a plain torch forward hook on decoder layers (no model patching, no vLLM), so it is
architecture-agnostic and dtype-safe: the maths runs in fp32 and the result is cast back to the
layer dtype (fp16 results are clamped to the finite range).

Organizers' DiffMean (CLaS-Bench, reproduced as `mode="pair"`, `unit_norm=True`, `gate=False`):
    v_l = unit(mu_target,l - mu_source,l);   h_l <- h_l + alpha * v_l   at EVERY position of layer l.
Our additions (each switchable):
  * orth_k   : remove the component of v along the top-k content PCs (parallel-sentence subspace).
  * gate     : per-position alpha_t = alpha * (floor + (1-floor) * (1 - p_target(h_t))^power), where
               p_target is a linear language-ID probe on the hidden state at the hooked layer.
  * ablate_src: directional ablation of the source-language direction from h (strength abl_beta).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import zlib
from typing import Optional

import torch

from .model import get_layers


@dataclass
class SteerConfig:
    layers: list = field(default_factory=lambda: [20])
    alpha: float = 5.0
    mode: str = "pair"            # pair: mu_t - mu_src (organizers) | vs_rest: mu_t - mean(other langs)
    unit_norm: bool = True
    positions: str = "all"        # all | prompt (prefill only) | generated (decode only)
    orth_k: int = 0               # 0 = off
    gate: bool = False
    gate_floor: float = 0.1
    gate_power: float = 1.0
    gate_temp: float = 1.0
    ablate_src: bool = False
    abl_beta: float = 1.0
    seed: int = 0                 # only for mode="random" (control: random unit direction at matched norm)

    def tag(self) -> str:
        t = f"dm_L{'-'.join(map(str, self.layers))}_a{self.alpha:g}"
        if self.mode == "random": t += f"_rand{self.seed}"
        elif self.mode != "pair": t += f"_{self.mode}"
        if not self.unit_norm: t += "_raw"
        if self.positions != "all": t += f"_{self.positions}"
        if self.orth_k: t += f"_orth{self.orth_k}"
        if self.gate: t += f"_gate{self.gate_floor:g}"
        if self.ablate_src: t += f"_abl{self.abl_beta:g}"
        return t

    def to_dict(self):
        return asdict(self)


def build_vector(stats, cfg: SteerConfig, layer: int, src: Optional[str], tgt: str) -> torch.Tensor:
    """Steering vector at `layer` for (src -> tgt), fp32 [d]."""
    mt = stats.mu(tgt, layer)
    if cfg.mode == "pair":
        if src is None:
            raise ValueError("mode=pair needs the source language; use mode=vs_rest when it is unknown")
        v = mt - stats.mu(src, layer)
    elif cfg.mode == "vs_rest":
        v = mt - stats.mu_rest(tgt, layer)
    elif cfg.mode == "random":   # control: a fixed random direction per (seed, layer, src, tgt), same norm after unit_norm
        g = torch.Generator().manual_seed(zlib.crc32(f"{cfg.seed}|{layer}|{src}|{tgt}".encode()))
        v = torch.randn(mt.shape[-1], generator=g, dtype=torch.float32)
    else:
        raise ValueError(cfg.mode)
    if cfg.orth_k > 0:
        U = stats.basis(layer, cfg.orth_k)           # [k,d] orthonormal rows
        v = v - U.T @ (U @ v)
    if cfg.unit_norm:
        v = v / (v.norm() + 1e-8)
    return v


def source_direction(stats, layer: int, src: str) -> torch.Tensor:
    s = stats.mu(src, layer) - stats.mu_rest(src, layer)
    return s / (s.norm() + 1e-8)


class _NullController:
    def group_key(self, item): return None
    def set_batch(self, items): pass
    def attach(self, model): return self
    def detach(self): pass
    trace: list = []


class SteeringController:
    """Attach with `with ctrl.attach(model):` or attach()/detach(). Call set_batch(items) before each
    generate(); items carry 'src' and 'tgt' codes (one per row)."""

    def __init__(self, stats, cfg: SteerConfig, record_trace: bool = False):
        self.stats, self.cfg, self.record = stats, cfg, record_trace
        self.handles = []
        self.rows = {}          # layer -> dict(vec [B,d], abl [B,d] | None, tgt_idx [B])
        self.trace = []         # list of dict(step, p_tgt [B] cpu, gate [B] cpu)
        self._step = 0
        self._cache = {}
        self.scope = "all"      # set to "none" by a dual-stream decode loop (C3 combo arms); "all"/"last" = active
        self.calls = 0
        for l in cfg.layers:
            if (cfg.gate or record_trace) and l not in stats.probes:
                raise ValueError(f"no language-ID probe fitted for layer {l}; add it to probe_layers")

    def group_key(self, item):
        return None

    # -- batch setup ---------------------------------------------------------------------------
    def _vec(self, layer, src, tgt):
        k = (layer, src if self.cfg.mode in ("pair", "random") else None, tgt)
        if k not in self._cache:
            self._cache[k] = build_vector(self.stats, self.cfg, layer, src, tgt)
        return self._cache[k]

    def set_batch(self, items):
        self._step = 0
        self._cur = {}
        for l in self.cfg.layers:
            vec = torch.stack([self._vec(l, it.get("src"), it["tgt"]) for it in items])
            abl = None
            if self.cfg.ablate_src:
                abl = torch.stack([source_direction(self.stats, l, it["src"]) for it in items])
            tg = torch.tensor([self.stats.idx(it["tgt"]) for it in items])
            self._cur[l] = {"vec": vec, "abl": abl, "tgt": tg}
        self._dev = {}

    def _on(self, layer, device):
        k = (layer, device)
        if k not in self._dev:
            r = self._cur[layer]
            p = self.stats.probes.get(layer)
            self._dev[k] = {
                "vec": r["vec"].to(device), "tgt": r["tgt"].to(device),
                "abl": None if r["abl"] is None else r["abl"].to(device),
                "W": None if p is None else p["W"].to(device), "b": None if p is None else p["b"].to(device)}
        return self._dev[k]

    # -- hook ----------------------------------------------------------------------------------
    def _make_hook(self, layer):
        cfg = self.cfg

        def hook(mod, args, out):
            if self.scope == "none":
                return None
            self.calls += 1
            is_t = isinstance(out, tuple)
            h = out[0] if is_t else out
            B, S, _ = h.shape
            decode = S == 1
            r = self._on(layer, h.device)
            if r["vec"].shape[0] != B:
                raise RuntimeError(f"batch rows {r['vec'].shape[0]} != hidden batch {B}")
            hf = h.float()
            p_t = None
            if r["W"] is not None and (cfg.gate or self.record):
                logits = (hf @ r["W"] + r["b"]) / cfg.gate_temp
                p = torch.softmax(logits, -1)
                p_t = p.gather(-1, r["tgt"][:, None, None].expand(B, S, 1)).squeeze(-1)  # [B,S]
            apply = (cfg.positions == "all" or (cfg.positions == "prompt" and not decode)
                     or (cfg.positions == "generated" and decode))
            new = hf
            if apply:
                if cfg.gate:
                    g = cfg.gate_floor + (1 - cfg.gate_floor) * (1 - p_t).clamp(0, 1) ** cfg.gate_power
                    delta = (cfg.alpha * g)[..., None] * r["vec"][:, None, :]
                else:
                    g = None
                    delta = cfg.alpha * r["vec"][:, None, :]
                if r["abl"] is not None:
                    coef = (hf * r["abl"][:, None, :]).sum(-1, keepdim=True)
                    new = new - cfg.abl_beta * coef * r["abl"][:, None, :]
                new = new + delta
            else:
                g = None
            if self.record and layer == cfg.layers[0] and p_t is not None:
                self.trace.append({"step": self._step, "p_tgt": p_t[:, -1].detach().cpu(),
                                   "gate": None if g is None else g[:, -1].detach().cpu()})
                self._step += 1
            if h.dtype == torch.float16:
                new = new.clamp(-65000.0, 65000.0)
            new = new.to(h.dtype)
            return (new,) + tuple(out[1:]) if is_t else new
        return hook

    def attach(self, model):
        layers = get_layers(model)
        self.handles = [layers[l].register_forward_hook(self._make_hook(l)) for l in self.cfg.layers]
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.detach()
