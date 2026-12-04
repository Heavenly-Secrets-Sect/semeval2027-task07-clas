"""C2: Fox-style decision-step steering (head diagnosis + decision-critical steps + conflict-gated mixing).

Analogy, NOT a port. Fox (Yu et al., ICML 2026) targets object hallucination in vision-language models:
it scores attention heads by their attention to the system prompt and image tokens, saturates their
attention logits, and fuses an observed and an intervened branch with a truncated-JSD weight. Here the
"shortcut" is the default (English) language of the model and the intervention is language steering.
Fox's "logit saturation" depends on softmax rounding in finite precision; we do NOT copy that. The head
intervention is an explicit, exact attention-logit scale on the selected heads (q <- beta * q, which
scales that head's pre-softmax logits by beta; beta=0 gives uniform attention over the visible keys).

Three independent switches (all internal hooks; no target-language text is ever put into the prompt):
  * heads : unsupervised head score (see `score_heads`) picks the heads that most favour the default
            language at the decision step; only those heads get the attention-logit scale.
  * steps : the intervention (residual DiffMean delta and head scale) is active only at the decision
            steps: the last prompt position (it produces generated token 1) and the next K-1 decode
            steps. After the window the model decodes freely with the cache it built.
  * gate  : during the active window both the original and the intervened next-token distributions are
            computed (two KV streams); the truncated JSD d in [0,1] between them sets
            lambda = lam_min + (1-lam_min) * (1 - exp(-d / tau)) and the next token is
            argmax((1-lambda) * logp_orig + lambda * logp_int)  (log-space interpolation).
            Fox uses z_obs + lambda * z_do with lambda = alpha below a JSD threshold and = d above it;
            ours is a smooth variant and is a design choice, not a replication.
Greedy decoding only (as C1); randomness enters through the seeded calibration sample of the head score.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch

from .model import chat_text, encode, get_layers, model_device
from .steer import SteerConfig, build_vector

LN2 = math.log(2.0)


# --------------------------------------------------------------------------------------------------
@dataclass
class Arm:
    name: str
    family: str                  # name without the seed: arms of one family are averaged over seeds
    alpha: float                 # residual DiffMean strength (0 = no residual delta)
    heads: bool = False
    beta: float = 1.0            # attention-logit scale on selected heads
    steps_k: int = 0             # 0 = all steps; K>0 = decision window of K generated tokens
    gate: bool = False
    tau: float = 0.15
    lam_min: float = 0.1
    seed: Optional[int] = None   # seed of the head calibration sample (only meaningful with heads)
    layer: int = -1              # layer of the residual DiffMean delta

    def to_dict(self):
        return asdict(self)


def truncated_jsd(logp_a: torch.Tensor, logp_b: torch.Tensor, k: int = 20) -> torch.Tensor:
    """Truncated Jensen-Shannon divergence per row, normalised to [0,1] (divided by ln 2).
    Both distributions are restricted to the union of their top-k tokens and renormalised there."""
    pa, pb = logp_a.exp(), logp_b.exp()
    k = min(k, pa.shape[-1])
    mask = torch.zeros_like(pa, dtype=torch.bool)
    mask.scatter_(-1, pa.topk(k, -1).indices, True)
    mask.scatter_(-1, pb.topk(k, -1).indices, True)
    pa = (pa * mask).clamp_min(0)
    pb = (pb * mask).clamp_min(0)
    pa = pa / pa.sum(-1, keepdim=True).clamp_min(1e-12)
    pb = pb / pb.sum(-1, keepdim=True).clamp_min(1e-12)
    m = 0.5 * (pa + pb)

    def kl(p, q):
        return torch.where(p > 0, p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log()), torch.zeros_like(p)).sum(-1)

    return (0.5 * kl(pa, m) + 0.5 * kl(pb, m)).clamp(0.0, LN2) / LN2


def gate_lambda(d: torch.Tensor, tau: float, lam_min: float) -> torch.Tensor:
    """Weight of the intervened distribution; grows with the conflict d in [0,1]."""
    return lam_min + (1.0 - lam_min) * (1.0 - torch.exp(-d / max(tau, 1e-6)))


def mix_logp(logp_o: torch.Tensor, logp_i: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    return (1.0 - lam)[:, None] * logp_o + lam[:, None] * logp_i


def scope_for(arm: Arm, step: int, stream: str) -> str:
    """Where the intervention is applied in forward number `step` (0 = prefill) of `stream`
    ('int' intervened | 'orig'). Returns none | last | all."""
    if stream == "orig":
        return "none"
    if arm.steps_k <= 0:
        return "all"
    if step == 0:
        return "last"
    return "all" if step < arm.steps_k else "none"


def dual_stream_active(arm: Arm, step: int) -> bool:
    return arm.gate and (arm.steps_k <= 0 or step < arm.steps_k)


# --------------------------------------------------------------------------------------------------
def _attn_module(layer):
    for n in ("self_attn", "attn", "attention"):
        if hasattr(layer, n):
            return getattr(layer, n)
    raise RuntimeError("cannot find the attention module of a decoder layer")


def _n_heads(model) -> tuple:
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    H = cfg.num_attention_heads
    dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    return H, dh


class DecisionController:
    """Hooks for residual delta (per layer output) and head attention-logit scale (q_proj output).
    The generation loop sets `scope` before every forward; the hooks read it."""

    def __init__(self, stats, arm: Arm, layer: int, heads: Optional[list] = None, base_cfg: Optional[SteerConfig] = None):
        self.stats, self.arm, self.layer = stats, arm, layer
        self.heads = sorted({(int(l), int(h)) for l, h in (heads or [])})
        self.cfg = base_cfg or SteerConfig(layers=[layer], alpha=arm.alpha)
        self.scope = "none"
        self.handles = []
        self._cache = {}
        self._vec = None
        self._dev = {}
        self.calls = {"delta": 0, "q": 0}
        self._by_layer = {}
        for l, h in self.heads:
            self._by_layer.setdefault(l, []).append(h)

    def set_batch(self, items):
        self._dev = {}
        self._vec = torch.stack([self._vec_for(it.get("src"), it["tgt"]) for it in items])

    def _vec_for(self, src, tgt):
        k = (src, tgt)
        if k not in self._cache:
            self._cache[k] = build_vector(self.stats, self.cfg, self.layer, src, tgt)
        return self._cache[k]

    def _delta_hook(self):
        def hook(mod, args, out):
            if self.scope == "none" or self.arm.alpha == 0:
                return None
            self.calls["delta"] += 1
            is_t = isinstance(out, tuple)
            h = out[0] if is_t else out
            key = ("vec", h.device)
            if key not in self._dev:
                self._dev[key] = self._vec.to(h.device)
            v = self._dev[key]
            if v.shape[0] != h.shape[0]:
                raise RuntimeError(f"batch rows {v.shape[0]} != hidden batch {h.shape[0]}")
            hf = h.float()
            d = self.arm.alpha * v[:, None, :]
            if self.scope == "last":
                new = hf.clone()
                new[:, -1:, :] = hf[:, -1:, :] + d
            else:
                new = hf + d
            if h.dtype == torch.float16:
                new = new.clamp(-65000.0, 65000.0)
            new = new.to(h.dtype)
            return (new,) + tuple(out[1:]) if is_t else new
        return hook

    def _qhook(self, heads):
        H, dh = self._H, self._dh

        def hook(mod, args, out):
            if self.scope == "none" or self.arm.beta == 1.0:
                return None
            self.calls["q"] += 1
            B, S, _ = out.shape
            q = out.view(B, S, H, dh)
            sc = torch.ones(H, device=out.device, dtype=out.dtype)
            sc[heads] = self.arm.beta
            if self.scope == "last":
                new = q.clone()
                new[:, -1:] = q[:, -1:] * sc[None, None, :, None]
            else:
                new = q * sc[None, None, :, None]
            return new.view(B, S, H * dh)
        return hook

    def attach(self, model):
        layers = get_layers(model)
        self._H, self._dh = _n_heads(model)
        self.handles = []
        if self.arm.alpha != 0:
            self.handles.append(layers[self.layer].register_forward_hook(self._delta_hook()))
        if self.arm.heads and self.arm.beta != 1.0:
            for l, hs in self._by_layer.items():
                q = _attn_module(layers[l]).q_proj
                self.handles.append(q.register_forward_hook(self._qhook(hs)))
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.detach()


# --------------------------------------------------------------------------------------------------
def _logits_kw(model) -> dict:
    import inspect
    ps = inspect.signature(model.forward).parameters
    if "logits_to_keep" in ps:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in ps:
        return {"num_logits_to_keep": 1}
    return {}


def _eos_ids(model, tok) -> set:
    ids = set()
    g = getattr(model, "generation_config", None)
    e = getattr(g, "eos_token_id", None)
    for x in ([e] if isinstance(e, int) else (e or [])):
        ids.add(int(x))
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    return ids


@torch.no_grad()
def generate_decision(model, tok, items: list, ctrl: Optional[DecisionController], arm: Arm,
                      max_new_tokens: int = 96, batch_size: int = 16, trace: Optional[list] = None,
                      progress=None) -> list:
    """Greedy batched generation with the arm's intervention. `ctrl=None` means no intervention (plain
    loop; used by the smoke gate to compare against HF generate). Returns decoded strings in order.
    Rows keep their left padding; position ids are rebuilt from the attention mask."""
    tok.padding_side = "left"
    dev = model_device(model)
    texts = [chat_text(tok, it["prompt"]) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(texts[i]))
    out = [""] * len(items)
    eos = _eos_ids(model, tok)
    kw = _logits_kw(model)
    pad = tok.pad_token_id
    rep = float(getattr(getattr(model, "generation_config", None), "repetition_penalty", None) or 1.0)   # Qwen2.5-Instruct ships 1.05; model.generate applies it even when greedy
    done = 0
    for s in range(0, len(order), batch_size):
        b = order[s:s + batch_size]
        enc = encode(tok, [texts[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        ids, am = enc["input_ids"], enc["attention_mask"]
        B = ids.shape[0]
        if ctrl is not None:
            ctrl.set_batch([items[i] for i in b])
        pos = (am.cumsum(-1) - 1).clamp_min(0)
        last_pos = pos[:, -1:]

        st = {"seen": None}   # tokens already in the prompt or generated, for HF's repetition penalty

        def fwd(inp, mask, posids, cache, scope):
            if ctrl is not None:
                ctrl.scope = scope
            o = model(input_ids=inp, attention_mask=mask, position_ids=posids, past_key_values=cache,
                      use_cache=True, **kw)
            if ctrl is not None:
                ctrl.scope = "none"
            lg = o.logits[:, -1].float().to(dev)   # logits sit on the last GPU (device_map=auto)
            if rep != 1.0:   # same rule as transformers' RepetitionPenaltyLogitsProcessor, on raw logits before softmax
                if st["seen"] is None:
                    st["seen"] = torch.zeros(lg.shape, dtype=torch.bool, device=dev).scatter_(1, ids, True)
                lg = torch.where(st["seen"], torch.where(lg < 0, lg * rep, lg / rep), lg)
            return lg.log_softmax(-1), o.past_key_values

        cache_i, cache_o = None, None
        gen = torch.full((B, max_new_tokens), pad, dtype=torch.long, device=dev)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        inp, mask, posids = ids, am, pos
        dual = False
        for step in range(max_new_tokens):
            use_dual = ctrl is not None and dual_stream_active(arm, step)
            sc_i = scope_for(arm, step, "int") if ctrl is not None else "none"
            lp_i, cache_i = fwd(inp, mask, posids, cache_i, sc_i)
            if use_dual:
                if cache_o is None and step > 0:
                    raise RuntimeError("dual stream cannot start after the prefill")
                lp_o, cache_o = fwd(inp, mask, posids, cache_o, "none")
                d = truncated_jsd(lp_o, lp_i)
                lam = gate_lambda(d, arm.tau, arm.lam_min)
                lp = mix_logp(lp_o, lp_i, lam)
                if trace is not None:
                    live = ~finished
                    if bool(live.any()):
                        trace.append({"step": step, "jsd": float(d[live].mean()), "lam": float(lam[live].mean()),
                                      "n": int(live.sum())})
            else:
                cache_o = None          # window over (or no gate): continue the intervened stream only
                lp = lp_i
            nxt = lp.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, pad), nxt)
            gen[:, step] = nxt
            if st["seen"] is not None:
                st["seen"].scatter_(1, nxt[:, None], True)
            finished = finished | torch.isin(nxt, torch.tensor(sorted(eos), device=dev))
            if bool(finished.all()):
                break
            inp = nxt[:, None]
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=dev)], 1)
            last_pos = last_pos + 1
            posids = last_pos
        for j, i in enumerate(b):
            out[i] = tok.decode(gen[j], skip_special_tokens=True).strip()
        done += len(b)
        if progress:
            progress(done, len(items))
    return out


# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def score_heads(model, tok, prompts: list, stats, default_lang: str = "en", layer_min_frac: float = 0.4,
                batch_size: int = 8) -> dict:
    """Unsupervised head score at the decision step (no compliance or judge labels are used).

    For every attention head (l, h) in layers >= layer_min_frac * L: its contribution to the residual
    stream at the LAST prompt position (the position that produces generated token 1), c = W_O[:, h] z_h,
    is projected on u_l = unit(mu_default,l - mean_other,l), the default-language direction from the
    FLORES language means. Score = mean(c . u) / std(c . u) over the calibration prompts (an effect size,
    so layers with large residual norms are not favoured). Heads with positive score favour the default
    language. Heuristic stand-in for Fox's system-prompt/vision attention score; its validity for
    language is unverified. Requires un-quantised o_proj weights."""
    layers = get_layers(model)
    L_ = len(layers)
    H, dh = _n_heads(model)
    lo = int(layer_min_frac * L_)
    dev = model_device(model)
    tok.padding_side = "left"
    sums, sqs, cnt = {}, {}, 0
    state = {}
    handles = []
    u = {}
    for l in range(lo, L_):
        d = stats.mu(default_lang, l) - stats.mu_rest(default_lang, l)
        u[l] = (d / (d.norm() + 1e-8)).float()

    def make(l):
        def pre(mod, args):
            z = args[0][:, -1, :].float()                                   # [B, H*dh]
            W = mod.weight.float()                                          # [d, H*dh]
            ul = u[l].to(W.device)
            # c_h . u = z_h . (W_h^T u): one matmul, no [B,H,d] tensor
            proj = (W.T @ ul).view(H, dh)                                   # [H, dh]
            s = (z.view(-1, H, dh) * proj[None].to(z.device)).sum(-1)       # [B, H]
            state[l] = s.cpu()
        return pre

    for l in range(lo, L_):
        handles.append(_attn_module(layers[l]).o_proj.register_forward_pre_hook(make(l)))
    try:
        for s0 in range(0, len(prompts), batch_size):
            chunk = [chat_text(tok, p) for p in prompts[s0:s0 + batch_size]]
            enc = encode(tok, chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos,
                  use_cache=False, **_logits_kw(model))
            for l in range(lo, L_):
                s = state[l]
                sums[l] = sums.get(l, 0) + s.sum(0)
                sqs[l] = sqs.get(l, 0) + (s ** 2).sum(0)
            cnt += len(chunk)
    finally:
        for h in handles:
            h.remove()
    scores = {}
    for l in range(lo, L_):
        mean = sums[l] / cnt
        var = (sqs[l] / cnt - mean ** 2).clamp_min(1e-12)
        for h in range(H):
            scores[(l, h)] = float(mean[h] / var[h].sqrt())
    return scores


def select_heads(scores: dict, frac: float, min_score: float = 0.0) -> list:
    """Top ceil(frac * n_scored) heads with a score above min_score, as [(layer, head)]."""
    k = max(1, math.ceil(frac * len(scores)))
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
    return [lh for lh, s in top if s > min_score]
