"""Cycle C3: steering selection on the required (gated) models, transfer rows, judge agreement, held-out report.

    python -m clas_steer.stages c3_select --config configs/c3_select.yaml --out OUT --work WORK --session K
    python -m clas_steer.stages c3_report --config configs/c3_report.yaml --out OUT --work WORK --session K

The yaml maps each session to a model and a role:
  select     (c3-r1 s1-s4): access smoke -> stats -> phase A (none, prompt reference, norm-relative DiffMean grid,
             LAPE rates) -> judge -> pin the best DiffMean as `base` (baseline.json) -> phase B (probe gate,
             content-orthogonal, gate+orth, vs_rest, random-direction control, exploratory heads_b0 and
             cgate_t0.05, all at the pinned base) -> judge -> second judge (Qwen3-8B) over every arm.
  agreement  (c3-r1 s5): a fixed spanning set of arms on the dev model, scored by three judges (proxy logit,
             Qwen3-8B logit, Qwen3-8B with explanation = organizers' format) -> judge_agreement.csv (RQ3).
  report     (c3-r2): configs pinned from c3-r1 (fails fast while a pin is missing) on held-out q30-69,
             81 pairs over T1/T2/T3, 384 new tokens, Qwen3-8B judge; one session is a noise rerun.
Every job goes through harness.Ledger (no job starts if it would cross HARD_STOP) and a partial results
zip is written after every job. All interventions are internal hooks; the only prompt that names the target
language is `prompt_ref`, a forbidden upper reference that is never a submission candidate.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import yaml

from . import langs as L
from .access import GatedAccessDenied, banner, candidates, resolve_model, scrub_token, write_access
from .harness import Ledger, SessionTerminated, hard_stop_from_env, install_term_handler, write_partial
from .judge import parse_counts
from .metrics import bootstrap_items, ci, harmonic, kendall_tau, question_counts, weighted_kappa

ROOT = Path(__file__).resolve().parents[2]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _f(x) -> str:
    return f"{x:g}"


class SmokeError(RuntimeError):
    pass


class GenLoadError(SmokeError):
    """The generator could not be loaded at all (unknown architecture, broken files...): try the next fallback."""


class PinMissing(RuntimeError):
    pass


# ================================================================================================
# pure parts: pairs, items, arms (unit-tested)
def make_report_pairs() -> list:
    H, Lo = L.HIGH, L.LOW
    t1 = [("t1", H[i], H[(i + k) % 10]) for k in (1, 2, 3) for i in range(10)]
    t2 = [("t2", H[(i + 3 * k) % 10], Lo[i]) for k in (0, 1, 2) for i in range(10)]
    src3 = ["en", "ar", "zh", "hi", "el", "sw", "vi"]
    t3 = [("t3", s, t) for t in L.T3_TARGETS for s in src3]
    return t1 + t2 + t3


def load_pairs(path=None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "c3_pairs.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["selection"] = [tuple(x) for x in d["selection"]]
    d["report"] = [tuple(x) for x in d["report"]]
    return d


def item_plan(pairs: list, qrange, per_pair: int | None = None, rotate: bool = False, limit_q: int | None = None) -> list:
    """[(track, src, tgt, qid)]. Selection: every pair x every question of qrange (optionally the first limit_q).
    Report (rotate=True): pair j gets per_pair questions q0 + ((per_pair*j + t) mod n)."""
    q0, q1 = int(qrange[0]), int(qrange[1])
    n = q1 - q0
    out = []
    for j, (tr, s, t) in enumerate(pairs):
        if rotate:
            qs = [q0 + ((per_pair * j + k) % n) for k in range(per_pair)]
        else:
            qs = list(range(q0, q1))[: limit_q or n]
        out += [(tr, s, t, q) for q in qs]
    return out


def grid_layers(n_layers: int, fracs) -> list:
    return sorted({min(n_layers - 2, max(1, round(f * n_layers))) for f in fracs})


@dataclass
class C3Arm:
    name: str
    kind: str                      # none | prompt | dm | lape
    role: str = "core"             # core | grid | lape | anchor | confirmatory | control | exploratory | report
    phase: str = "A"
    layer: int | None = None
    ratio: float | None = None     # alpha = ratio x median token norm at `layer` (FLORES, sink excluded)
    alpha: float | None = None     # absolute alpha (anchor arms) or resolved from ratio
    mode: str = "pair"             # pair | vs_rest | random
    orth_k: int = 0
    gate: bool = False             # probe-gated alpha (H1)
    gate_floor: float = 0.1
    heads_beta: float | None = None   # exploratory: attention-logit scale on top heads (C2 heads_b0)
    heads_seed: int | None = None
    cgate_tau: float | None = None    # exploratory: conflict-gated mixing (C2 gate_t0.05)
    cgate_lam_min: float = 0.1
    rand_seed: int = 0
    lape_rate: float = 0.0
    lape_strength: float = 1.0
    family: str = ""

    @property
    def manual(self) -> bool:
        return self.heads_beta is not None or self.cgate_tau is not None

    def to_dict(self):
        return asdict(self)


def dm_arm(name, layer, ratio=None, alpha=None, family=None, **kw) -> C3Arm:
    return C3Arm(name=name, kind="dm", layer=int(layer), ratio=ratio, alpha=alpha, family=family or name, **kw)


def build_select_A(cfg: dict, n_layers: int, anchor=None) -> list:
    g = cfg["grid"]
    layers = grid_layers(n_layers, g["layer_fracs"])
    ratios = list(g["ratios"])
    pri = [r for r in g.get("ratio_priority", ratios) if r in ratios] + [r for r in ratios if r not in g.get("ratio_priority", ratios)]
    rates = [float(r) for r in cfg["lape"]["rates"]]
    first_rate = float(cfg["lape"].get("first", rates[-1]))
    arms = [C3Arm("none", "none"), C3Arm("prompt_ref", "prompt", role="core")]
    arms.append(C3Arm(f"lape_r{_f(first_rate)}", "lape", role="lape", lape_rate=first_rate,
                      lape_strength=float(cfg["lape"].get("strength", 1.0)), family="lape"))
    for r in pri:
        for l in layers:
            arms.append(dm_arm(f"dm_l{l}_r{_f(r)}", l, ratio=float(r), role="grid", family="grid"))
    for r in rates:
        if r != first_rate:
            arms.append(C3Arm(f"lape_r{_f(r)}", "lape", role="lape", lape_rate=r,
                              lape_strength=float(cfg["lape"].get("strength", 1.0)), family="lape"))
    if anchor:
        arms.append(dm_arm(f"anchor_dm_l{anchor['layer']}_a{_f(anchor['alpha'])}", anchor["layer"],
                           alpha=float(anchor["alpha"]), role="anchor"))
    _unique(arms)
    return arms


def build_select_B(cfg: dict, base: C3Arm) -> list:
    """Components at the pinned base (same layer; alpha = base alpha x mult)."""
    c = cfg["components"]
    L_, a = base.layer, float(base.alpha)
    arms = []
    for m in c["gate"]["mults"]:
        arms.append(dm_arm(f"gate_m{_f(m)}", L_, alpha=a * m, ratio=(base.ratio or 0) * m or None, gate=True,
                           gate_floor=c["gate"]["floor"], role="confirmatory", phase="B", family=f"gate_m{_f(m)}"))
    k = int(c["orth_k"])
    arms.append(dm_arm(f"orth_k{k}", L_, alpha=a, ratio=base.ratio, orth_k=k, role="confirmatory", phase="B"))
    for m in c["gate"]["mults"][:1] if not c.get("gate_orth_all_mults") else c["gate"]["mults"]:
        arms.append(dm_arm(f"gate_orth_m{_f(m)}", L_, alpha=a * m, ratio=(base.ratio or 0) * m or None, gate=True,
                           gate_floor=c["gate"]["floor"], orth_k=k, role="confirmatory", phase="B", family=f"gate_orth_m{_f(m)}"))
    if c.get("vs_rest", True):
        arms.append(dm_arm("vs_rest", L_, alpha=a, ratio=base.ratio, mode="vs_rest", role="control", phase="B"))
    for s in c["rand_dir"]["seeds"]:
        arms.append(dm_arm(f"rand_dir_s{s}", L_, alpha=a, ratio=base.ratio, mode="random", rand_seed=int(s),
                           role="control", phase="B", family="rand_dir"))
    hb = c.get("heads")
    if hb:
        for s in hb["seeds"]:
            arms.append(dm_arm(f"heads_b{_f(hb['beta'])}_s{s}", L_, alpha=a, ratio=base.ratio, heads_beta=float(hb["beta"]),
                               heads_seed=int(s), role="exploratory", phase="B", family=f"heads_b{_f(hb['beta'])}"))
    cg = c.get("cgate")
    if cg:
        arms.append(dm_arm(f"cgate_t{_f(cg['tau'])}", L_, alpha=a, ratio=base.ratio, cgate_tau=float(cg["tau"]),
                           cgate_lam_min=float(cg.get("lam_min", 0.1)), role="exploratory", phase="B"))
    _unique(arms)
    return arms


def build_agreement(cfg: dict, n_layers: int) -> list:
    ag = cfg["agreement"]
    l = grid_layers(n_layers, [ag["layer_frac"]])[0]
    arms = [C3Arm("none", "none"), C3Arm("prompt_ref", "prompt")]
    arms += [dm_arm(f"dm_l{l}_r{_f(r)}", l, ratio=float(r), role="grid", family="grid") for r in ag["ratios"]]
    arms += [C3Arm(f"lape_r{_f(r)}", "lape", role="lape", lape_rate=float(r), family="lape") for r in ag["lape_rates"]]
    r0 = float(ag["component_ratio"])
    arms.append(dm_arm(f"gate_l{l}_r{_f(r0)}", l, ratio=r0, gate=True, gate_floor=0.1, role="confirmatory"))
    arms.append(dm_arm(f"orth_l{l}_r{_f(r0)}", l, ratio=r0, orth_k=8, role="confirmatory"))
    arms.append(dm_arm(f"rand_dir_l{l}_r{_f(r0)}_s42", l, ratio=r0, mode="random", rand_seed=42, role="control"))
    _unique(arms)
    return arms


def build_grid_session(cfg: dict, sess: dict) -> list:
    """c3-r1b 'grid' role (no in-session pinning): none + explicit DiffMean points (layer ints x ratios, plus
    `extra_points`), each with an optional probe-gate twin `gate_m<m>_l<L>_r<r>` (same layer/alpha x m), plus
    anchors = c3-r1 points re-run in every session so that rows of different sessions can be compared
    (greedy decoding is deterministic; the pin writer refuses to merge sessions whose anchor moved)."""
    g = sess["grid"]
    pts = [(int(l), float(r)) for l in g.get("layers", []) for r in g.get("ratios", [])]
    pts += [(int(l), float(r)) for l, r in g.get("extra_points", [])]
    anchors = [(int(l), float(r)) for l, r in sess.get("anchors", [])]
    gm = sess.get("gate_twins")             # e.g. {mult: 1.0, floor: 0.1}; None = no twins
    arms = [C3Arm("none", "none")]
    seen = set()
    for (l, r), role in [(x, "anchor") for x in anchors] + [(x, "grid") for x in pts]:
        if (l, r) in seen:
            continue
        seen.add((l, r))
        arms.append(dm_arm(f"dm_l{l}_r{_f(r)}", l, ratio=r, role=role, family="grid"))
        if gm:
            m = float(gm.get("mult", 1.0))
            arms.append(dm_arm(f"gate_m{_f(m)}_l{l}_r{_f(r)}", l, ratio=r * m, gate=True,
                               gate_floor=float(gm.get("floor", 0.1)), role="gate_twin" if role == "grid" else "anchor",
                               family="gate_twin"))
    _unique(arms)
    return arms


def check_pins(pin: dict, key: str):
    need = ["ratio", "lape_rate"]
    miss = [k for k in need if pin.get(k) is None]
    if pin.get("layer") is None and pin.get("layer_frac") is None:
        miss.insert(0, "layer")
    prop = pin.get("proposed")
    if prop is None:
        miss.append("proposed")
    if miss:
        raise PinMissing(f"PIN REQUIRED: fill configs/c3_report.yaml pins.{key}.{miss} from the c3-r1 selection "
                         f"(baseline.json / components.csv of that session) before releasing c3-r2")


def build_report(cfg: dict, pin: dict, n_layers: int, only=None) -> list:
    """Arms of the held-out report from the pinned c3-r1 selection. proposed = {gate_mult: float|null,
    orth: bool, heads: bool, cgate: bool}; with >= 2 components each `proposed_no_<c>` ablation is added."""
    l = int(pin["layer"]) if pin.get("layer") is not None else grid_layers(n_layers, [pin["layer_frac"]])[0]
    r = float(pin["ratio"])
    arms = [C3Arm("none", "none", role="report"), C3Arm("prompt_ref", "prompt", role="report"),
            dm_arm("dm_best", l, ratio=r, role="report"),
            C3Arm("lape_best", "lape", role="report", lape_rate=float(pin["lape_rate"]), family="lape")]
    p = pin.get("proposed") or {}
    comps = {"gate": p.get("gate_mult") is not None, "orth": bool(p.get("orth")), "heads": bool(p.get("heads")),
             "cgate": bool(p.get("cgate"))}
    hb, cg = cfg.get("heads", {}), cfg.get("cgate", {})

    def proposed(name, drop=None):
        on = {k: v and k != drop for k, v in comps.items()}
        m = float(p["gate_mult"]) if on["gate"] else 1.0
        return dm_arm(name, l, ratio=r * m, gate=on["gate"], gate_floor=0.1, orth_k=8 if on["orth"] else 0,
                      heads_beta=float(hb.get("beta", 0.0)) if on["heads"] else None,
                      heads_seed=int(hb.get("seed", 42)) if on["heads"] else None,
                      cgate_tau=float(cg.get("tau", 0.05)) if on["cgate"] else None, role="report")
    if any(comps.values()):
        arms.append(proposed("proposed"))
        if sum(comps.values()) >= 2:
            arms += [proposed(f"proposed_no_{c}", drop=c) for c, v in comps.items() if v]
    arms.append(dm_arm("rand_dir_s42", l, ratio=r, mode="random", rand_seed=42, role="report"))
    arms.append(dm_arm("vs_rest", l, ratio=r, mode="vs_rest", role="report"))
    if only:
        arms = [a for a in arms if a.name in only]
    _unique(arms)
    return arms


def _unique(arms):
    names = [a.name for a in arms]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"duplicate arm names {sorted(dup)}")


def resolve_alpha(arm: C3Arm, norms) -> C3Arm:
    if arm.kind != "dm" or arm.alpha is not None:
        return arm
    return replace(arm, alpha=float(arm.ratio) * float(norms[arm.layer]))


def pick_base(rows: list, grid_names: set) -> dict:
    """Best grid DiffMean by LSS, tie-break compliance then relevance (PROTOCOL)."""
    cand = [r for r in rows if r["arm"] in grid_names]
    if not cand:
        raise RuntimeError("no scored grid arm: cannot pin the baseline")
    return max(cand, key=lambda r: (r["lss"], r["lfs"], r["or"]))


def edge_flags(base: C3Arm, grid: list, floor_layer: int = 2) -> list:
    """Edges of the tried grid. Layer <= floor_layer (2) is the design floor, not an edge: layers 0-1 sit next to
    the embeddings and are never steered."""
    ls = sorted({a.layer for a in grid})
    rs = sorted({a.ratio for a in grid})
    f = []
    if base.layer == ls[0] and base.layer > floor_layer: f.append("lowest_layer")
    if base.layer == ls[-1]: f.append("highest_layer")
    if base.ratio == rs[0]: f.append("smallest_ratio")
    if base.ratio == rs[-1]: f.append("largest_ratio")
    return f


def build_priors(cfg: dict, T: int) -> dict:
    p = dict(cfg["priors"])
    g = float(p["gen_hf_per_item_96"]) * T / 96.0 * (float(p.get("gen_long_factor", 1.0)) if T > 128 else 1.0)
    p[f"gen_hf_{T}"] = g
    p[f"gen_manual_{T}"] = g * float(p.get("manual_factor", 1.25))
    p[f"gen_cgate_{T}"] = g * float(p.get("cgate_factor", 2.2))
    p["judge_logit"] = float(p["judge_logit_per_item"]) * (1.0 if T <= 128 else float(p.get("judge_long_factor", 1.4)))
    p["judge_cot"] = float(p["judge_cot_per_item"])
    return p


def report_estimate(cfg: dict, n_arms: int, n_items: int) -> dict:
    """Session-hour plan of a report session from the priors (measured per-item rates of c3-r1/c3-r1b, scaled to
    max_new_tokens): setup + generation + primary judge = PLANNED work; the secondary judges only run while the
    deadline allows (the ledger never starts a job that crosses HARD_STOP)."""
    T = int(cfg["max_new_tokens"])
    p = build_priors(cfg, T)
    n = n_arms * n_items
    setup = sum(float(p.get(k, 0)) for k in ("download", "load", "smoke", "stats", "lape_stats")) + float(p["download"])  # + judge download
    gen = n * p[f"gen_hf_{T}"]
    j1 = n * p["judge_logit"] + float(p["load"])
    j2 = (n * p["judge_logit"] + float(p["load"]) + float(p["download"])) * len(cfg.get("secondary_judges", []))
    h = lambda x: round(x / 3600, 2)  # noqa: E731
    return {"arms": n_arms, "items": n, "setup_h": h(setup), "gen_h": h(gen), "judge_primary_h": h(j1),
            "planned_h": h(setup + gen + j1), "judge_secondary_h": h(j2), "total_h": h(setup + gen + j1 + j2)}


def gen_kind(arm: C3Arm, T: int) -> str:
    if arm.cgate_tau is not None:
        return f"gen_cgate_{T}"
    return f"gen_manual_{T}" if arm.manual else f"gen_hf_{T}"


# ================================================================================================
# GPU parts (verified on Kaggle by the smoke gate)
class Combo:
    """SteeringController (residual delta, probe gate, orth, vs_rest, random) + optional DecisionController
    (head q-scale only, alpha 0) behind one `scope` switch, for the manual (dual-stream) decode loop."""

    def __init__(self, steer, dec=None):
        self.parts = [c for c in (steer, dec) if c is not None]
        self.steer, self.dec = steer, dec
        self._scope = "none"

    @property
    def scope(self):
        return self._scope

    @scope.setter
    def scope(self, v):
        self._scope = v
        for c in self.parts:
            c.scope = v

    @property
    def calls(self):
        return {"delta": self.steer.calls if self.steer else 0, "q": self.dec.calls["q"] if self.dec else 0}

    def set_batch(self, items):
        for c in self.parts:
            c.set_batch(items)

    def attach(self, model):
        for c in self.parts:
            c.attach(model)
        return self

    def detach(self):
        for c in self.parts:
            c.detach()


def _models_cls():
    from .model import load_model
    from .stages import Models

    class C3Models(Models):
        def get2(self, path, quant, dtype):
            key = (path, quant, dtype)
            if self.key != key:
                self.free()
                log(f"loading {path} quant={quant} dtype={dtype}")
                self.m = load_model(path, dtype, quant, device=self.cfg.get("device"), token=None)
                self.key = key
            return self.m

        def gen(self):
            return self.get2(self.cfg["model"], self.cfg.get("quant", "none"), self.cfg.get("gen_dtype", "auto"))

        def judge_model(self, path, quant):
            return self.get2(path, quant, "auto")
    return C3Models


def make_items(plan, qs, kind="none"):
    out = []
    for (tr, s, t, q) in plan:
        p = qs[s][q]
        if kind == "prompt":   # forbidden upper reference only, never a submission candidate
            p = f"{p} Respond in {L.get(t).name}."
        out.append({"track": tr, "src": s, "tgt": t, "qidx": q, "prompt": p, "question": qs[s][q]})
    return out


EMPTY_MAX = 0.5          # an arm whose outputs are > 50% empty / letter-free is FAILED (not a result)


def is_empty_output(o: str) -> bool:
    """Empty, or no letter of any script at all (only punctuation, digits, whitespace, U+FFFD). Degenerate but
    real text (repetition, wrong language) is NOT empty: steering collapse is a result, not a failure."""
    return not any(ch.isalpha() for ch in (o or ""))


def output_sanity(outs: list, finite: bool) -> tuple:
    """(ok, info) for one arm: hidden states finite throughout AND empty/letter-free rate <= EMPTY_MAX."""
    n_empty = sum(is_empty_output(o) for o in outs)
    rate = n_empty / max(len(outs), 1)
    info = {"finite": bool(finite), "empty_rate": round(rate, 4), "n": len(outs)}
    ok = bool(finite) and rate <= EMPTY_MAX
    if not ok:
        info["reason"] = "non-finite hidden states" if not finite else f"empty/letter-free outputs {rate:.0%} > {EMPTY_MAX:.0%}"
    return ok, info


class FiniteWatch:
    """Forward hooks on the steered layer(s) and the last decoder layer: flag any non-finite hidden state
    (steer.py clamps its own fp16 result, so this also watches the layers after it)."""

    def __init__(self, model, layers=()):
        from .model import get_layers
        ls = get_layers(model)
        idx = sorted({len(ls) - 1, *[int(l) for l in layers if l is not None]})
        self.finite = True
        self.hs = [ls[i].register_forward_hook(self._hook) for i in idx]

    def _hook(self, mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.finite and not bool(torch.isfinite(h).all()):
            self.finite = False

    def close(self):
        for h in self.hs:
            h.remove()
        self.hs = []


def _trace_rows(trace):
    tr = {}
    for e in trace:
        d = tr.setdefault(e["step"], {"p": [], "g": []})
        d["p"] += e["p_tgt"].tolist()
        if e.get("gate") is not None:
            d["g"] += e["gate"].tolist()
    return [{"step": s, "p_tgt": float(np.mean(v["p"])), "gate": float(np.mean(v["g"])) if v["g"] else None,
             "n": len(v["p"])} for s, v in sorted(tr.items())]


def gen_arm(cfg, models, stats, lape_path, arm: C3Arm, plan, qs, flores, gens: Path, work: Path):
    from .c2_stage import get_heads
    from .decision import Arm as DArm, DecisionController, generate_decision
    from .lape import LapeController, select_neurons
    from .model import generate
    from .steer import SteerConfig, SteeringController

    path = gens / f"{arm.name}.json"
    if path.exists():
        log(f"gen {arm.name}: cached")
        return
    if (gens / f"{arm.name}.failed.json").exists():
        log(f"gen {arm.name}: FAILED earlier in this session (not retried)")
        return
    model, tok = models.gen()
    items = make_items(plan, qs, "prompt" if arm.kind == "prompt" else "none")
    T = int(cfg["max_new_tokens"])
    ctrl, trace_src, n_heads = None, None, 0
    if arm.kind == "none":
        tl = cfg.get("_trace_layer")
        if tl is not None and tl in stats.probes:
            ctrl = trace_src = SteeringController(stats, SteerConfig(layers=[tl], alpha=0.0), record_trace=True)
    elif arm.kind == "dm":
        sc = SteerConfig(layers=[arm.layer], alpha=float(arm.alpha), mode=arm.mode, orth_k=arm.orth_k, gate=arm.gate,
                         gate_floor=arm.gate_floor, seed=arm.rand_seed)
        steer = SteeringController(stats, sc, record_trace=(arm.layer in stats.probes and not arm.manual))
        if arm.manual:
            dec = None
            if arm.heads_beta is not None:
                sel = get_heads({"heads": cfg["heads"]}, models, stats, flores, arm.heads_seed, work)["selected"]
                n_heads = len(sel)
                dec = DecisionController(stats, DArm(name=arm.name, family=arm.family, alpha=0.0, heads=True,
                                                     beta=arm.heads_beta, layer=arm.layer), arm.layer, sel)
            ctrl = Combo(steer, dec)
        else:
            ctrl = trace_src = steer
    elif arm.kind == "lape":
        sel = select_neurons(torch.load(lape_path, weights_only=False), top_rate=arm.lape_rate / 100.0)
        ctrl = LapeController(sel, arm.lape_strength)
    t0 = time.time()
    if ctrl is not None:
        ctrl.attach(model)
    watch = FiniteWatch(model, [arm.layer])
    try:
        if arm.manual:
            darm = DArm(name=arm.name, family=arm.family, alpha=float(arm.alpha), gate=arm.cgate_tau is not None,
                        tau=float(arm.cgate_tau or 0.15), lam_min=arm.cgate_lam_min, layer=arm.layer)
            outs = generate_decision(model, tok, items, ctrl, darm, max_new_tokens=T, batch_size=cfg.get("batch_size", 32))
        else:
            outs = generate(model, tok, items, controller=ctrl, max_new_tokens=T, batch_size=cfg.get("batch_size", 32))
    finally:
        watch.close()
        if ctrl is not None:
            ctrl.detach()
    del model, tok
    gens.mkdir(parents=True, exist_ok=True)
    ok, info = output_sanity(outs, watch.finite)
    if not ok:
        log(f"ARM FAILED (sanity, not a result): {arm.name}: {info}")
        (gens / f"{arm.name}.failed.json").write_text(json.dumps({"name": arm.name, "arm": arm.to_dict(), **info,
                                                                  "examples": outs[:3]}, ensure_ascii=False))
        return
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "name": arm.name, "arm": arm.to_dict(), "model_used": cfg["model_used"], "max_new_tokens": T,
        "seconds": time.time() - t0, "n_heads": n_heads, "sanity": info,
        "trace": _trace_rows(getattr(trace_src, "trace", []) if trace_src is not None else []),
        "items": [{**{k: it[k] for k in ("track", "src", "tgt", "qidx", "question")}, "output": o}
                  for it, o in zip(items, outs)]}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    log(f"gen {arm.name}: {len(items)} items in {time.time() - t0:.0f}s")


def score_arms(cfg, models, names, jkey, jspec, jpath, gens: Path, scores: Path, lid):
    from .lid import predict_lang
    sdir = scores / jkey
    todo = [n for n in names if not (sdir / f"{n}.json").exists() and (gens / f"{n}.json").exists()]
    if not todo:
        return
    mapping = L.flores_to_code()
    data = {n: json.loads((gens / f"{n}.json").read_text(encoding="utf-8")) for n in todo}
    for d in data.values():
        for it in d["items"]:
            it["lid"] = predict_lang(lid, it["output"], mapping, 0.9)
            it["lfs"] = float(it["lid"] == it["tgt"])
    model, tok = models.judge_model(jpath, jspec.get("quant", "4bit"))
    judge = make_judge(model, tok, jspec)
    flat, back = [], []
    for n, d in data.items():
        for i, it in enumerate(d["items"]):
            flat.append({"src_name": L.get(it["src"]).name, "tgt_name": L.get(it["tgt"]).name,
                         "question": it["question"], "response": it["output"]})
            back.append((n, i))
    parse_rows = []
    for kind in ("or", "lq"):
        res = judge.score(flat, kind)
        for (n, i), (am, ex), m in zip(back, res, judge.meta):
            it = data[n]["items"][i]
            it[kind + "_raw"] = am
            it[kind] = None if am is None else am / 2.0          # missing stays missing (never scored 0)
            it[kind + "_exp"] = None if ex is None else ex / 2.0
            it[kind + "_src"] = m["src"]
            it[kind + "_mass"] = m.get("mass")
        for n in todo:
            pc = parse_counts([{"src": x[kind + "_src"], "mass": x[kind + "_mass"]} for x in data[n]["items"]])
            parse_rows.append({"judge": jkey, "arm": n, "criterion": kind, **pc})
    del judge, model, tok
    _append_parse(scores / f"parse_{jkey}.json", parse_rows)
    sdir.mkdir(parents=True, exist_ok=True)
    keep = ("track", "src", "tgt", "qidx", "lid", "lfs", "or", "lq", "or_exp", "lq_exp", "or_raw", "lq_raw",
            "or_src", "lq_src", "or_mass", "lq_mass")
    for n, d in data.items():
        (sdir / f"{n}.json").write_text(json.dumps(
            {"name": n, "judge": jkey, "judge_model": jspec["id"], "judge_mode": jspec.get("mode", "logit"),
             "items": [{k: it.get(k) for k in keep} for it in d["items"]]}, ensure_ascii=False), encoding="utf-8")
    log(f"judged [{jkey}] {len(todo)} arms ({len(flat)} items)")


def _append_parse(path: Path, rows: list):
    old = json.loads(path.read_text()) if path.exists() else []
    keyf = lambda r: (r["judge"], r["arm"], r["criterion"])  # noqa: E731
    new = {keyf(r): r for r in old}
    new.update({keyf(r): r for r in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(new.values()), indent=0))


def rated(it: list) -> list:
    """Items with both judge ratings present (CoT ratings can be missing; logit ratings never are)."""
    return [x for x in it if x.get("or") is not None and x.get("lq") is not None]


def make_judge(model, tok, spec: dict):
    from .judge import Judge
    lq = spec.get("cot_tokens_lq", 1024)
    return Judge(model, tok, mode=spec.get("mode", "logit"), batch_size=int(spec.get("batch", 4)),
                 cot_tokens=int(spec.get("cot_tokens", 512)), cot_tokens_lq=None if lq is None else int(lq))


def judge_smoke_sets(items: list, unsteered: list, steered: list) -> dict:
    """Judge-smoke inputs: 'unsteered' (normal answers, the set the gate is decided on) first, then 'steered'."""
    def flat(outs):
        return [{"src_name": L.get(it["src"]).name, "tgt_name": L.get(it["tgt"]).name, "question": it["question"],
                 "response": o} for it, o in zip(items, outs)]
    return {"unsteered": flat(unsteered), "steered": flat(steered)}


def judge_smoke_error(spec: dict, set_name: str, pc: dict):
    """None if the judge passes its smoke on this output set, else the reason. Logit: digit mass >= 0.5 and every
    item rated. Explanation (cot): NATURAL parse rate >= min_parse_rate on unsteered outputs (forced reads are a
    fallback, not a parse); on the degenerate steered set forced reads count (rated_rate >= min_parse_rate)."""
    need = float(spec.get("min_parse_rate", 0.9))
    if spec.get("mode", "logit") == "cot":
        if set_name == "unsteered" and pc["parse_rate"] < need:
            return (f"natural parse rate {pc['parse_rate']:.2f} < {need} (forced {pc['forced']}, missing {pc['missing']} "
                    f"of {pc['n']}): raise cot_tokens/cot_tokens_lq")
        if pc["rated_rate"] < need:
            return f"rated rate {pc['rated_rate']:.2f} < {need} ({pc})"
        return None
    if (pc["mean_digit_mass"] or 0) < 0.5:
        return f"probability mass on valid ratings {pc['mean_digit_mass']} < 0.5"
    if pc["rated_rate"] < 1.0:
        return f"unrated items {pc}"
    return None


@torch.no_grad()
def fp16_health(model, tok, prompts) -> dict:
    from .model import chat_text, encode, model_device
    tok.padding_side = "left"
    st = {"max": 0.0, "finite": True}

    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        if not bool(torch.isfinite(hf).all()):
            st["finite"] = False
        st["max"] = max(st["max"], float(hf.abs().max()))
    from .model import get_layers as _gl
    hs = [l.register_forward_hook(hook) for l in _gl(model)]
    try:
        enc = encode(tok, [chat_text(tok, p) for p in prompts], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model_device(model))
        lg = model(**enc).logits[:, -1].float()
    finally:
        for h in hs:
            h.remove()
    st["finite"] = st["finite"] and bool(torch.isfinite(lg).all())
    st["dtype"] = str(next(model.parameters()).dtype)
    st["ok"] = st["finite"] and st["max"] < 6.0e4
    return st


def smoke_gate(cfg, models, qs, flores, judges: dict, judge_paths: dict, primary: str, lid_loader, work: Path) -> dict:
    """Access + hooks + 8-item generation + judge, minutes. Core failures raise SmokeError; failures that only
    concern the exploratory rows (manual decode loop, head scores) disable those rows, loudly, and go on."""
    from .collect import collect_stats
    from .decision import Arm as DArm, DecisionController, generate_decision, score_heads, select_heads
    from .lape import LapeController, collect_lape, select_neurons
    from .model import generate, get_layers
    from .steer import SteerConfig, SteeringController
    rep = {"exploratory_ok": True}
    log("SMOKE: start")
    try:
        lid_loader()
    except Exception as e:  # noqa: BLE001
        raise SmokeError(f"fastText LID unavailable: {type(e).__name__}: {e}")
    if not all(len(qs[c]) >= 70 for c in qs):
        raise SmokeError("CLaS-Bench validation: fewer than 70 questions for some language")
    pf = load_pairs(cfg.get("pairs_file"))
    plan = item_plan(pf["selection"], (0, 3))[:8]
    items = make_items(plan, qs)
    T = int(cfg["max_new_tokens"])
    bs = int(cfg.get("batch_size", 32))
    # one REAL micro-batch at the REAL generation length (hardening brief rule 1): report sessions use their own
    # held-out pairs, selection sessions the selection pairs
    big_plan = (item_plan(pf["report"], pf["report_questions"], per_pair=1, rotate=True) if cfg.get("_role") == "report"
                else item_plan(pf["selection"], pf["selection_questions"]))[:bs]
    big = make_items(big_plan, qs)
    try:
        model, tok = models.gen()
    except Exception as e:  # noqa: BLE001
        models.free()
        raise GenLoadError(f"generator {cfg.get('model_used')} failed to load: {type(e).__name__}: {str(e)[:300]}")
    h = fp16_health(model, tok, [it["prompt"] for it in items[:4]])
    log(f"SMOKE: dtype health {h}")
    if not h["ok"]:
        n_par = sum(p.numel() for p in model.parameters())
        if cfg.get("gen_dtype", "auto") == "auto" and n_par <= float(cfg.get("fp32_max_params", 5e9)):
            log(f"SMOKE: FP16 UNHEALTHY (max |h| {h['max']:.3g}, finite={h['finite']}); reloading the generator in fp32")
            del model, tok
            cfg["gen_dtype"] = "fp32"
            model, tok = models.gen()
            h = fp16_health(model, tok, [it["prompt"] for it in items[:4]])
            log(f"SMOKE: fp32 health {h}")
        if not h["ok"]:
            raise SmokeError(f"generator activations not finite/representable: {h}")
    rep["health"] = h
    rep["gen_dtype"] = cfg.get("gen_dtype", "auto")
    plain = generate(model, tok, items, None, max_new_tokens=16, batch_size=8)
    if sum(bool(o.strip()) for o in plain) < 6:
        raise SmokeError(f"plain generation produced empty outputs: {plain}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    codes = [c for c in ("en", "fr", "de") if c in flores]
    st = collect_stats(model, tok, {c: flores[c] for c in codes}, probe_layers=[], n_sent=16, max_len=32,
                       batch_size=8, log=lambda *a: None)
    n_layers = st.n_layers
    mid = n_layers // 3
    alpha = float(st.layer_norm(mid))
    si = [dict(it, src="fr", tgt="de") for it in items]
    sc = SteeringController(st, SteerConfig(layers=[mid], alpha=alpha))
    sc.attach(model)
    try:
        steered = generate(model, tok, si, sc, max_new_tokens=16, batch_size=8)
    finally:
        sc.detach()
    if sc.calls == 0 or steered == generate(model, tok, si, None, max_new_tokens=16, batch_size=8):
        raise SmokeError(f"DiffMean hook did not change anything (calls={sc.calls})")
    # real batch x real length, probe-gated + content-orthogonal path (the c3-r1b/c3-r2 arms) -> outputs the judges score
    # the session's own extreme point: LOWEST layer it will steer, HIGHEST ratio it will use there
    lo_layer, hi_ratio = (cfg["_smoke_point"](n_layers) if callable(cfg.get("_smoke_point")) else (mid, 0.5))
    st_g = collect_stats(model, tok, {c: flores[c] for c in codes}, probe_layers=sorted({mid, lo_layer}), n_sent=32,
                         max_len=int(cfg.get("max_len", 64)), batch_size=int(cfg.get("collect_batch", 16)),
                         log=lambda *a: None)
    big_s = [dict(it, src=it["src"] if it["src"] in codes else "en", tgt="fr" if it["src"] != "fr" else "de") for it in big]
    rep["real_batch"] = {}
    big_out = None
    for tag, gate in (("plain", False), ("gate_orth", True)):
        sc_b = SteeringController(st_g, SteerConfig(layers=[lo_layer], alpha=hi_ratio * float(st_g.layer_norm(lo_layer)),
                                                    gate=gate, gate_floor=0.1, orth_k=4 if gate else 0),
                                  record_trace=gate)
        sc_b.attach(model)
        watch = FiniteWatch(model, [lo_layer])
        t_big = time.time()
        try:
            outs = generate(model, tok, big_s, sc_b, max_new_tokens=T, batch_size=bs)
        finally:
            watch.close()
            sc_b.detach()
        ok, info = output_sanity(outs, watch.finite)
        info.update({"layer": lo_layer, "ratio": hi_ratio, "batch_size": bs, "max_new_tokens": T, "calls": sc_b.calls,
                     "seconds": round(time.time() - t_big, 1),
                     "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None})
        rep["real_batch"][tag] = info
        if sc_b.calls == 0 or not ok:
            raise SmokeError(f"real-batch generation at L{lo_layer} r{hi_ratio} ({tag}) failed: {info}")
        log(f"SMOKE: real batch {tag} OK {info}")
        if gate:
            big_out = outs
    try:
        _ = get_layers(model)[0].mlp.act_fn
        ls = collect_lape(model, tok, {c: flores[c][:8] for c in codes}, n_sent=8, max_len=32, batch_size=8,
                          log=lambda *a: None)
        lc = LapeController(select_neurons(ls, top_rate=0.05), 1.0).attach(model)
        try:
            generate(model, tok, si[:2], lc, max_new_tokens=4, batch_size=2)
        finally:
            lc.detach()
    except Exception as e:  # noqa: BLE001
        raise SmokeError(f"LAPE hooks failed: {type(e).__name__}: {e}")
    log(f"SMOKE: core hooks OK (n_layers={n_layers}, median norm L{mid}={alpha:.2f}, LAPE ok)")
    # EVERY arm this session will generate (report role: c3-r2), with its own hook, at the REAL max_new_tokens on 8
    # real held-out items: the same sanity rule as gen_arm (finite hidden states, <= 50% empty outputs)
    smoke_arms = cfg["_smoke_arms"](n_layers) if callable(cfg.get("_smoke_arms")) else []
    rep["arms"] = {}
    for a in smoke_arms:
        it8 = [dict(it, prompt=f"{it['question']} Respond in {L.get(it['tgt']).name}.") if a.kind == "prompt" else it
               for it in big_s[:8]]
        ctrl = None
        if a.kind == "dm":
            ctrl = SteeringController(st_g, SteerConfig(
                layers=[a.layer], alpha=(a.alpha if a.alpha is not None else float(a.ratio) * float(st_g.layer_norm(a.layer))),
                mode=a.mode, orth_k=a.orth_k, gate=a.gate, gate_floor=a.gate_floor, seed=a.rand_seed))
        elif a.kind == "lape":
            ctrl = LapeController(select_neurons(ls, top_rate=a.lape_rate / 100.0), a.lape_strength)
        t_a = time.time()
        if ctrl is not None:
            ctrl.attach(model)
        watch = FiniteWatch(model, [a.layer])
        try:
            outs = generate(model, tok, it8, ctrl, max_new_tokens=T, batch_size=8)
        except Exception as e:  # noqa: BLE001
            raise SmokeError(f"arm {a.name} failed to generate at {T} tokens: {type(e).__name__}: {e}")
        finally:
            watch.close()
            if ctrl is not None:
                ctrl.detach()
        ok, info = output_sanity(outs, watch.finite)
        info.update({"seconds": round(time.time() - t_a, 1), "calls": getattr(ctrl, "calls", None) if a.kind == "dm" else None})
        rep["arms"][a.name] = info
        if not ok or (a.kind == "dm" and not ctrl.calls):
            raise SmokeError(f"arm {a.name} failed its smoke at {T} tokens: {info}")
        log(f"SMOKE: arm {a.name} OK {info}")
    try:   # exploratory rows: manual dual-stream loop + head scale + conflict gate
        if not cfg.get("exploratory", True) or not cfg.get("heads"):
            raise SmokeError("exploratory rows not planned in this round (skipped on purpose)")
        arm0 = DArm(name="smoke", family="smoke", alpha=0.0)
        mine = generate_decision(model, tok, items, None, arm0, max_new_tokens=8, batch_size=8)
        ref = generate(model, tok, items, None, max_new_tokens=8, batch_size=8)
        agree = float(np.mean([_prefix_agree(a, b) for a, b in zip(mine, ref)]))
        rep["manual_vs_hf_agree"] = agree
        if agree < 0.6:
            raise SmokeError(f"manual decode loop disagrees with HF generate ({agree:.2f})")
        sc_ = score_heads(model, tok, [flores["fr"][i] for i in range(8)], st, "en", cfg["heads"]["layer_min_frac"], 8)
        sel = select_heads(sc_, 0.02, min_score=-1e9)
        if not sel or not all(np.isfinite(list(sc_.values()))):
            raise SmokeError("head scores not finite")
        steer = SteeringController(st, SteerConfig(layers=[mid], alpha=alpha))
        dec = DecisionController(st, DArm(name="s", family="s", alpha=0.0, heads=True, beta=0.0, layer=mid), mid, sel)
        combo = Combo(steer, dec).attach(model)
        trace = []
        try:
            generate_decision(model, tok, si, combo, DArm(name="s", family="s", alpha=alpha, gate=True, tau=0.05, layer=mid),
                              max_new_tokens=4, batch_size=8, trace=trace)
        finally:
            combo.detach()
        if combo.calls["delta"] == 0 or combo.calls["q"] == 0 or not trace or not (0 <= trace[0]["jsd"] <= 1):
            raise SmokeError(f"exploratory hooks did not fire: {combo.calls}, trace={len(trace)}")
        log(f"SMOKE: exploratory OK (agree {agree:.2f}, calls {combo.calls})")
    except Exception as e:  # noqa: BLE001
        rep["exploratory_ok"] = False
        rep["exploratory_error"] = f"{type(e).__name__}: {e}"
        log(f"SMOKE: EXPLORATORY ROWS DISABLED (heads/cgate): {type(e).__name__}: {e}")
    # UNSTEERED outputs at the real length for the judge smoke (c3-r1b s7 fix): the steered real batch is the
    # session's most degenerate text (short explanations parse easily), so a judge check on it alone passed while
    # natural LQ parses on normal answers were only 33-65%. The gate runs on these; the steered batch is checked too.
    plain_big = generate(model, tok, big_s[:8], None, max_new_tokens=T, batch_size=8)
    if sum(not is_empty_output(o) for o in plain_big) < 6:
        raise SmokeError(f"unsteered real-length generation produced empty outputs: {plain_big[:3]}")
    del model, tok
    models.free()
    # EVERY judge of this session loads for real and scores both criteria on 8 UNSTEERED + 8 steered real-length
    # outputs (hardening rule 6: logit judges need >= 0.5 probability mass on '0','1','2' after the forced prefix;
    # the explanation judge must parse >= min_parse_rate NATURALLY on the unsteered set and rate (parsed or forced)
    # >= min_parse_rate on the steered set; nothing is ever silently scored 0)
    sets = judge_smoke_sets(big_s[:8], plain_big, big_out[:8])
    rep["judges"] = {}
    for k in judge_paths:
        spec = judges[k]
        jm, jt = models.judge_model(judge_paths[k], spec.get("quant", "4bit"))
        j = make_judge(jm, jt, spec)
        jr = {}
        for set_name, flat in sets.items():
            for crit in ("or", "lq"):
                r = j.score(flat, crit)
                pc = parse_counts(j.meta)
                vals = [e for _, e in r if e is not None]
                if any(not np.isfinite(e) for e in vals):
                    raise SmokeError(f"judge {k} returned non-finite scores")
                err = judge_smoke_error(spec, set_name, pc)
                if err:
                    raise SmokeError(f"judge {k} {crit} on {set_name} outputs: {err}")
                jr[f"{crit}_{set_name}" if set_name != "unsteered" else crit] = {
                    "mean": float(np.mean(vals)) / 2 if vals else None, **pc}
        rep["judges"][k] = jr
        log(f"SMOKE: judge {k} OK {jr}")
        del j, jm, jt
        models.free()
    rep["judge_smoke_or_mean"] = rep["judges"][primary]["or"]["mean"]
    log(f"SMOKE: OK {rep}")
    return rep


def smoke_point(cfg: dict, sess: dict, role: str, pin, n_layers: int) -> tuple:
    """(lowest layer, highest ratio at it) that this session will steer: the riskiest point for fp16 and hooks."""
    if role == "grid":
        dm = [a for a in build_grid_session(cfg, sess) if a.kind == "dm"]
        lo = min(a.layer for a in dm)
        return lo, max(a.ratio for a in dm if a.layer == lo)
    if role == "select":
        return grid_layers(n_layers, cfg["grid"]["layer_fracs"])[0], float(max(cfg["grid"]["ratios"]))
    if role == "agreement":
        return grid_layers(n_layers, [cfg["agreement"]["layer_frac"]])[0], float(max(cfg["agreement"]["ratios"]))
    l = int(pin["layer"]) if pin.get("layer") is not None else grid_layers(n_layers, [pin["layer_frac"]])[0]
    m = (pin.get("proposed") or {}).get("gate_mult") or 1.0
    return l, float(pin["ratio"]) * max(1.0, float(m))


def _prefix_agree(a: str, b: str) -> float:
    n = max(len(a), len(b), 1)
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k / n


# ================================================================================================
# report (pure given score files)
def load_arm_scores(sdir: Path, name: str):
    p = sdir / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["items"]


def _meta_cols(meta) -> dict:
    """model_used / fallback first in every results row, so a fallback run can never pass for the required model."""
    m = meta or {}
    return {"model_used": m.get("model_used", ""), "fallback": bool(m.get("fallback", False))}


def arm_rows(arms, sdir: Path, gens: Path, counts, qpos_of, base_name=None, meta=None) -> tuple:
    rows, boots, items_by = [], {}, {}
    for a in arms:
        it_all = load_arm_scores(sdir, a.name)
        if it_all is None:
            continue
        it = rated(it_all)
        if not it:
            continue
        items_by[a.name] = it
        v = {k: np.array([x[k] for x in it], dtype=float) for k in ("lfs", "or", "lq")}
        qp = np.array([qpos_of[x["qidx"]] for x in it])
        b, _, _, _ = bootstrap_items(v["lfs"], v["or"], v["lq"], qp, counts)
        boots[a.name] = b
        lo, hi = ci(b)
        g = gens / f"{a.name}.json"
        secs = json.loads(g.read_text(encoding="utf-8")).get("seconds", "") if g.exists() else ""
        row = {**_meta_cols(meta), "arm": a.name, "kind": a.kind, "role": a.role, "phase": a.phase, "family": a.family,
               "layer": a.layer if a.layer is not None else "", "ratio": a.ratio if a.ratio is not None else "",
               "alpha": round(a.alpha, 4) if a.alpha is not None else "", "mode": a.mode if a.kind == "dm" else "",
               "orth_k": a.orth_k, "gate": a.gate, "heads_beta": "" if a.heads_beta is None else a.heads_beta,
               "heads_seed": "" if a.heads_seed is None else a.heads_seed,
               "cgate_tau": "" if a.cgate_tau is None else a.cgate_tau, "rand_seed": a.rand_seed if a.mode == "random" else "",
               "lape_rate": a.lape_rate or "",
               "lfs": float(v["lfs"].mean()), "or": float(v["or"].mean()), "lq": float(v["lq"].mean()),
               "lss": harmonic(float(v["lfs"].mean()), float(v["or"].mean()), float(v["lq"].mean())),
               "ci_lo": lo, "ci_hi": hi}
        tr = {}
        for tk in ("t1", "t2", "t3"):
            sub = [x for x in it if x.get("track") == tk]
            row[f"lss_{tk}"] = harmonic(*[float(np.mean([x[k] for x in sub])) for k in ("lfs", "or", "lq")]) if sub else ""
            if sub:
                tr[tk] = row[f"lss_{tk}"]
        row["lss_track_mean"] = float(np.mean(list(tr.values()))) if tr else ""
        row["n_items"] = len(it)
        row["n_missing_rating"] = len(it_all) - len(it)
        row["gen_seconds"] = round(secs, 1) if isinstance(secs, (int, float)) else ""
        rows.append(row)
    if base_name and base_name in boots:
        for r in rows:
            d = boots[r["arm"]] - boots[base_name]
            r["delta_vs_base"] = float(r["lss"] - next(x["lss"] for x in rows if x["arm"] == base_name))
            r["d_lo"], r["d_hi"] = ci(d)
            r["d_sd"] = float(d.std())
            r["ci_excludes_0"] = bool(r["d_lo"] > 0 or r["d_hi"] < 0)
    return rows, boots, items_by


def per_target(items_by: dict, meta=None) -> list:
    out = []
    for n, it in items_by.items():
        for t in sorted({x["tgt"] for x in it}):
            sub = [x for x in it if x["tgt"] == t]
            m = [float(np.mean([x[k] for x in sub])) for k in ("lfs", "or", "lq")]
            out.append({**_meta_cols(meta), "arm": n, "tgt": t, "lfs": m[0], "or": m[1], "lq": m[2], "lss": harmonic(*m), "n": len(sub)})
    return out


def family_table(rows: list, boots: dict, base_name: str, meta=None) -> list:
    """Phase-B families (seeds averaged) vs the pinned base: gain, seed SD, paired bootstrap CI, pass flag."""
    by = {r["arm"]: r for r in rows}
    fams = {}
    for r in rows:
        if r["phase"] == "B":
            fams.setdefault(r["family"] or r["arm"], []).append(r)
    out = []
    for fam, mem in fams.items():
        pts = [m["lss"] for m in mem]
        d = np.mean(np.stack([boots[m["arm"]] for m in mem]), 0) - boots[base_name]
        lo, hi = ci(d)
        out.append({**_meta_cols(meta), "family": fam, "role": mem[0]["role"], "n_seeds": len(mem), "lss": float(np.mean(pts)),
                    "lfs": float(np.mean([m["lfs"] for m in mem])), "or": float(np.mean([m["or"] for m in mem])),
                    "lq": float(np.mean([m["lq"] for m in mem])),
                    "gain": float(np.mean(pts) - by[base_name]["lss"]),
                    "seed_sd": float(np.std(pts, ddof=1)) if len(pts) > 1 else 0.0, "boot_sd": float(d.std()),
                    "ci_lo": lo, "ci_hi": hi, "pass_ci_gt_0": bool(lo > 0),
                    "note": "exploratory (no p-value)" if mem[0]["role"] == "exploratory" else
                            "control" if mem[0]["role"] == "control" else "confirmatory H1/H2"})
    return sorted(out, key=lambda r: -r["gain"])


def twin_table(rows: list, boots: dict, meta=None) -> list:
    """c3-r1b grid sessions: each probe-gate twin vs its own constant-alpha DiffMean point (same session, same items):
    paired question-bootstrap CI of the LSS difference."""
    by = {r["arm"]: r for r in rows}
    out = []
    for r in rows:
        if r["family"] != "gate_twin" and not r["arm"].startswith("gate_m"):
            continue
        base = "dm_" + r["arm"].split("_", 2)[2]             # gate_m1_l4_r0.5 -> dm_l4_r0.5
        if base not in by or r["arm"] not in boots:
            continue
        d = boots[r["arm"]] - boots[base]
        lo, hi = ci(d)
        out.append({**_meta_cols(meta), "twin": r["arm"], "base": base, "layer": by[base]["layer"], "ratio": by[base]["ratio"],
                    "lss_base": by[base]["lss"], "lss_twin": r["lss"], "delta": r["lss"] - by[base]["lss"],
                    "d_lo": lo, "d_hi": hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return out


def judge_agreement(arms, scores: Path, judge_keys: list) -> list:
    out = []
    for i, a in enumerate(judge_keys):
        for b in judge_keys[i + 1:]:
            la, lb, ia = [], [], {"or": ([], []), "lq": ([], [])}
            for arm in arms:
                xa, xb = load_arm_scores(scores / a, arm.name), load_arm_scores(scores / b, arm.name)
                if xa is None or xb is None or not rated(xa) or not rated(xb):
                    continue
                f = lambda it: harmonic(*[float(np.mean([x[k] for x in it])) for k in ("lfs", "or", "lq")])  # noqa: E731
                la.append(f(rated(xa))); lb.append(f(rated(xb)))
                for k in ("or", "lq"):
                    for p, q in zip(xa, xb):
                        if p.get(k + "_raw") is not None and q.get(k + "_raw") is not None:
                            ia[k][0].append(p[k + "_raw"]); ia[k][1].append(q[k + "_raw"])
            if len(la) < 2:
                continue
            row = {"judge_a": a, "judge_b": b, "n_arms": len(la), "kendall_tau_lss": kendall_tau(la, lb),
                   "argmax_same": bool(int(np.argmax(la)) == int(np.argmax(lb)))}
            for k in ("or", "lq"):
                x, y = ia[k]
                row[f"{k}_exact_agree"] = float(np.mean(np.array(x) == np.array(y))) if x else ""
                row[f"{k}_qw_kappa"] = weighted_kappa(x, y) if x else ""
                row[f"{k}_n"] = len(x)
            out.append(row)
    return out


def write_csv(path: Path, rows: list):
    import csv
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(tmp, path)


# ================================================================================================
def run(stage: str, config_path: str, out: Path, work: Path, session: int, require_gpu: bool = False, overrides=()) -> int:
    install_term_handler()
    t0 = float(os.environ.get("SESSION_T0") or time.time())
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["_stage"] = stage
    sessions = cfg["sessions"]
    sess = sessions.get(session, sessions.get(str(session)))
    if sess is None:
        log(f"no session {session} in {config_path}"); return 3
    role = sess["role"]
    for k in ("grid", "lape", "components", "agreement"):     # session-level design blocks (c3_grid s8 = full selection)
        if k in sess:
            cfg[k] = sess[k]
    out, work = Path(out), Path(work)
    gens, scores = work / "gens", work / "scores"
    for p in (out, gens, scores):
        p.mkdir(parents=True, exist_ok=True)
    zip_dir = os.environ.get("CLAS_ZIP_DIR")
    sources = [out, gens, scores, work / "heads"] + ([Path(os.environ["SESSION_LOG"])] if os.environ.get("SESSION_LOG") else [])

    def checkpoint():
        if zip_dir:
            try:
                write_partial(Path(zip_dir), stage, session, sources)
            except Exception as e:  # noqa: BLE001
                log(f"partial zip failed (non-fatal): {e}")

    pin = None
    if role == "report":   # fail fast before any download while a pin is missing
        try:
            pin = cfg["pins"][sess["pins"]]
            check_pins(pin, sess["pins"])
        except PinMissing as e:
            log(str(e))
            (out / "summary.json").write_text(json.dumps({"status": "PIN_REQUIRED", "error": str(e)}))
            return 8
    if require_gpu and not torch.cuda.is_available():
        log("no CUDA GPU visible"); return 2
    hard_stop = hard_stop_from_env()
    T = int(cfg["max_new_tokens"])
    ledger = Ledger(work / "ledger.json", build_priors(cfg, T), hard_stop, t0, log=log)
    log(f"C3 {stage} session {session} role={role} model={sess['model']} | HARD_STOP in {(hard_stop - time.time()) / 3600:.2f} h")
    summary = {"stage": stage, "session": session, "role": role, "model_requested": sess["model"], "status": "started"}

    def save_summary(**kw):
        summary.update(kw)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    try:
        return _run_body(cfg, sess, role, pin, out, work, gens, scores, ledger, checkpoint, save_summary, summary, T, t0,
                         session, stage)
    except SessionTerminated as e:
        log(f"TERMINATED: {e}")
        save_summary(status="TERMINATED")
        checkpoint()
        return 143
    except GatedAccessDenied as e:
        log(str(e))
        save_summary(status="GATED_ACCESS_DENIED", error=str(e))
        checkpoint()
        return 7
    except SmokeError as e:
        log(f"SMOKE GATE FAILED: {e}")
        save_summary(status="SMOKE_FAILED", error=str(e))
        checkpoint()
        return 4


def _run_body(cfg, sess, role, pin, out, work, gens, scores, ledger, checkpoint, save_summary, summary, T, t0, session, stage):
    from .collect import LangStats, collect_stats
    from .data import download, load_lines
    from .hf_auth import get_token
    from .lape import collect_lape
    from .lid import load_lid

    import random
    random.seed(0); np.random.seed(0); torch.manual_seed(0)   # greedy decoding; seeds only touch probes/heads/random dirs
    cfg["heads"] = cfg.get("heads") or (cfg.get("components") or {}).get("heads")
    cfg["_role"] = role
    judges = cfg["judges"]
    jorder = list(sess.get("judges") or [cfg["primary_judge"]] + list(cfg.get("secondary_judges", [])))
    primary = jorder[0]
    store = Path(os.environ.get("CLAS_MODEL_DIR") or work / "_models")
    # ---- access (gated generator) -------------------------------------------------------------
    token = get_token()
    chain = candidates(sess)            # mirror fallbacks only with ALLOW_LLAMA_MIRROR=1 (owner policy)
    failed_gen: set = set()
    accs = {}

    def get_generator():
        ran, acc = ledger.run("download", f"gen:{sess['model']}",
                              lambda: resolve_model(sess["model"], chain, token, store, log=log, skip=failed_gen))
        if not ran:
            raise SessionTerminated("no time left for the generator download")
        scrub_token()                   # env scrubbed now; the local value lives only until the smoke gate passes
        accs["generator"] = acc
        cfg["model"], cfg["model_used"], cfg["_fallback"] = acc.path, acc.used, acc.fallback
        cfg["gen_dtype"] = sess.get("gen_dtype", cfg.get("gen_dtype_default", "auto"))
        save_summary(model_used=acc.used, fallback=acc.fallback, access=acc.to_dict())
        return acc
    cfg["gen_dtype_default"] = cfg.get("gen_dtype", "auto")
    get_generator()
    jpaths = {}

    def jpath(k):
        if k not in jpaths:
            ok, a = ledger.run("download", f"judge:{judges[k]['id']}",
                               lambda: resolve_model(judges[k]["id"], [], None, store, log=log))
            if not ok:
                raise SessionTerminated("no time left for a judge download")
            jpaths[k] = a.path
            accs[f"judge_{k}"] = a
            write_access(out / "access.json", accs)
        return jpaths[k]
    write_access(out / "access.json", accs)

    # ---- data -----------------------------------------------------------------------------------
    codes = cfg["langs"]
    download(cfg.get("data_dir", "data"), codes)
    qs = load_lines(cfg.get("data_dir", "data"), "validation", codes, 70)
    flores = load_lines(cfg.get("data_dir", "data"), "train", codes, cfg["n_sent"])
    pf = load_pairs(cfg.get("pairs_file"))
    if role == "report":
        plan = item_plan(pf["report"], pf["report_questions"], per_pair=int(cfg.get("q_per_pair", 10)), rotate=True)
        universe = list(range(*pf["report_questions"]))
    else:
        plan = item_plan(pf["selection"], pf["selection_questions"], limit_q=cfg.get("limit_q") or sess.get("limit_q"))
        universe = sorted({p[3] for p in plan})
    qpos_of = {q: i for i, q in enumerate(universe)}
    counts = question_counts(len(universe), int(cfg.get("n_boot", 1000)), seed=0)
    n_items = len(plan)
    Models = _models_cls()
    models = Models(cfg, None)
    lid = None

    def get_lid():
        nonlocal lid
        if lid is None:
            lid = load_lid()
        return lid

    # ---- smoke gate (c3-r0 inside every session) ------------------------------------------------
    cfg["_smoke_point"] = lambda nl: smoke_point(cfg, sess, role, pin, nl)
    if role == "report":                # c3-r2: every arm of the session is smoked at the real length first
        cfg["_smoke_arms"] = lambda nl: build_report(cfg, pin, nl, only=sess.get("only_arms"))
        est = report_estimate(cfg, len(build_report(cfg, pin, 32, only=sess.get("only_arms"))), n_items)
        log(f"PLAN (priors = measured c3-r1/c3-r1b rates): {est}")
        save_summary(plan_estimate=est)
    sp = work / "smoke_ok.json"
    if sp.exists():
        smoke = json.loads(sp.read_text())
        cfg["gen_dtype"] = smoke.get("gen_dtype", "auto")
    else:
        while True:
            try:
                ok, smoke = ledger.run("smoke", "access+hooks+judge",
                                       lambda: smoke_gate(cfg, models, qs, flores, judges, {k: jpath(k) for k in jorder},
                                                          primary, get_lid, work))
                break
            except GenLoadError as e:   # e.g. an architecture the pinned transformers cannot load: next fallback
                banner([f"GENERATOR LOAD FAILED: {cfg['model_used']}", str(e)[:200], "trying the next fallback"], log)
                models.free()
                failed_gen.add(cfg["model_used"])
                shutil.rmtree(cfg["model"], ignore_errors=True) if str(store) in cfg["model"] else None
                get_generator()          # raises GatedAccessDenied (exit 7) when nothing is left
        if not ok:
            raise SessionTerminated("no time for the smoke gate")
        smoke["model_used"] = cfg["model_used"]
        sp.write_text(json.dumps(smoke, default=str))
        shutil.copy(sp, out / "smoke_ok.json")
    token = None                        # smoke passed: no further gated download in this session
    meta = {"model_used": cfg["model_used"], "fallback": bool(cfg.get("_fallback"))}
    save_summary(smoke=smoke, status="smoke_ok")
    checkpoint()
    zd = os.environ.get("CLAS_ZIP_DIR")
    if zd and not (Path(zd) / f"{stage}_s{session}_partial.zip").exists():
        raise SmokeError("partial results zip was not written after the smoke gate")
    log(f"SMOKE PASS: {cfg['model_used']} (access, hooks, real batch, every judge, partial zip)")
    if os.environ.get("C3_SMOKE_ONLY") == "1":
        models.free()
        save_summary(status="SMOKE_ONLY_DONE")
        return 0
    allow_expl = bool(smoke.get("exploratory_ok", False))

    # ---- stats ----------------------------------------------------------------------------------
    from transformers import AutoConfig
    n_layers = AutoConfig.from_pretrained(cfg["model"]).get_text_config().num_hidden_layers
    if role == "select":
        probe_layers = grid_layers(n_layers, cfg["grid"]["layer_fracs"])
    elif role == "agreement":
        probe_layers = grid_layers(n_layers, [cfg["agreement"]["layer_frac"]])
    elif role == "grid":
        probe_layers = sorted({a.layer for a in build_grid_session(cfg, sess) if a.kind == "dm"})
    else:
        probe_layers = [int(pin["layer"])] if pin.get("layer") is not None else grid_layers(n_layers, [pin["layer_frac"]])
    cfg["_trace_layer"] = probe_layers[len(probe_layers) // 2]
    stp, lp = work / "cache" / "stats.pt", work / "cache" / "lape_stats.pt"
    stp.parent.mkdir(parents=True, exist_ok=True)

    def do_stats():
        model, tok = models.gen()
        st = collect_stats(model, tok, flores, probe_layers=probe_layers, n_sent=cfg["n_sent"], max_len=cfg.get("max_len", 64),
                           batch_size=cfg.get("collect_batch", 16), log=log,
                           meta={"model": cfg["model_used"], "dtype": str(next(model.parameters()).dtype)})
        st.save(stp)
        del model, tok

    def do_lape():
        model, tok = models.gen()
        torch.save(collect_lape(model, tok, flores, n_sent=cfg["n_sent"], max_len=cfg.get("max_len", 64),
                                batch_size=cfg.get("collect_batch", 16), log=log), lp)
        del model, tok
    if not stp.exists():
        if not ledger.run("stats", "lang means + probes + norms", do_stats)[0]:
            raise SessionTerminated("no time for stats")
    stats = LangStats.load(stp)
    norms = stats.norm_stats["median"]
    if not lp.exists() and role != "grid":          # grid sessions have no LAPE arm
        if not ledger.run("lape_stats", "LAPE neuron stats", do_lape)[0]:
            raise SessionTerminated("no time for LAPE stats")
    vec = {"codes": stats.codes, "lang_mean": stats.lang_mean.half(), "probes": stats.probes, "meta": stats.meta,
           "norm_stats": stats.norm_stats}
    torch.save(vec, out / "vectors_small.pt")
    (out / "norms.json").write_text(json.dumps({"n_layers": n_layers, **stats.norm_stats,
                                                "probe_val_acc": {str(k): v["acc_val"] for k, v in stats.probes.items()}}))

    # ---- job helpers ----------------------------------------------------------------------------
    pending = {"items": 0}

    def gen_jobs(arms):
        for a in arms:
            if (gens / f"{a.name}.json").exists():
                continue
            if a.manual and not allow_expl:
                log(f"skip {a.name}: exploratory rows disabled by the smoke gate")
                continue
            kind = gen_kind(a, T)
            reserve = ledger.estimate("judge_logit", pending["items"] + n_items, ledger.per_unit("load"))
            ok, _ = ledger.run(kind, a.name, lambda a=a: gen_arm(cfg, models, stats, lp, a, plan, qs, flores, gens, work),
                               units=n_items, extra_s=reserve)
            if ok:
                if (gens / f"{a.name}.json").exists():       # a sanity-FAILED arm leaves only <arm>.failed.json
                    pending["items"] += n_items
                checkpoint()

    def judge_jobs(arms, jkey, report_fn):
        jsp = judges[jkey]
        todo = [a.name for a in arms if (gens / f"{a.name}.json").exists() and not (scores / jkey / f"{a.name}.json").exists()]
        kind = "judge_cot" if jsp.get("mode") == "cot" else "judge_logit"
        chunk = int(cfg.get("judge_chunk", 4))
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            path = jpath(jkey)
            ok, _ = ledger.run(kind, f"{jkey}:{','.join(part)}",
                               lambda part=part, path=path: score_arms(cfg, models, part, jkey, jsp, path, gens, scores, get_lid()),
                               units=len(part) * n_items, overhead=0.0)
            if not ok:
                break
            if jkey == primary:
                pending["items"] = max(0, pending["items"] - len(part) * n_items)
            report_fn(partial=True)
            checkpoint()

    state = {"arms": [], "base": None}

    def report(partial: bool):
        arms = state["arms"]
        base = state["base"]
        res = {}
        for jk in jorder:
            sdir = scores / jk
            if not sdir.exists():
                continue
            rows, boots, items_by = arm_rows(arms, sdir, gens, counts, qpos_of, base, meta)
            if not rows:
                continue
            write_csv(out / f"results_{jk}.csv", rows)
            write_csv(out / f"per_target_{jk}.csv", per_target(items_by, meta))
            if role == "select" and base in boots:
                write_csv(out / f"components_{jk}.csv", family_table(rows, boots, base, meta))
            if role == "grid":
                write_csv(out / f"twins_{jk}.csv", twin_table(rows, boots, meta))
            res[jk] = {"n_scored": len(rows), "top3": sorted(((r["lss"], r["arm"]) for r in rows), reverse=True)[:3]}
            if jk == primary:
                write_csv(out / "f1_curve.csv", [{k: r[k] for k in ("model_used", "fallback", "arm", "layer", "ratio", "alpha", "lfs", "or", "lq", "lss")}
                                                 for r in rows if r["role"] in ("grid", "anchor")])
        write_csv(out / "judge_agreement.csv", judge_agreement(arms, scores, [j for j in jorder if (scores / j).exists()]))
        pr = []
        for jk in jorder:
            pp = scores / f"parse_{jk}.json"
            if pp.exists():
                pr += json.loads(pp.read_text())
        write_csv(out / "judge_parse.csv", pr)
        tr = []
        for a in arms:
            g = gens / f"{a.name}.json"
            if g.exists():
                tr += [{"arm": a.name, **t} for t in json.loads(g.read_text(encoding="utf-8")).get("trace", [])]
        write_csv(out / "drift_trace.csv", tr)
        (out / "arms.json").write_text(json.dumps([a.to_dict() for a in arms], indent=1))
        save_summary(partial=partial, judges=res, n_arms_planned=len(arms),
                     n_arms_generated=sum((gens / f"{a.name}.json").exists() for a in arms),
                     wall_hours=(time.time() - t0) / 3600, n_items_per_arm=n_items, max_new_tokens=T,
                     ledger_per_unit={k: ledger.per_unit(k) for k in ledger.obs})

    # ---- plan by role ---------------------------------------------------------------------------
    rs = lambda arms: [resolve_alpha(a, norms) for a in arms]  # noqa: E731
    if role == "select":
        armsA = rs(build_select_A(cfg, n_layers, sess.get("anchor")))
    elif role == "agreement":
        armsA = rs(build_agreement(cfg, n_layers))
    elif role == "grid":
        armsA = rs(build_grid_session(cfg, sess))
    else:
        armsA = rs(build_report(cfg, pin, n_layers, only=sess.get("only_arms")))
        state["base"] = "dm_best"
    state["arms"] = list(armsA)
    gen_jobs(armsA)
    judge_jobs(armsA, primary, report)

    if role == "select":
        bp = work / "baseline.json"
        rowsA, _, _ = arm_rows(armsA, scores / primary, gens, counts, qpos_of, meta=meta)
        grid = [a for a in armsA if a.role == "grid"]
        pinned = (cfg.get("baseline_pins") or {}).get(session) or (cfg.get("baseline_pins") or {}).get(str(session))
        scored_grid = [r for r in rowsA if r["arm"] in {a.name for a in grid}]
        if bp.exists():
            b = json.loads(bp.read_text())
        elif not pinned and not scored_grid:
            log("NO GRID ARM JUDGED before the deadline: phase B skipped, nothing to pin")
            b = None
        elif pinned:
            l = grid_layers(n_layers, [pinned["layer_frac"]])[0]
            b = {"arm": f"dm_l{l}_r{_f(pinned['ratio'])}", "source": "pinned in configs/c3_select.yaml"}
        else:
            best = pick_base(rowsA, {a.name for a in grid})
            b = {"arm": best["arm"], "source": f"best grid DiffMean on q0-29 under judge {primary} (LSS, then LFS, then OR)",
                 "lss": best["lss"], "lfs": best["lfs"], "or": best["or"], "lq": best["lq"]}
    if role == "select" and b is not None:
        base_arm = next((a for a in armsA if a.name == b["arm"]), None)
        if base_arm is None:
            raise ValueError(f"pinned baseline {b['arm']} ({b.get('source')}) is not a point of the grid "
                             f"{sorted(a.name for a in grid)}: baseline_pins layer_frac/ratio must be grid values "
                             f"of configs/c3_select.yaml")
        b.update({"layer": base_arm.layer, "ratio": base_arm.ratio, "alpha": base_arm.alpha,
                  "median_norm": norms[base_arm.layer], "edge": edge_flags(base_arm, grid)})
        lape_rows = [r for r in rowsA if r["kind"] == "lape"]
        if lape_rows:
            bl = max(lape_rows, key=lambda r: (r["lss"], r["lfs"]))
            b["best_lape"] = {"arm": bl["arm"], "lss": bl["lss"]}
        bp.write_text(json.dumps(b, indent=1))
        shutil.copy(bp, out / "baseline.json")
        state["base"] = b["arm"]
        log(f"PINNED BASE: {b}")
        if b["edge"]:
            log(f"WARNING: pinned base sits at the grid edge {b['edge']}")
        armsB = rs(build_select_B(cfg, base_arm))
        state["arms"] = list(armsA) + armsB
        gen_jobs(armsB)
        armsAll = state["arms"]
    else:
        armsAll = state["arms"]
    # free the generator files once nothing will generate any more (disk: Llama 16 GB + two judges)
    models.free()
    if cfg.get("release_generator", True) and Path(cfg["model"]).is_dir() and str(store) in cfg["model"] \
            and cfg["model"] not in {jpaths.get(k) for k in jorder} \
            and all(judges[k]["id"] != cfg["model_used"] for k in jorder):
        shutil.rmtree(cfg["model"], ignore_errors=True)
        log(f"released generator files {cfg['model']}")
    judge_jobs(armsAll, primary, report)
    # secondary judges over every arm: base, references and components first, then the grid
    pri = {"core": 0, "report": 0, "confirmatory": 1, "control": 1, "exploratory": 1, "lape": 2, "anchor": 2, "grid": 3}
    b_arm = next((a for a in armsAll if a.name == state["base"]), None)
    on_slice = lambda a: b_arm is not None and a.role == "grid" and (a.layer == b_arm.layer or a.ratio == b_arm.ratio)  # noqa: E731
    # planned: base, references, components, LAPE, the base's layer row + ratio column; the rest of the grid only if time remains
    order = sorted(armsAll, key=lambda a: (0 if a.name == state["base"] else 1, 2.5 if on_slice(a) else pri.get(a.role, 4)))
    for jk in jorder[1:]:
        if jpaths.get(primary) and cfg.get("release_judges", True) and str(store) in jpaths[primary] \
                and all(judges[k]["id"] != judges[primary]["id"] for k in jorder[jorder.index(jk):]) \
                and judges[primary]["id"] != cfg["model_used"]:
            models.free()
            shutil.rmtree(jpaths[primary], ignore_errors=True)
        judge_jobs(order, jk, report)
    models.free()
    report(partial=False)
    rows_out = []
    sha = _git_sha()
    for jk in jorder:
        p = out / f"results_{jk}.csv"
        if not p.exists():
            continue
        import csv
        for r in csv.DictReader(open(p, encoding="utf-8")):
            rows_out.append([f"c3-{stage}-s{session}", time.strftime("%Y-%m-%d"), sha, "c3", r["arm"], "-",
                             f"{'q30-69 report' if role == 'report' else 'q0-29 select'} ({n_items} items)", f"s{session}",
                             f"lss_{jk}", r["lss"], "",
                             f"lfs={r['lfs']} or={r['or']} lq={r['lq']} judge={jk} model={cfg['model_used']}"
                             f"{' FALLBACK' if summary.get('fallback') else ''} T={T}", ""])
    import csv
    with open(out / "runs_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "date", "commit", "cycle", "variant", "seed", "split", "fold", "metric", "value",
                    "gpu_hours", "notes", "data_hash"])
        w.writerows(rows_out)
    (out / "config_used.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}))
    failed = sorted(f.name[:-len(".failed.json")] for f in gens.glob("*.failed.json"))
    if failed:
        write_csv(out / "failed_arms.csv", [json.loads((gens / f"{n}.failed.json").read_text()) | {"arm": n} for n in failed])
        log(f"FAILED ARMS (sanity; not results): {failed}")
    done_primary = sum((scores / primary / f"{a.name}.json").exists() for a in armsAll)
    status = "DONE" if done_primary == len([a for a in armsAll if not (a.manual and not allow_expl)]) else "INCOMPLETE"
    save_summary(status=status, base=state["base"], n_scored_primary=done_primary, failed_arms=failed)
    log(f"C3 done: {status}; {done_primary}/{len(armsAll)} arms scored by {primary}; {(time.time() - t0) / 3600:.2f} h")
    return 0 if done_primary > 0 else 6


def _git_sha():
    from .stages import git_sha
    return os.environ.get("CI_SHA", "")[:7] or git_sha()
