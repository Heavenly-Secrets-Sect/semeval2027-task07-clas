"""Stage c2_night: Fox-style decision-step steering ablation (cycle C2). See decision.py for the design.

    python -m clas_steer.stages c2_night --config configs/c2_night.yaml --out OUT --work WORK --session K

Session 1: base + none + heads + decision-steps. Session 2: base + none + gate + all three.
Both sessions: smoke gate -> stats -> baseline (pinned or mini-sweep) -> generate arms (deadline) ->
judge arms in chunks (deadline) -> report. Every phase skips work already on disk (resume-safe) and a
partial report is written after every judge chunk.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import langs as L
from .collect import LangStats, collect_stats
from .data import download, load_lines
from .decision import Arm, DecisionController, generate_decision, score_heads, select_heads
from .hf_auth import get_token, preflight_model
from .lid import load_lid
from .metrics import bootstrap_lss, ci, harmonic, make_resamples
from .stages import (Models, Spec, git_sha, load_scores, log, make_items, run_scoring, summarize,
                     write_csv)


class SmokeError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------
# arm plan (pure)
def _f(x) -> str:
    return f"{x:g}"


def build_arms(cfg: dict, session: int, layer: int, alpha: float) -> list:
    """Arms of one session, baseline and reference first, then seed 42's arms of every family, then the
    next seed, ... so that a budget cut leaves complete seeds. Names are unique and stable."""
    plan = cfg["plan"]
    groups = plan.get(session, plan.get(str(session)))
    if groups is None:
        raise ValueError(f"no plan for session {session}")
    seeds = [int(s) for s in cfg.get("seeds", [42, 123, 2024])]
    H, ST, G, A3 = cfg["heads"], cfg["steps"], cfg["gate"], cfg["all3"]
    mk = lambda **kw: Arm(layer=layer, **kw)  # noqa: E731
    arms = [mk(name="base", family="base", alpha=alpha), mk(name="none", family="none", alpha=0.0)]
    seeded, unseeded = {s: [] for s in seeds}, []
    if "steps" in groups:
        for K in ST["ks"]:
            for m in ST["alpha_mult"]:
                n = f"steps_k{K}_m{_f(m)}"
                unseeded.append(mk(name=n, family=n, alpha=alpha * m, steps_k=int(K)))
    if "gate" in groups:
        for tau in G["taus"]:
            n = f"gate_t{_f(tau)}"
            unseeded.append(mk(name=n, family=n, alpha=alpha, gate=True, tau=float(tau), lam_min=G["lam_min"]))
    for s in seeds:
        if "heads" in groups:
            for b in H["betas"]:
                fam = f"heads_b{_f(b)}"
                seeded[s].append(mk(name=f"{fam}_s{s}", family=fam, alpha=alpha, heads=True, beta=float(b), seed=s))
            fam = f"heads_alone_b{_f(H['alone_beta'])}"
            seeded[s].append(mk(name=f"{fam}_s{s}", family=fam, alpha=0.0, heads=True, beta=float(H["alone_beta"]), seed=s))
        if "all3" in groups:
            for m in A3["alpha_mult"]:
                for tau in A3["taus"]:
                    fam = f"all3_b{_f(A3['beta'])}_k{A3['k']}_m{_f(m)}_t{_f(tau)}"
                    seeded[s].append(mk(name=f"{fam}_s{s}", family=fam, alpha=alpha * m, heads=True,
                                        beta=float(A3["beta"]), steps_k=int(A3["k"]), gate=True, tau=float(tau),
                                        lam_min=G["lam_min"], seed=s))
    out = list(arms) + unseeded
    for s in seeds:
        out += seeded[s]
    names = [a.name for a in out]
    assert len(names) == len(set(names)), "duplicate arm names"
    return out


def sweep_arms(cfg: dict, n_layers: int) -> list:
    sw = cfg["baseline_sweep"]
    ls = sorted({min(n_layers - 1, max(0, round(f * n_layers))) for f in sw["layer_fracs"]})
    return [Arm(name=f"sweep_L{l}_a{_f(a)}", family="sweep", alpha=float(a), layer=l) for l in ls for a in sw["alphas"]]


# ----------------------------------------------------------------------------------------------
# analysis (pure): the kill criterion
def family_verdict(base_point: float, base_boot: np.ndarray, fam_points: list, fam_boots: list) -> dict:
    """fam_points: LSS per seed; fam_boots: bootstrap LSS arrays [B] per seed (same resamples as base).
    Gain = mean over seeds minus baseline. Threshold = max(SD over seeds, SD of the paired bootstrap
    difference) = 1 SD. `beats` when gain > threshold; `ci_excludes_0` on the paired bootstrap."""
    gain = float(np.mean(fam_points) - base_point)
    seed_sd = float(np.std(fam_points, ddof=1)) if len(fam_points) > 1 else 0.0
    d = np.mean(np.stack(fam_boots), axis=0) - base_boot
    boot_sd = float(d.std())
    lo, hi = ci(d)
    thr = max(seed_sd, boot_sd)
    return {"n_seeds": len(fam_points), "lss_mean": float(np.mean(fam_points)), "gain": gain,
            "seed_sd": seed_sd, "boot_sd": boot_sd, "threshold": thr, "ci_lo": lo, "ci_hi": hi,
            "beats": bool(gain > thr), "ci_excludes_0": bool(lo > 0 or hi < 0)}


def kill_verdict(rows: list) -> dict:
    """rows: family_verdict dicts with a 'family' key (excluding base/none/heads_alone). Park the idea
    when no family beats the baseline by more than 1 SD."""
    win = [r["family"] for r in rows if r["beats"]]
    return {"kill": len(win) == 0, "winners": win, "n_families": len(rows)}


# ----------------------------------------------------------------------------------------------
def calib_prompts(flores: dict, langs: list, n: int, seed: int) -> list:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        lang = langs[i % len(langs)]
        out.append(rng.choice(flores[lang]))
    return out


def get_heads(cfg, models, stats, flores, seed: int, work: Path) -> dict:
    p = work / "heads" / f"seed{seed}.json"
    hc = cfg["heads"]
    if p.exists():
        raw = json.loads(p.read_text())
        scores = {(l, h): s for l, h, s in raw["scores"]}
    else:
        model, tok = models.gen()
        prompts = calib_prompts(flores, hc["calib_langs"], hc["n_calib"], seed)
        scores = score_heads(model, tok, prompts, stats, default_lang=hc.get("default_lang", "en"),
                             layer_min_frac=hc["layer_min_frac"], batch_size=hc.get("batch", 8))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"seed": seed, "scores": [[l, h, s] for (l, h), s in scores.items()]}))
    sel = select_heads(scores, hc["frac"])
    return {"scores": scores, "selected": sel}


def gen_arm(cfg, models, stats, flores, qs, arm: Arm, gens: Path, work: Path):
    path = gens / f"{arm.name}.json"
    if path.exists():
        log(f"gen {arm.name}: cached")
        return
    model, tok = models.gen()
    items = make_items(cfg, qs, Spec(arm.name, "none"))
    sel = []
    if arm.heads:
        sel = get_heads(cfg, models, stats, flores, arm.seed, work)["selected"]
    ctrl = None
    if arm.name != "none" and (arm.alpha != 0 or (arm.heads and arm.beta != 1.0)):
        ctrl = DecisionController(stats, arm, arm.layer, sel).attach(model)
    trace, t0 = [], time.time()
    try:
        outs = generate_decision(model, tok, items, ctrl, arm, max_new_tokens=cfg["max_new_tokens"],
                                 batch_size=cfg.get("batch_size", 32), trace=trace)
    finally:
        if ctrl is not None:
            ctrl.detach()
    by_step = {}
    for e in trace:
        d = by_step.setdefault(e["step"], {"jsd": [], "lam": []})
        d["jsd"].append(e["jsd"]); d["lam"].append(e["lam"])
    trace_rows = [{"step": s, "jsd": float(np.mean(v["jsd"])), "lam": float(np.mean(v["lam"])), "n": len(v["jsd"])}
                  for s, v in sorted(by_step.items())]
    gens.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "name": arm.name, "kind": "c2", "steer": {"layers": [arm.layer], "alpha": arm.alpha},
        "lape_rate": 0, "lape_strength": 0, "round": f"s{arm.seed}" if arm.seed is not None else "-",
        "extra": {"variant": arm.family, "arm": arm.to_dict(), "n_heads": len(sel),
                  "heads": [list(h) for h in sel][:200]},
        "seconds": time.time() - t0, "trace": trace_rows,
        "items": [{**{k: it[k] for k in ("src", "tgt", "qidx", "question")}, "output": o}
                  for it, o in zip(items, outs)]}, ensure_ascii=False), encoding="utf-8")
    log(f"gen {arm.name}: {len(items)} items in {time.time() - t0:.0f}s (heads={len(sel)})")


# ----------------------------------------------------------------------------------------------
def smoke_gate(cfg, models, qs, flores, work: Path):
    """Fail fast (minutes) if imports, data, hooks, the manual decode loop or the output format are broken."""
    log("smoke gate: start")
    if not all(len(qs[c]) >= 2 for c in cfg["sources"] + cfg["targets"]):
        raise SmokeError("validation questions missing for some language")
    try:
        load_lid()
    except Exception as e:  # noqa: BLE001
        raise SmokeError(f"fastText LID unavailable (compliance would be meaningless): {type(e).__name__}: {e}")
    model, tok = models.gen()
    from .model import generate as hf_generate
    sc = dict(cfg)
    sc["n_q"] = 2
    items = make_items(sc, qs, Spec("smoke", "none"))[:8]
    arm0 = Arm(name="smoke", family="smoke", alpha=0.0)
    mine = generate_decision(model, tok, items, None, arm0, max_new_tokens=8, batch_size=8)
    ref = hf_generate(model, tok, items, None, max_new_tokens=8, batch_size=8)
    agree = []
    for a, b in zip(mine, ref):
        n = max(len(a), len(b), 1)
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        agree.append(k / n)
    log(f"smoke gate: manual loop vs HF generate prefix agreement {np.mean(agree):.2f}")
    if float(np.mean(agree)) < 0.6:
        raise SmokeError(f"manual decode loop disagrees with HF generate ({np.mean(agree):.2f})")
    # tiny stats on 3 languages, then every hook path on 8 items
    codes = [c for c in ("en", "fr", "de") if c in flores]
    st = collect_stats(model, tok, {c: flores[c] for c in codes}, probe_layers=[], n_sent=16, max_len=32,
                       batch_size=8, log=lambda *a: None)
    n_layers = st.n_layers
    layer = n_layers // 2
    si = [dict(it, src="fr", tgt="de") for it in items]
    arm = Arm(name="smoke_all3", family="smoke", alpha=8.0, heads=True, beta=0.0, steps_k=2, gate=True, layer=layer, seed=0)
    sc_ = score_heads(model, tok, [flores["fr"][i] for i in range(8)], st, "en", cfg["heads"]["layer_min_frac"], 8)
    sel = select_heads(sc_, 0.02, min_score=-1e9)
    if not sel or not all(np.isfinite(list(sc_.values()))):
        raise SmokeError("head score produced no finite heads")
    ctrl = DecisionController(st, arm, layer, sel).attach(model)
    trace = []
    try:
        generate_decision(model, tok, si, ctrl, arm, max_new_tokens=4, batch_size=8, trace=trace)
    finally:
        ctrl.detach()
    if ctrl.calls["delta"] == 0 or ctrl.calls["q"] == 0 or not trace:
        raise SmokeError(f"hooks did not fire: {ctrl.calls}, trace={len(trace)}")
    if not (0.0 <= trace[0]["lam"] <= 1.0 and 0.0 <= trace[0]["jsd"] <= 1.0):
        raise SmokeError(f"gate values out of range: {trace[0]}")
    log(f"smoke gate: OK (heads={len(sel)}, hook calls={ctrl.calls}, first-step jsd={trace[0]['jsd']:.3f} "
        f"lam={trace[0]['lam']:.3f})")
    (work / "smoke_ok.json").write_text(json.dumps({"agree": float(np.mean(agree)), "calls": ctrl.calls}))


# ----------------------------------------------------------------------------------------------
def resolve_baseline(cfg, models, stats, flores, qs, lid, gens, scores, work: Path, deadline: float) -> tuple:
    """Return (layer, alpha). Pinned in the config (C1 best) or chosen by a mini-sweep on the proxy."""
    bp = work / "baseline.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        return int(b["layer"]), float(b["alpha"])
    pin = cfg.get("baseline", "auto")
    n_layers = stats.n_layers
    if isinstance(pin, dict):
        layer = int(pin["layer"]) if "layer" in pin else int(round(pin["layer_frac"] * n_layers))
        res = (layer, float(pin["alpha"]))
        bp.write_text(json.dumps({"layer": res[0], "alpha": res[1], "source": "pinned"}))
        return res
    arms = sweep_arms(cfg, n_layers)
    arms_done = []
    for a in arms:
        if arms_done and deadline is not None and time.time() > deadline:   # the mini-sweep must not eat the whole budget
            break
        gen_arm(cfg, models, stats, flores, qs, a, gens, work)
        arms_done.append(a)
    arms = arms_done
    run_scoring(cfg, models, [a.name for a in arms], gens, scores, lid)
    rows, _ = summarize(cfg, scores, gens, [a.name for a in arms], cfg["_pairs"])
    best = max(rows, key=lambda r: (r["harmonic"], r["compliance"]))
    layer, alpha = int(best["layer"]), float(best["alpha"])
    bp.write_text(json.dumps({"layer": layer, "alpha": alpha, "source": "mini-sweep", "best": best["config"],
                              "sweep": [{k: r[k] for k in ("config", "harmonic", "compliance")} for r in rows]}))
    write_csv(work / "sweep_rows.csv", rows)
    # the sweep winner is also the baseline arm (identical generation): reuse it
    for d, ext in ((gens, ".json"), (scores, ".json")):
        src = d / f"{best['config']}{ext}"
        if src.exists() and not (d / f"base{ext}").exists():
            obj = json.loads(src.read_text(encoding="utf-8"))
            obj["name"] = "base"
            (d / f"base{ext}").write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return layer, alpha


def report(cfg, session, arms, gens: Path, scores: Path, out: Path, stats_meta: dict, t_start: float, partial: bool):
    scored = [a for a in arms if (scores / f"{a.name}.json").exists()]
    names = [a.name for a in scored]
    if "base" not in names:
        log("report: baseline not scored yet")
        return None
    rows, boots = summarize(cfg, scores, gens, names, cfg["_pairs"])
    by = {r["config"]: r for r in rows}
    for r in rows:
        d = boots[r["config"]] - boots["base"]
        r["delta_vs_base"] = float(d.mean()); r["delta_lo"], r["delta_hi"] = ci(d)
    write_csv(out / ("results_partial.csv" if partial else "results_all.csv"), rows)
    fams = {}
    for a in scored:
        if a.family not in ("base", "none", "sweep"):
            fams.setdefault(a.family, []).append(a)
    fam_rows = []
    for fam, members in fams.items():
        v = family_verdict(by["base"]["harmonic"], boots["base"], [by[m.name]["harmonic"] for m in members],
                           [boots[m.name] for m in members])
        a0 = members[0]
        v.update({"family": fam, "component": ("heads_alone" if fam.startswith("heads_alone") else
                  "all3" if fam.startswith("all3") else "heads" if fam.startswith("heads") else
                  "steps" if fam.startswith("steps") else "gate"),
                  "compliance": float(np.mean([by[m.name]["compliance"] for m in members])),
                  "relevance": float(np.mean([by[m.name]["relevance"] for m in members])),
                  "quality": float(np.mean([by[m.name]["quality"] for m in members])),
                  "alpha": a0.alpha, "beta": a0.beta, "steps_k": a0.steps_k, "tau": a0.tau if a0.gate else ""})
        fam_rows.append(v)
    fam_rows.sort(key=lambda r: -r["gain"])
    write_csv(out / ("ablation_partial.csv" if partial else "ablation.csv"), fam_rows)
    judged = [r for r in fam_rows if r["component"] != "heads_alone"]
    kv = kill_verdict(judged)
    summ = {"stage": cfg["_stage"], "session": session, "model": cfg["model"], "sha": git_sha(), "partial": partial,
            "baseline": {"layer": arms[0].layer, "alpha": arms[0].alpha, "lss": by["base"]["harmonic"],
                         "ci": [by["base"]["ci_lo"], by["base"]["ci_hi"]]},
            "none_lss": by.get("none", {}).get("harmonic"), "kill": kv,
            "best_family": fam_rows[0]["family"] if fam_rows else None,
            "n_arms_scored": len(names), "n_arms_planned": len(arms), "wall_hours": (time.time() - t_start) / 3600,
            "note": "SD threshold = max(seed SD, paired-bootstrap SD); best-of-grid selection on the same questions is optimistic"}
    (out / ("summary_partial.json" if partial else "summary.json")).write_text(json.dumps(summ, indent=2))
    return summ


# ----------------------------------------------------------------------------------------------
def run(stage: str, config_path: str, out: Path, work: Path, session: int, require_gpu: bool = False, overrides=()) -> int:
    t_start = time.time()
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["_stage"] = stage
    if require_gpu and not torch.cuda.is_available():
        log("no CUDA GPU visible"); return 2
    budget = float(os.environ.get("BUDGET_HOURS") or cfg.get("budget_hours", 8)) * 3600
    gen_deadline, score_deadline = t_start + cfg.get("gen_frac", 0.6) * budget, t_start + cfg.get("score_frac", 0.85) * budget
    token = get_token()
    out, work = Path(out), Path(work)
    gens, scores = work / "gens", work / "scores"
    for p in (out, work / "cache", gens, scores):
        p.mkdir(parents=True, exist_ok=True)
    for m in {cfg["model"], cfg.get("judge_model", cfg["model"])}:
        log(f"preflight {m}: {preflight_model(m, token)}")
    data_dir, codes = cfg.get("data_dir", "data"), cfg["langs"]
    download(data_dir, codes)
    flores = load_lines(data_dir, "train", codes, cfg["n_sent"])
    qs = load_lines(data_dir, "validation", codes, cfg["n_q"])
    cfg["_pairs"] = [(s, t) for s in cfg["sources"] for t in cfg["targets"] if s != t]
    models = Models(cfg, token)
    if cfg.get("smoke_gate", True) and not (work / "smoke_ok.json").exists():
        try:
            smoke_gate(cfg, models, qs, flores, work)
        except SmokeError as e:
            log(f"SMOKE GATE FAILED: {e}")
            return 4
    lid = load_lid()

    sp = work / "cache" / "stats.pt"
    if sp.exists():
        stats = LangStats.load(sp)
        log("stats: cached")
    else:
        model, tok = models.gen()
        stats = collect_stats(model, tok, flores, probe_layers=[], n_sent=cfg["n_sent"], max_len=cfg.get("max_len", 64),
                              batch_size=cfg.get("collect_batch", 16), log=log,
                              meta={"model": cfg["model"], "dtype": str(next(model.parameters()).dtype)})
        stats.save(sp)
        del model, tok   # a live local keeps the generator on the GPU, so Models.free() cannot release it before the judge loads (OOM in C1 and C2, 2026-12-03)

    layer, alpha = resolve_baseline(cfg, models, stats, flores, qs, lid, gens, scores, work, gen_deadline)
    log(f"baseline: layer {layer} alpha {alpha}")
    arms = build_arms(cfg, session, layer, alpha)
    (out / "arms.json").write_text(json.dumps([a.to_dict() for a in arms], indent=1))
    for a in arms:
        if time.time() > gen_deadline:
            log(f"gen deadline reached; skipping remaining arms from {a.name}")
            break
        gen_arm(cfg, models, stats, flores, qs, a, gens, work)
    todo = [a.name for a in arms if (gens / f"{a.name}.json").exists() and not (scores / f"{a.name}.json").exists()]
    chunk = int(cfg.get("score_chunk", 6))
    for i in range(0, len(todo), chunk):
        if time.time() > score_deadline:
            log("score deadline reached; remaining arms stay unscored")
            break
        run_scoring(cfg, models, todo[i:i + chunk], gens, scores, lid)
        report(cfg, session, arms, gens, scores, out, stats.meta, t_start, partial=True)
    models.free()
    summ = report(cfg, session, arms, gens, scores, out, stats.meta, t_start, partial=False)
    trace_rows = []
    for a in arms:
        g = gens / f"{a.name}.json"
        if g.exists():
            for t in json.loads(g.read_text(encoding="utf-8")).get("trace", []):
                trace_rows.append({"config": a.name, **t})
    write_csv(out / "gate_trace.csv", trace_rows)
    import shutil
    for f in ("baseline.json", "sweep_rows.csv"):
        if (work / f).exists():
            shutil.copy(work / f, out / f)
    for d in ("gens", "scores"):          # per-arm generations and per-item judge scores ride in the success zip
        shutil.copytree(work / d, out / d, dirs_exist_ok=True)
    (out / "heads").mkdir(exist_ok=True)
    for f in (work / "heads").glob("*.json"):
        shutil.copy(f, out / "heads" / f.name)
    (out / "config_used.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}))
    log(f"done in {(time.time() - t_start) / 3600:.2f} h; verdict: {summ['kill'] if summ else 'no baseline score'}")
    return 0 if summ else 6
