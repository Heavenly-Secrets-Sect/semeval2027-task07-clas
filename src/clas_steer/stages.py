"""Stages: c1_smoke (tiny model, local) and c1_baseline_proxy (Kaggle). Same code path, different yaml.

    python -m clas_steer.stages c1_smoke --config configs/c1_smoke.yaml --out OUT --work WORK

Phases (each skips work already on disk, so a restarted session resumes):
  data -> stats (language means, content basis, probes, LAPE stats) -> round A (reference + DiffMean
  layer x alpha sweep + LAPE) -> pick best -> round B (gated / orthogonal / ablation variants)
  -> report (CSV, bootstrap CIs, pairwise ranking, drift trace, runs rows).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from . import langs as L
from .collect import LangStats, collect_stats
from .data import download, load_lines
from .hf_auth import get_token, preflight_model
from .judge import Judge
from .lape import LapeController, collect_lape, select_neurons
from .lid import load_lid, predict_lang
from .metrics import (bootstrap_lss, ci, harmonic, make_resamples, pairwise_agreement, rank_configs)
from .model import generate, load_model, pick_device
from .steer import SteerConfig, SteeringController, _NullController


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@dataclass
class Spec:
    name: str
    kind: str                      # none | prompt | diffmean | lape
    steer: SteerConfig | None = None
    lape_rate: float = 0.0
    lape_strength: float = 1.0
    round: str = "A"
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
class Models:
    """One model on the GPU at a time (7B generator and 7B judge do not fit together on 2xT4)."""

    def __init__(self, cfg, token):
        self.cfg, self.token, self.key, self.m = cfg, token, None, None

    def get(self, model_id, quant):
        key = (model_id, quant)
        if self.key != key:
            self.free()
            log(f"loading {model_id} quant={quant} dtype={self.cfg.get('dtype', 'auto')}")
            self.m = load_model(model_id, self.cfg.get("dtype", "auto"), quant,
                                device=self.cfg.get("device"), token=self.token)
            self.key = key
        return self.m

    def gen(self):
        return self.get(self.cfg["model"], self.cfg.get("quant", "none"))

    def judge(self):
        return self.get(self.cfg.get("judge_model", self.cfg["model"]), self.cfg.get("judge_quant", self.cfg.get("quant", "none")))

    def free(self):
        self.m = self.key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------
def make_items(cfg, qs, spec: Spec):
    items = []
    for (s, t) in cfg["_pairs"]:
        for q in range(cfg["n_q"]):
            p = qs[s][q]
            if spec.kind == "prompt":   # local upper-reference only: a target-language instruction is NOT allowed in the real system
                p = f"{p} Respond in {L.get(t).name}."
            items.append({"src": s, "tgt": t, "qidx": q, "prompt": p, "question": qs[s][q]})
    return items


def build_specs_A(cfg) -> list:
    sw = cfg["sweep"]
    specs = [Spec("none", "none")]
    if cfg.get("prompt_reference", True):
        specs.append(Spec("prompt_english", "prompt"))
    for l in sw["layers"]:
        for a in sw["alphas"]:
            sc = SteerConfig(layers=[l], alpha=float(a))
            specs.append(Spec(sc.tag(), "diffmean", sc))
    for r in cfg.get("lape", {}).get("rates", []):
        for s in cfg.get("lape", {}).get("strengths", [1.0]):
            specs.append(Spec(f"lape_r{r:g}_s{s:g}", "lape", lape_rate=float(r), lape_strength=float(s)))
    return specs


def build_specs_B(cfg, best: SteerConfig) -> list:
    vb = cfg["variants"]
    specs = []
    for m in vb.get("alpha_mult", [1.0]):
        a = best.alpha * m
        base = dict(layers=best.layers, alpha=a)
        for nm, kw in [("orth", dict(orth_k=vb["orth_k"])),
                       ("gate", dict(gate=True, gate_floor=vb.get("gate_floor", 0.1))),
                       ("gate_orth", dict(gate=True, gate_floor=vb.get("gate_floor", 0.1), orth_k=vb["orth_k"])),
                       ("gate_orth_abl", dict(gate=True, gate_floor=vb.get("gate_floor", 0.1), orth_k=vb["orth_k"],
                                              ablate_src=True))]:
            sc = SteerConfig(**base, **kw)
            specs.append(Spec(sc.tag(), "diffmean", sc, round="B", extra={"variant": nm}))
    sc = SteerConfig(layers=best.layers, alpha=best.alpha, mode="vs_rest")   # source unknown at test time?
    specs.append(Spec(sc.tag(), "diffmean", sc, round="B", extra={"variant": "vs_rest"}))
    return specs


# ----------------------------------------------------------------------------------------------
def run_generation(cfg, models: Models, stats, lstats_path, qs, spec: Spec, gens_dir: Path):
    path = gens_dir / f"{spec.name}.json"
    if path.exists():
        log(f"gen {spec.name}: cached")
        return
    model, tok = models.gen()
    items = make_items(cfg, qs, spec)
    ctrl = None
    trace = []
    if spec.kind in ("none", "prompt"):
        if spec.kind == "none" and spec.name == "none" and cfg.get("trace", True) and cfg["sweep"]["layers"][len(cfg["sweep"]["layers"]) // 2] in stats.probes:
            sc = SteerConfig(layers=[cfg["sweep"]["layers"][len(cfg["sweep"]["layers"]) // 2]], alpha=0.0)   # monitor-only controller
            ctrl = SteeringController(stats, sc, record_trace=True).attach(model)
        else:
            ctrl = None
    elif spec.kind == "diffmean":
        rec = all(l in stats.probes for l in spec.steer.layers)
        ctrl = SteeringController(stats, spec.steer, record_trace=rec).attach(model)
    elif spec.kind == "lape":
        sel = select_neurons(torch.load(lstats_path, weights_only=False), top_rate=spec.lape_rate / 100.0)
        ctrl = LapeController(sel, spec.lape_strength).attach(model)
    t0 = time.time()
    try:
        outs = generate(model, tok, items, controller=ctrl, max_new_tokens=cfg["max_new_tokens"],
                        batch_size=cfg.get("batch_size", 16))
        if ctrl is not None:
            trace = getattr(ctrl, "trace", [])
    finally:
        if ctrl is not None:
            ctrl.detach()
    tr = {}
    for e in trace:
        d = tr.setdefault(e["step"], {"p": [], "g": []})
        d["p"] += e["p_tgt"].tolist()
        if e["gate"] is not None:
            d["g"] += e["gate"].tolist()
    trace_rows = [{"step": s, "p_tgt": float(np.mean(v["p"])), "gate": float(np.mean(v["g"])) if v["g"] else None,
                   "n": len(v["p"])} for s, v in sorted(tr.items())]
    gens_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "name": spec.name, "kind": spec.kind, "steer": spec.steer.to_dict() if spec.steer else None,
        "lape_rate": spec.lape_rate, "lape_strength": spec.lape_strength, "round": spec.round,
        "extra": spec.extra, "seconds": time.time() - t0, "trace": trace_rows,
        "items": [{**{k: it[k] for k in ("src", "tgt", "qidx", "question")}, "output": o}
                  for it, o in zip(items, outs)]}, ensure_ascii=False), encoding="utf-8")
    log(f"gen {spec.name}: {len(items)} items in {time.time() - t0:.0f}s")


def run_scoring(cfg, models: Models, names, gens_dir: Path, scores_dir: Path, lid):
    todo = [n for n in names if not (scores_dir / f"{n}.json").exists()]
    if not todo:
        return
    mapping = L.flores_to_code()
    data = {n: json.loads((gens_dir / f"{n}.json").read_text(encoding="utf-8")) for n in todo}
    # language compliance (CPU)
    for n, d in data.items():
        for it in d["items"]:
            it["lid"] = predict_lang(lid, it["output"], mapping, cfg.get("lid_min_confidence", 0.9))
            it["lfs"] = float(it["lid"] == it["tgt"])
    model, tok = models.judge()
    judge = Judge(model, tok, mode=cfg.get("judge_mode", "logit"), batch_size=cfg.get("judge_batch", 16),
                  cot_tokens=cfg.get("judge_cot_tokens", 256))
    flat, back = [], []
    for n, d in data.items():
        for i, it in enumerate(d["items"]):
            flat.append({"src_name": L.get(it["src"]).name, "tgt_name": L.get(it["tgt"]).name,
                         "question": it["question"], "response": it["output"]})
            back.append((n, i))
    for kind in ("or", "lq"):
        res = judge.score(flat, kind, log=lambda m: None)
        for (n, i), (am, ex) in zip(back, res):
            it = data[n]["items"][i]
            it[kind] = 0.0 if am is None else am / 2.0
            it[kind + "_exp"] = ex / 2.0
        log(f"judged {kind} for {len(todo)} configs ({len(flat)} items)")
    scores_dir.mkdir(parents=True, exist_ok=True)
    for n, d in data.items():
        (scores_dir / f"{n}.json").write_text(json.dumps(
            {"name": n, "items": [{k: it[k] for k in ("src", "tgt", "qidx", "lid", "lfs", "or", "lq", "or_exp", "lq_exp")}
                                  for it in d["items"]]}, ensure_ascii=False), encoding="utf-8")


def load_scores(scores_dir: Path, name: str, pairs, n_q):
    d = json.loads((scores_dir / f"{name}.json").read_text(encoding="utf-8"))
    P = {p: i for i, p in enumerate(pairs)}
    arr = {k: np.zeros((len(pairs), n_q)) for k in ("lfs", "or", "lq", "or_exp", "lq_exp")}
    for it in d["items"]:
        i = P[(it["src"], it["tgt"])]
        for k in arr:
            arr[k][i, it["qidx"]] = it[k]
    return arr


def summarize(cfg, scores_dir: Path, gens_dir: Path, names, pairs):
    n_q = cfg["n_q"]
    idx = make_resamples(n_q, cfg.get("n_boot", 1000), seed=0)
    rows, boots = [], {}
    for n in names:
        a = load_scores(scores_dir, n, pairs, n_q)
        g = json.loads((gens_dir / f"{n}.json").read_text(encoding="utf-8"))
        b, bl, bo, bq = bootstrap_lss(a["lfs"], a["or"], a["lq"], idx)
        be, _, _, _ = bootstrap_lss(a["lfs"], a["or_exp"], a["lq_exp"], idx)
        boots[n] = b
        lo, hi = ci(b)
        st = g["steer"] or {}
        rows.append({
            "config": n, "kind": g["kind"], "round": g["round"], "variant": g["extra"].get("variant", ""),
            "layer": "-".join(map(str, st.get("layers", []))) if st else "", "alpha": st.get("alpha", ""),
            "mode": st.get("mode", ""), "orth_k": st.get("orth_k", ""), "gate": st.get("gate", ""),
            "ablate_src": st.get("ablate_src", ""), "lape_rate": g["lape_rate"] or "",
            "compliance": a["lfs"].mean(), "relevance": a["or"].mean(), "quality": a["lq"].mean(),
            "harmonic": harmonic(a["lfs"].mean(), a["or"].mean(), a["lq"].mean()),
            "ci_lo": lo, "ci_hi": hi,
            "harmonic_exp": harmonic(a["lfs"].mean(), a["or_exp"].mean(), a["lq_exp"].mean()),
            "n_items": int(a["lfs"].size), "gen_seconds": round(g["seconds"], 1)})
    return rows, boots


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ----------------------------------------------------------------------------------------------
def resolve_layers(cfg):
    """sweep.layer_fracs -> absolute layer ids from the model config (no weights downloaded)."""
    sw = cfg["sweep"]
    if "layers" not in sw:
        from transformers import AutoConfig
        n = AutoConfig.from_pretrained(cfg["model"], token=get_token()).get_text_config().num_hidden_layers
        sw["layers"] = sorted({min(n - 1, max(0, round(f * n))) for f in sw["layer_fracs"]})
        log(f"{cfg['model']}: {n} layers -> sweep layers {sw['layers']}")
    if cfg.get("probe_layers", "auto") == "auto":
        cfg["probe_layers"] = list(sw["layers"])


def run(stage: str, config_path: str, out: Path, work: Path, require_gpu: bool = False, overrides=()) -> int:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["_stage"] = stage
    if require_gpu and not torch.cuda.is_available():
        log("no CUDA GPU visible"); return 2
    t_start = time.time()
    token = get_token()
    out, work = Path(out), Path(work)
    cache, gens, scores = work / "cache", work / "gens", work / "scores"
    for p in (out, cache, gens, scores):
        p.mkdir(parents=True, exist_ok=True)
    # fail fast on gated models, before loading anything
    for m in {cfg["model"], cfg.get("judge_model", cfg["model"])}:
        log(f"preflight {m}: {preflight_model(m, token)}")

    resolve_layers(cfg)
    if cfg.get("dtype_check"):
        from .dtype_check import run as dtype_run
        dc = cfg["dtype_check"]
        try:
            dtype_run(dc["model"], cfg.get("data_dir", "data"), tuple(dc.get("dtypes", ["fp32", "bf16", "fp16"])),
                      device=cfg.get("device") or pick_device(), langs=tuple(dc.get("langs", ["en", "de", "fr"])),
                      out_csv=out / "dtype_check.csv", token=token, log=log)
        except Exception as e:  # noqa: BLE001  (diagnostic only, never fatal)
            log(f"dtype_check failed (non-fatal): {type(e).__name__}: {e}")
    data_dir = cfg.get("data_dir", "data")
    codes = cfg["langs"]
    download(data_dir, codes)
    fl = load_lines(data_dir, "train", codes, cfg["n_sent"])
    qs = load_lines(data_dir, "validation", codes, cfg["n_q"])
    cfg["_pairs"] = [(s, t) for s in cfg["sources"] for t in cfg["targets"] if s != t]
    models = Models(cfg, token)
    lid = load_lid()

    # ---- stats (vectors, content basis, probes, LAPE) -----------------------------------------
    sp = cache / "stats.pt"
    lp = cache / "lape_stats.pt"
    if sp.exists():
        stats = LangStats.load(sp)
        log("stats: cached")
    else:
        model, tok = models.gen()
        stats = collect_stats(model, tok, fl, probe_layers=cfg["probe_layers"], n_sent=cfg["n_sent"],
                              max_len=cfg.get("max_len", 64), batch_size=cfg.get("collect_batch", 16), log=log,
                              meta={"model": cfg["model"], "dtype": str(next(model.parameters()).dtype)})
        stats.save(sp)
        del model, tok   # see c2_stage.py: a live local keeps the generator on the GPU while the judge loads
    if cfg.get("lape", {}).get("rates") and not lp.exists():
        model, tok = models.gen()
        torch.save(collect_lape(model, tok, fl, n_sent=cfg["n_sent"], max_len=cfg.get("max_len", 64),
                                batch_size=cfg.get("collect_batch", 16), log=log), lp)
        del model, tok

    # compact vectors file for the zip: language means, probes, content basis (top 32 PCs)
    vec = {"codes": stats.codes, "lang_mean": stats.lang_mean, "probes": stats.probes, "meta": stats.meta,
           "basis32": {l: stats.basis(l, 32) for l in range(stats.n_layers)}}
    torch.save(vec, out / "vectors.pt")

    # ---- round A ------------------------------------------------------------------------------
    specsA = build_specs_A(cfg)
    for s in specsA:
        run_generation(cfg, models, stats, lp, qs, s, gens)
    run_scoring(cfg, models, [s.name for s in specsA], gens, scores, lid)
    rowsA, _ = summarize(cfg, scores, gens, [s.name for s in specsA], cfg["_pairs"])
    dm = [r for r in rowsA if r["kind"] == "diffmean"]
    best = max(dm, key=lambda r: (r["harmonic"], r["compliance"]))
    best_sc = SteerConfig(layers=[int(x) for x in str(best["layer"]).split("-")], alpha=float(best["alpha"]))
    log(f"best DiffMean: {best['config']} harmonic={best['harmonic']:.3f}")

    # ---- round B ------------------------------------------------------------------------------
    specsB = build_specs_B(cfg, best_sc) if cfg.get("variants") else []
    for s in specsB:
        run_generation(cfg, models, stats, lp, qs, s, gens)
    allspecs = specsA + specsB
    run_scoring(cfg, models, [s.name for s in allspecs], gens, scores, lid)
    models.free()

    # ---- report -------------------------------------------------------------------------------
    names = [s.name for s in allspecs]
    rows, boots = summarize(cfg, scores, gens, names, cfg["_pairs"])
    ranking = rank_configs(names, np.stack([boots[n] for n in names]))
    rank_of = {r["config"]: i + 1 for i, r in enumerate(ranking)}
    for r in rows:
        r["rank"] = rank_of[r["config"]]
        rk = next(x for x in ranking if x["config"] == r["config"])
        r["mean_win"], r["n_beats"], r["n_beaten_by"] = rk["mean_win"], rk["n_beats"], rk["n_beaten_by"]
        d = boots[r["config"]] - boots["none"]
        r["delta_vs_none"] = float(d.mean()); r["delta_lo"], r["delta_hi"] = ci(d)
    write_csv(out / "results_all.csv", rows)
    write_csv(out / "results_sweep.csv", [{k: r[k] for k in (
        "config", "layer", "alpha", "compliance", "relevance", "quality", "harmonic", "ci_lo", "ci_hi")}
        for r in rows if r["kind"] == "diffmean" and r["round"] == "A"])
    write_csv(out / "ranking.csv", ranking)
    exp_rank = [r["harmonic_exp"] for r in rows]
    agree = pairwise_agreement([r["harmonic"] for r in rows], exp_rank)

    tr_rows = []
    for n in names:
        g = json.loads((gens / f"{n}.json").read_text(encoding="utf-8"))
        for t in g.get("trace", []):
            tr_rows.append({"config": n, **t})
    write_csv(out / "drift_trace.csv", tr_rows)

    sha, today = git_sha(), dt.date.today().isoformat()
    gpu_h = (time.time() - t_start) / 3600.0
    with open(out / "runs_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "date", "commit", "cycle", "variant", "seed", "split", "fold", "metric", "value",
                    "gpu_hours", "notes", "data_hash"])
        for r in rows:
            w.writerow([f"{stage}-{r['config']}", today, sha, "C1", r["config"], 0, "clas-bench-val", "",
                        "LSS_proxy", f"{r['harmonic']:.4f}", f"{gpu_h / max(len(rows), 1):.4f}",
                        f"model={cfg['model']} judge={cfg.get('judge_model', cfg['model'])}/{cfg.get('judge_mode', 'logit')} "
                        f"CI[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] proxy not official; greedy; n_q={cfg['n_q']}", ""])
    summ = {"stage": stage, "model": cfg["model"], "judge": cfg.get("judge_model", cfg["model"]),
            "judge_mode": cfg.get("judge_mode", "logit"), "sha": sha, "pairs": cfg["_pairs"], "n_q": cfg["n_q"],
            "max_new_tokens": cfg["max_new_tokens"], "best_diffmean": best["config"],
            "agreement_argmax_vs_expected": agree, "probe_val_acc": {str(k): v["acc_val"] for k, v in stats.probes.items()},
            "wall_hours": gpu_h, "dtype": stats.meta.get("dtype"), "top5": ranking[:5]}
    (out / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}))
    log(f"done in {gpu_h:.2f} h; best overall: {ranking[0]['config']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["c1_smoke", "c1_baseline_proxy", "c2_night", "c3_select", "c3_report", "c3_grid",
                                    "ff_smoke"])
    ap.add_argument("--session", type=int, default=1, help="c2_night/c3_*: session number selects the arm shard / model")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (yaml value)")
    a = ap.parse_args(argv)
    cfgp = a.config or f"configs/{a.stage}.yaml"
    try:
        if a.stage == "ff_smoke":
            from .ff_stage import run as run_ff
            return run_ff(cfgp, Path(a.out), Path(a.work), a.session, a.require_gpu, a.set)
        if a.stage in ("c3_select", "c3_report", "c3_grid"):
            from .c3_stage import run as run_c3
            return run_c3(a.stage, cfgp, Path(a.out), Path(a.work), a.session, a.require_gpu, a.set)
        if a.stage == "c2_night":
            from .c2_stage import run as run_c2
            return run_c2(a.stage, cfgp, Path(a.out), Path(a.work), a.session, a.require_gpu, a.set)
        return run(a.stage, cfgp, Path(a.out), Path(a.work), a.require_gpu, a.set)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"STAGE FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
