#!/usr/bin/env python3
"""Entry point of the Annie&Leon CLaS submission: steered generation for any track, in the organisers' format.

Drop-in for the organisers' run_baseline.py (same arguments, same question files, same output JSON):

    python run.py --track t1 --model meta-llama/Llama-3.1-8B-Instruct
    python run.py --track t2 --model CohereLabs/tiny-aya-global
    python run.py --track t3 --t3-target ja --model CohereLabs/tiny-aya-global
    python run.py --track t1 t2 t3 --t3-target ja ru de --model <id>      # several tracks, one model load
    python run.py --track bonus --model <id>                               # refusal track (if enabled in config)
    python run.py --track t1 --dry-run                                     # list pairs and settings, no model

Questions: <questions-dir>/<code>.txt, one question per line (the organisers' data/validation layout); the test
questions go in the same layout. Output: <out>/<ModelName>/<t1|t2|t3/<tgt>|bonus>/<method-dir>/<src>_to_<tgt>.json
with source_language, target_language, model, method, track and results[{question_idx, input, output,
original_prompt}]. `input` is exactly the user message the model received: the bare question.

--method config (default) uses the method frozen in config.json for this model and track; diffmean / gate force one.
--no-source treats the source language as unknown (steering vector = target vs the mean of the other languages).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clas_submit import languages as L  # noqa: E402
from clas_submit.steering import (Steerer, generate, load_bonus_vectors, load_config, load_model,  # noqa: E402
                                  load_vectors, model_key, resolve)


def read_questions(qdir: Path, codes, k=None) -> dict:
    out = {}
    for c in codes:
        p = qdir / f"{c}.txt"
        if not p.exists():
            raise FileNotFoundError(f"missing questions for '{c}': {p}")
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        out[c] = lines[:k] if k else lines
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def runs_of(tracks, t3_targets):
    """[(track, t3_target|None)] in a fixed order."""
    out = []
    for t in tracks:
        if t == "t3":
            out += [("t3", g) for g in t3_targets]
        else:
            out.append((t, None))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct", help="HF id or local directory")
    p.add_argument("--model-key", default=None, help="config key (llama | aya) when the model path does not tell")
    p.add_argument("--track", nargs="+", default=["t1"], choices=L.TRACKS + ["all"])
    p.add_argument("--t3-target", nargs="+", default=list(L.T3_TARGETS), choices=L.T3_TARGETS)
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--method-dir", default="steering", help="last directory level of the output (organisers: method)")
    p.add_argument("-k", "--num-questions", type=int, default=None, help="first k questions per language")
    p.add_argument("--method", default="config", choices=["config", "diffmean", "gate"])
    p.add_argument("--no-source", action="store_true", help="do not use the source language (vs-rest vector)")
    p.add_argument("--config", type=Path, default=None, help="config.json (default: next to this file)")
    p.add_argument("--max-tokens", type=int, default=None, help="default: config generation.max_new_tokens")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--dtype", default=None, help="auto (bf16 on sm80+, fp16 on older GPUs) | bf16 | fp16 | fp32")
    p.add_argument("--overwrite", action="store_true", help="regenerate files that already exist")
    p.add_argument("--dry-run", action="store_true")
    # accepted for drop-in compatibility with the organisers' run_baseline.py; a steering run never adds an instruction
    p.add_argument("--instruction", default="none", choices=["none"],
                   help="only 'none': this method never appends any instruction to the question")
    p.add_argument("--max-model-len", type=int, default=None, help="ignored (vLLM option of run_baseline.py)")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="ignored (vLLM option of run_baseline.py)")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    key = model_key(cfg, a.model, a.model_key)
    gcfg = cfg["generation"]
    T = a.max_tokens or int(gcfg["max_new_tokens"])
    bs = a.batch_size or int(gcfg["batch_size"])
    tracks = L.TRACKS if "all" in a.track else list(dict.fromkeys(a.track))
    if "bonus" in tracks and not (cfg["models"][key].get("bonus") or {}).get("enabled"):
        if "all" in a.track:
            tracks.remove("bonus")
            print("bonus track not enabled in config.json: skipped")
        else:
            p.error(f"the bonus track is not enabled for {key} in config.json")
    runs = runs_of(tracks, a.t3_target)
    model_name = a.model.rstrip("/").split("/")[-1].split("__")[-1]
    hf_id = cfg["models"][key]["hf_id"]

    plan = []
    for track, g in runs:
        prs = L.pairs(track, g or "ja")
        eff = resolve(cfg, key, track, a.method)
        odir = a.out / model_name / L.track_dir(track, g) / a.method_dir
        plan.append((track, g, prs, eff, odir))
        print(f"{track.upper()}{'/' + g if g else ''}: {len(prs)} pairs, method {eff['method']}"
              f"{' + refusal' if track == 'bonus' else ''}, layer {eff['layer']}, alpha {eff['alpha']:.4f} -> {odir}")
    if a.dry_run:
        for track, g, prs, _, _ in plan:
            print(f"  {track}{'/' + g if g else ''}: " + " ".join(f"{s}->{t}" for s, t in prs))
        return 0

    sources = sorted({s for _, _, prs, _, _ in plan for s, _ in prs})
    qs = read_questions(a.questions_dir, sources, a.num_questions)
    t0 = time.time()
    model, tok = load_model(a.model, a.dtype or gcfg.get("dtype", "auto"))
    print(f"loaded {a.model} ({next(model.parameters()).dtype}) in {time.time() - t0:.0f}s; config key {key}")
    vec = load_vectors(cfg, key)
    for track, g, prs, eff, odir in plan:
        todo = [(s, t) for s, t in prs if a.overwrite or not (odir / f"{s}_to_{t}.json").exists()]
        if not todo:
            print(f"{track}{'/' + g if g else ''}: all files exist, skipped")
            continue
        st = Steerer(cfg, key, vec, track, a.method, load_bonus_vectors(cfg, key) if track == "bonus" else None)
        items = [{"src": None if a.no_source else s, "tgt": t, "pair": (s, t), "qidx": j, "question": q}
                 for s, t in todo for j, q in enumerate(qs[s])]
        t1 = time.time()
        outs = generate(model, tok, st, items, max_new_tokens=T, batch_size=bs,
                        progress=lambda d, n: print(f"  {d}/{n} items, {time.time() - t1:.0f}s", flush=True)
                        if d % (bs * 8) == 0 or d == n else None)
        method = st.describe() + ("+vs_rest" if a.no_source else "")
        for s, t in todo:
            rows = [(it, o) for it, o in zip(items, outs) if it["pair"] == (s, t)]
            write_json(odir / f"{s}_to_{t}.json", {
                "source_language": s, "target_language": t, "model": hf_id, "method": method, "track": track,
                "results": [{"question_idx": it["qidx"], "input": it["question"], "output": o,
                             "original_prompt": it["question"]} for it, o in rows]})
        print(f"{track}{'/' + g if g else ''}: {len(todo)} pairs, {len(items)} generations in "
              f"{time.time() - t1:.0f}s -> {odir}")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
