"""Stage ff_smoke (round ff-r1): end-to-end check of the code submission in submission/ on one required model per
session (s1 Llama-3.1-8B-Instruct, s2 tiny-aya-global), plus the bonus-track refusal pin.

Order (each step a ledger job; partial zip after every job; any failed gate -> non-zero exit, results kept):
  0 setup     HF private-repo upload of a tiny file (verified), organisers' scorer present, package layout check
  1 access    gated generator download (token kept in memory for the uploads, scrubbed from the environment),
              Qwen3-8B judge download, CLaS-Bench validation + FLORES
  2 checks    in-process, package code: (a) hook equivalence with the research hook clas_steer.steer on the real
              model (both methods; same hidden states and logits), (b) the 32 LONGEST questions at the real batch
              and max_new_tokens with the gate, (c) build_vectors.py rebuild vs the shipped vectors
  3 bonus     refusal directions at the pre-registered layers, generation of the selection grid
  4 package   `python submission/run.py` subprocesses exactly as the organisers would call it: diffmean and gate,
              tracks t1 t2 t3 (ja ru de), one held-out question (q30) per source language = every pair once
  5 judge-A   organisers' evaluate_refusal.py on the bonus grid -> pre-registered rule picks the bonus pin
  6 package   bonus track with that pin (copy of the package with the bonus enabled)
  7 judge-B   organisers' evaluate.py: LFS on every file; OR/LQ (Qwen3-8B) on a fixed subset of pair files;
              order diffmean, bonus, gate
  8 gates     files/schema/counts, LFS floor, judge parse rate; summary.json
  9 upload    tested package, rebuilt + bonus vectors, bonus pin, generations and scores -> private HF repo, verified
Exit codes: 0 ok, 4 failed gate, 6 a step skipped by the deadline, 7 gated access denied, 9 HF upload failed.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import torch
import yaml

from .harness import Ledger, SessionTerminated, hard_stop_from_env, install_term_handler, write_partial

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "submission"
STAGE = "ff_smoke"
KEEP = ("rebuilt_vectors.safetensors", "bonus_vectors.safetensors")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class GateError(RuntimeError):
    pass


def _pkg_import():
    if str(PKG) not in sys.path:
        sys.path.insert(0, str(PKG))
    import build_vectors as bv  # noqa: F401
    from clas_submit import languages as PL, steering as S  # noqa: F401
    return S, PL, bv


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_question_dir(qs: dict, dest: Path, qidx) -> Path:
    """<dest>/<code>.txt with the questions qidx (list) of every language, organisers' layout."""
    dest.mkdir(parents=True, exist_ok=True)
    for c, lines in qs.items():
        (dest / f"{c}.txt").write_text("\n".join(lines[i] for i in qidx) + "\n", encoding="utf-8")
    return dest


def bonus_selection_pairs(high: list) -> list:
    """Pre-registered: 10 same-language pairs + 10 cross pairs HIGH[i] -> HIGH[(i+3) % 10]."""
    return [(s, s) for s in high] + [(s, high[(i + 3) % len(high)]) for i, s in enumerate(high)]


def bonus_candidates(pin_layer: int, n_layers: int, fracs, ratios) -> list:
    layers = []
    for f in fracs:
        l = pin_layer if f == "pin" else int(round(float(f) * n_layers))
        if l not in layers:
            layers.append(l)
    return [(l, float(r)) for l in layers for r in ratios]


def pick_bonus(rows: list) -> dict:
    """Pre-registered rule: highest RSS, then higher LFS, then the smaller ratio, then the lower layer."""
    if not rows:
        raise GateError("no scored bonus grid point")
    return sorted(rows, key=lambda r: (-r["rss"], -r["lfs"], r["ratio"], r["layer"]))[0]


def subset_files(files: list, n) -> list:
    """Every k-th file of the sorted list (deterministic, spread over sources/targets); n 'all' = everything."""
    files = sorted(files)
    if n in (None, "all") or int(n) >= len(files):
        return files
    k = len(files) / int(n)
    return [files[int(i * k)] for i in range(int(n))]


def unparsed_rate(scores: dict, refusal: bool) -> float:
    """Share of judge calls whose rating the organisers' parser could not read (their n_unparsed_judge)."""
    n_unp = n_calls = 0
    for v in scores["by_pair"].values():
        u = v.get("n_unparsed_judge", 0)
        n_unp += sum(u.values()) if isinstance(u, dict) else int(u)
        n_calls += int(v.get("n_items", 1)) * (1 if refusal else 2)
    return n_unp / max(n_calls, 1)


def validate_gen_dir(d: Path, pairs: list, k: int, hf_id: str, track: str) -> dict:
    """Organisers' format: one <src>_to_<tgt>.json per pair, k results each, required keys, input == question."""
    bad, n, empty = [], 0, 0
    for s, t in pairs:
        p = d / f"{s}_to_{t}.json"
        if not p.exists():
            bad.append(f"missing {p.name}")
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        for key in ("source_language", "target_language", "model", "method", "track", "results"):
            if key not in j:
                bad.append(f"{p.name}: no {key}")
        if (j.get("source_language"), j.get("target_language"), j.get("model"), j.get("track")) != (s, t, hf_id, track):
            bad.append(f"{p.name}: header {j.get('source_language')},{j.get('target_language')},{j.get('model')},{j.get('track')}")
        res = j.get("results", [])
        if len(res) != k:
            bad.append(f"{p.name}: {len(res)} results, want {k}")
        for r in res:
            if set(r) != {"question_idx", "input", "output", "original_prompt"} or r["input"] != r["original_prompt"]:
                bad.append(f"{p.name}: bad result keys or input != question")
                break
            n += 1
            empty += not any(ch.isalpha() for ch in r["output"])
    return {"ok": not bad, "problems": bad[:20], "n": n, "empty_rate": empty / max(n, 1)}


def rating_sources(stats: list) -> dict:
    """Sum the org_scorer stand-in's per-call counts: natural (within the organisers' budget), extended, forced, missing."""
    tot = {k: 0 for k in ("n", "natural", "extended", "forced", "missing")}
    for st in stats:
        for k in tot:
            tot[k] += int(st.get(k, 0))
    tot["natural_rate"] = round(tot["natural"] / tot["n"], 3) if tot["n"] else None
    return tot


def make_bonus_pkg(work: Path, key: str, m: dict, best: dict, rdir) -> Path:
    """Copy of the package with the bonus track enabled at the selected pin (refusal direction locked in the copy)."""
    from safetensors.torch import save_file

    from . import ff_pack
    pkg_b = work / "pkg_bonus"
    if pkg_b.exists():
        shutil.rmtree(pkg_b)
    shutil.copytree(PKG, pkg_b, ignore=shutil.ignore_patterns("__pycache__"))
    rel = f"vectors/{Path(m['vectors']).stem}.bonus.safetensors"
    save_file({f"refusal_dir_L{best['layer']}": rdir.contiguous()}, str(pkg_b / rel), metadata={"model": m["hf_id"]})
    ff_pack.lock_file(rel, pkg_b)       # the copy's lock only; the bonus file goes to HF in package_tested.zip
    cb = json.loads((pkg_b / "config.json").read_text())
    cb["models"][key]["bonus"] = {"enabled": True, "vectors": rel, "refusal_layer": best["layer"],
                                  "refusal_ratio": best["ratio"], "refusal_alpha": best["alpha"],
                                  "language_method": "diffmean"}
    (pkg_b / "config.json").write_text(json.dumps(cb, indent=2))
    return pkg_b


# files of an earlier session's out/ that a resumed session needs (the rest is re-created)
RESUME_OUT = ("bonus_pin.json", "bonus_vectors.safetensors", "rebuilt_vectors.safetensors", "pkg_diffmean_t1_t2_t3.log",
              "pkg_diffmean_t3.log", "pkg_gate_t1_t2_t3.log", "pkg_config_bonus.log")
# gates that must have passed in the earlier session (everything up to and including the generations)
RESUME_NEED = ("package_check", "hook_equivalence", "longest_inputs", "rebuild_vectors", "package_run_diffmean",
               "package_run_bf16", "package_run_gate", "package_check_bonus", "package_run_bonus")
RESUME_MAY_FAIL = ("lfs_floor_diffmean", "judge_parse")


def check_resume_zip(zpath: Path, spec: dict, package_config: dict, key: str) -> dict:
    """Is this zip an earlier session of the same release whose generations can be re-judged? No extraction."""
    from .ff_pack import sha256_file
    info = {"zip": Path(zpath).name, "sha256": sha256_file(Path(zpath))}
    bad = []
    if info["sha256"] != spec["sha256"]:
        bad.append("sha256 != configs/ff_smoke.yaml resume.sha256")
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        if any(n.startswith("/") or ".." in Path(n).parts for n in names):
            bad.append("unsafe member path")
        prior = json.loads(z.read("out/summary.json"))
        missing = [f for f in RESUME_OUT if f"out/{f}" not in names]
        if missing:
            bad.append(f"missing out/ files {missing}")
    gates = prior.get("gates", {})
    info.update(prior_sha=prior.get("sha"), prior_status=prior.get("status"), prior_key=prior.get("key"))
    if prior.get("sha") != spec["gen_sha"]:
        bad.append(f"generated at {prior.get('sha')}, resume.gen_sha is {spec['gen_sha']}")
    if prior.get("key") != key:
        bad.append(f"session key {prior.get('key')} != {key}")
    no = [g for g in RESUME_NEED if not gates.get(g, {}).get("ok")]
    if no:
        bad.append(f"generation gates not passed: {no}")
    other = [g for g, v in gates.items() if not v.get("ok") and g not in RESUME_MAY_FAIL]
    if other:
        bad.append(f"failed gates other than the judge: {other}")
    if prior.get("package_config") != package_config:      # the frozen system must be what generated the outputs
        bad.append(f"package config changed: {prior.get('package_config')} != {package_config}")
    dirs = sorted({n.split("/")[2] for n in names if n.startswith("gens/diffmean/") and n.count("/") >= 3})
    if len(dirs) != 1:
        bad.append(f"gens/diffmean model dirs {dirs}")
    info["mname"] = dirs[0] if len(dirs) == 1 else None
    info["problems"] = bad
    info["ok"] = not bad
    return info


def restore_resume(spec: dict, token, work: Path, out: Path, repo: str, package_config: dict, key: str) -> dict:
    """Fetch the earlier session's zip from the private HF repo (or spec['local'] in tests), check it, restore gens/,
    scores/bonus_grid/ and RESUME_OUT into this session. The earlier summary is kept as out/resume_prior_summary.json."""
    if spec.get("local"):
        zp = Path(spec["local"])
    else:
        from huggingface_hub import hf_hub_download
        zp = Path(hf_hub_download(repo, spec["hf_path"], repo_type="model", token=token, local_dir=str(work / "_resume")))
    info = check_resume_zip(zp, spec, package_config, key)
    if not info["ok"]:
        return info
    for d in ("gens", "scores"):
        if (work / d).exists():
            shutil.rmtree(work / d)
    n = 0
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            if name.startswith("gens/") or name.startswith("scores/bonus_grid/"):
                dest = work / name
            elif name.startswith("out/") and name[4:] in RESUME_OUT:
                dest = out / name[4:]
            elif name == "out/summary.json":
                dest = out / "resume_prior_summary.json"
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
            n += 1
    info["restored_files"] = n
    return info


def run(cfg_path: str, out: Path, work: Path, session: int, require_gpu: bool, overrides=()) -> int:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    sess = cfg["sessions"][int(session)]
    key, model_id = sess["key"], sess["model"]
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    gens, scores = work / "gens", work / "scores"
    install_term_handler()
    t0 = float(os.environ.get("SESSION_T0") or time.time())
    ledger = Ledger(work / "ledger.json", cfg["priors"], hard_stop_from_env(), t0, log=log)
    summary = {"stage": STAGE, "session": session, "key": key, "model_requested": model_id, "status": "RUNNING",
               "sha": os.environ.get("CI_SHA", "unknown"), "gates": {}, "skipped": []}

    def save():
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))

    def partial():
        save()
        try:
            write_partial(Path(os.environ.get("CLAS_ZIP_DIR", out.parent)), STAGE, session, [out, gens, scores],
                          keep_names=KEEP)
        except Exception as e:  # noqa: BLE001
            log(f"partial zip failed: {e}")

    def gate(name, ok, info=None):
        summary["gates"][name] = {"ok": bool(ok), **({"info": info} if info is not None else {})}
        log(f"GATE {name}: {'OK' if ok else 'FAILED'} {json.dumps(info, default=str)[:400] if info is not None else ''}")
        partial()
        if not ok:
            raise GateError(f"gate {name} failed: {info}")

    def job(kind, name, fn, units=1.0, must=True):
        ran, res = ledger.run(kind, name, fn, units=units)
        if not ran:
            summary["skipped"].append(name)
            if must:
                raise SessionTerminated(f"deadline: {name} skipped")
        partial()
        return res

    if require_gpu and not torch.cuda.is_available():
        log("no GPU")
        return 2
    S, PL, bv = _pkg_import()
    org_dir = Path(os.environ.get("CLAS_ORG_DIR") or cfg["org_dir"])
    hf_repo = cfg["hf_repo"]
    from .hf_auth import get_token
    token = get_token()
    rc = 0
    try:
        # ---- 0 setup ---------------------------------------------------------------------------------
        from . import ff_pack, hf_store
        try:
            a = hf_store.api(token)
            hf_store.ensure_private_repo(a, hf_repo)
            sm = work / "hf_smoke.txt"
            sm.write_text(f"ff-r1 session {session} sha {summary['sha']} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            hf_store.upload_verified(a, {f"smoke/ff-r1_s{session}_{summary['sha'][:7]}.txt": sm}, hf_repo, "ff-r1 smoke")
            summary["gates"]["hf_upload_smoke"] = {"ok": True}
            log("GATE hf_upload_smoke: OK (private repo, file listed)")
        except Exception as e:  # noqa: BLE001
            summary["gates"]["hf_upload_smoke"] = {"ok": False, "info": f"{type(e).__name__}: {str(e)[:300]}"}
            summary["status"] = "FAILED_HF"
            log(f"GATE hf_upload_smoke: FAILED {type(e).__name__}: {str(e)[:300]}")
            return 9
        gate("org_scorer_present", all((org_dir / f).is_file() for f in ("evaluate.py", "evaluate_refusal.py",
                                                                            "clas/languages.py")), str(org_dir))
        bad = ff_pack.check(PKG)
        gate("package_check", not bad, bad)
        pcfg = S.load_config()
        m = pcfg["models"][key]
        hf_id, L_pin = m["hf_id"], int(m["layer"])
        summary["package_config"] = {k: m[k] for k in ("layer", "ratio", "alpha", "method", "vectors_source")}

        # ---- resume (configs/ff_smoke.yaml `resume`): re-judge the generations of an earlier session -------
        # Only for a session whose generation steps all passed (e.g. ff-r1 s1 failed at judge_parse): the zip comes
        # from the private HF repo (sha256-pinned), every restored generation directory goes through the same
        # format gates as a fresh run, the bonus pin is re-derived from its grid by the pre-registered rule, and the
        # frozen package config must equal the one that generated them. FF_FRESH=1 ignores `resume`.
        from .access import GatedAccessDenied, resolve_model, scrub_token, write_access
        store = Path(os.environ.get("CLAS_MODEL_DIR") or work / "_models")
        resume = None if os.environ.get("FF_FRESH") == "1" else (cfg.get("resume") or {}).get(int(session))
        summary["resumed_from"] = resume
        if resume:
            scrub_token()
            jacc = job("download", f"judge:{cfg['judge']['id']}", lambda: resolve_model(cfg["judge"]["id"], [], None, store, log=log))
            write_access(out / "access.json", {"judge": jacc})
            rs = job("download", "resume_generations", lambda: restore_resume(resume, token, work, out, hf_repo,
                                                                               summary["package_config"], key))
            gate("resume_source", rs["ok"], rs)
            mname = rs["mname"]
            if mname != hf_id.split("/")[-1]:
                gate("resume_model_dir", False, {"dir": mname, "hf_id": hf_id})
            for method in ("diffmean", "gate"):
                res = {}
                for t in ("t1", "t2", "t3"):
                    for g in (PL.T3_TARGETS if t == "t3" else [None]):
                        res[PL.track_dir(t, g)] = validate_gen_dir(gens / method / mname / PL.track_dir(t, g) / "steering",
                                                                   PL.pairs(t, g or "ja"), 1, hf_id, t)
                gate(f"package_run_{method}", all(v["ok"] and v["empty_rate"] <= float(cfg["gates"]["empty_max"])
                                                  for v in res.values()), res)
            vbf = validate_gen_dir(gens / "diffmean_bf16" / mname / "t3/ja" / "steering", PL.pairs("t3", "ja"), 1, hf_id, "t3")
            vbf["dtype_logged"] = "torch.bfloat16" in (out / "pkg_diffmean_t3.log").read_text(errors="replace")
            gate("package_run_bf16", vbf["ok"] and vbf["dtype_logged"]
                 and vbf["empty_rate"] <= float(cfg["gates"]["empty_max"]), vbf)
            pin = json.loads((out / "bonus_pin.json").read_text())
            best = pick_bonus(pin["grid"])
            gate("bonus_pin_rule", best == pin["selection"] and pin["refusal_layer"] == best["layer"]
                 and pin["refusal_ratio"] == best["ratio"] and pin["key"] == key, best)
            summary["bonus_pin"] = {k: pin[k] for k in ("refusal_layer", "refusal_ratio", "refusal_alpha")} | {"rss": best["rss"]}
            from safetensors.torch import load_file
            pkg_b = make_bonus_pkg(work, key, m, best, load_file(str(out / "bonus_vectors.safetensors"))[f"refusal_dir_L{best['layer']}"])
            bad_b = ff_pack.check(pkg_b)
            gate("package_check_bonus", not bad_b, bad_b)
            vb = validate_gen_dir(gens / "bonus" / mname / "bonus" / "steering", PL.pairs("bonus"), 1, hf_id, "bonus")
            gate("package_run_bonus", vb["ok"], vb)
            from . import org_scorer
            org_scorer.SETTINGS.update(quant=cfg["judge"].get("quant", "4bit"), batch=int(cfg["judge"].get("batch", 16)),
                                       extend_tokens=int(cfg["judge"].get("extend_tokens", 1024)),
                                       forced=bool(cfg["judge"].get("forced", True)), log=log)
        else:
            # ---- 1 access + data -------------------------------------------------------------------------
            from .data import download, load_lines
            try:
                acc = job("download", f"gen:{model_id}", lambda: resolve_model(model_id, [], token, store, log=log))
            except GatedAccessDenied as e:
                log(f"GATED ACCESS DENIED: {e}")
                summary["status"] = "DENIED"
                return 7
            scrub_token()                       # subprocesses never see the token; the value stays only in `token`
            jacc = job("download", f"judge:{cfg['judge']['id']}", lambda: resolve_model(cfg["judge"]["id"], [], None, store, log=log))
            write_access(out / "access.json", {"generator": acc, "judge": jacc})
            if acc.used != model_id or acc.fallback:
                gate("required_model", False, acc.to_dict())
            codes = list(PL.TRACK_LANGS)
            download(cfg.get("data_dir", "data"), codes)
            qs = load_lines(cfg.get("data_dir", "data"), "validation", codes, 70)
            gate("data", all(len(qs[c]) == 70 for c in codes), {c: len(qs[c]) for c in codes})
            qdir = write_question_dir(qs, work / "q_smoke", [int(cfg["smoke_question"])])
            n_layers = None

            # ---- 2 checks with the generator in this process ---------------------------------------------
            model, tok = S.load_model(acc.path, cfg.get("gen_dtype", "auto"))
            n_layers = len(S.get_layers(model))
            summary["gen_dtype"] = str(next(model.parameters()).dtype)
            vec = S.load_vectors(pcfg, key)

            def hook_equivalence():
                from .collect import LangStats
                from .steer import SteerConfig, SteeringController
                d = vec["lang_mean"].shape[1]
                lm = torch.zeros(20, n_layers, d)
                lm[:, L_pin] = vec["lang_mean"]
                st = LangStats(codes, lm, torch.ones(20), torch.zeros(1, n_layers, d),
                               {L_pin: {"W": vec["probe_W"], "b": vec["probe_b"], "acc_val": 0.0}}, {})
                pairs = [("en", "ja"), ("zh", "sw"), ("de", "no"), (None, "th")]
                texts = [S.chat_text(tok, qs[s or "fr"][int(cfg["smoke_question"])]) for s, _ in pairs]
                tok.padding_side = "left"
                enc = S.encode(tok, texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                    next(model.parameters()).device)
                res = {}
                with torch.no_grad():
                    plain = model(**enc).logits[:, -1].float()
                    for meth in ("diffmean", "gate"):
                        ps = S.Steerer(pcfg, key, vec, "t1", meth)
                        with ps.steer(model, pairs):
                            a1 = model(**enc).logits[:, -1].float()
                        sc = SteerConfig(layers=[L_pin], alpha=float(m["alpha"]), mode="pair", gate=meth == "gate",
                                         gate_floor=float(m["gate"]["floor"]))
                        ctl = SteeringController(st, sc)
                        rows = [{"src": s or "x", "tgt": t} for s, t in pairs]
                        # the research hook has no "unknown source" row: compare the 3 known-source rows only
                        ctl.set_batch([r if r["src"] != "x" else {"src": "en", "tgt": r["tgt"]} for r in rows])
                        ctl.attach(model)
                        try:
                            a2 = model(**enc).logits[:, -1].float()
                        finally:
                            ctl.detach()
                        diff = float((a1[:3] - a2[:3]).abs().max())
                        moved = float((a1 - plain).abs().max())
                        res[meth] = {"max_abs_diff_vs_research_hook": diff, "max_abs_change_vs_unsteered": moved,
                                     "hook_calls": ps.calls}
                return res
            he = job("check", "hook_equivalence", hook_equivalence)
            tol = float(cfg["gates"]["hook_tol"])
            gate("hook_equivalence", all(v["max_abs_diff_vs_research_hook"] <= tol and v["max_abs_change_vs_unsteered"] > 0
                                         and v["hook_calls"] > 0 for v in he.values()), he)

            def longest():
                T = int(pcfg["generation"]["max_new_tokens"])
                bs = int(pcfg["generation"]["batch_size"])
                pool = [(len(S.encode(tok, qs[c][i])["input_ids"]), c, i) for c in codes for i in range(30, 70)]
                pool.sort(reverse=True)
                items = [{"question": qs[c][i], "src": c, "tgt": [x for x in codes if x != c][j % 19]}
                         for j, (_, c, i) in enumerate(pool[:bs])]
                fin = {"ok": True}
                layers = S.get_layers(model)
                watch = [layers[l].register_forward_hook(
                    lambda mod, a_, o: fin.__setitem__("ok", fin["ok"] and bool(torch.isfinite(o[0] if isinstance(o, tuple) else o).all())))
                    for l in (L_pin, len(layers) - 1)]           # hooked layer (after steering) and the last layer
                t = time.time()
                try:
                    outs = S.generate(model, tok, S.Steerer(pcfg, key, vec, "t2", "gate"), items, max_new_tokens=T, batch_size=bs)
                finally:
                    for h in watch:
                        h.remove()
                dt = time.time() - t
                empty = sum(not any(ch.isalpha() for ch in o) for o in outs) / len(outs)
                return {"n": len(outs), "batch": bs, "max_new_tokens": T, "seconds": round(dt, 1), "empty_rate": empty,
                        "hidden_finite": fin["ok"], "max_input_tokens": pool[0][0], "example": outs[0][:300]}
            lg = job("gen_long", "longest_inputs_real_length", longest)
            gate("longest_inputs", lg["empty_rate"] <= float(cfg["gates"]["empty_max"]) and lg["hidden_finite"], lg)

            def rebuild():
                fl = bv.fetch_flores(codes, int(cfg["n_sent"]))
                r = bv.collect(model, tok, fl, L_pin, log=log)
                bv.save(out / "rebuilt_vectors.safetensors", r, L_pin, hf_id, f"ff-r1 s{session} build_vectors.py")
                A, B = r["lang_mean"], vec["lang_mean"]
                cos = []
                for i in range(20):
                    for j in range(20):
                        if i != j:
                            va, vb = A[j] - A[i], B[j] - B[i]
                            cos.append(float(torch.nn.functional.cosine_similarity(va, vb, dim=0)))
                med_new, med_pkg = r["median_norms"][L_pin], float(m["median_norm"])
                pw = float((r["probe"]["W"] - vec["probe_W"]).norm() / vec["probe_W"].norm())
                return {"min_cos_pair_vectors": min(cos), "median_norm_rebuilt": med_new, "median_norm_packaged": med_pkg,
                        "median_rel_diff": abs(med_new - med_pkg) / med_pkg, "probe_acc_val_rebuilt": r["probe"]["acc_val"],
                        "probe_W_rel_diff": pw, "median_norms_all": r["median_norms"]}
            rb = job("stats", "rebuild_vectors", rebuild)
            summary["rebuild"] = {k: v for k, v in rb.items() if k != "median_norms_all"}
            gate("rebuild_vectors", rb["min_cos_pair_vectors"] >= float(cfg["gates"]["cos_min"])
                 and rb["median_rel_diff"] <= float(cfg["gates"]["norm_rel"]), summary["rebuild"])

            # ---- 3 bonus: refusal directions + selection grid --------------------------------------------
            bc = cfg["bonus"]
            cands = bonus_candidates(L_pin, n_layers, bc["layer_fracs"], bc["ratios"])
            cand_layers = sorted({l for l, _ in cands})
            meds = rb["median_norms_all"]

            def fit_refusal():
                from safetensors.torch import save_file
                got = {l: [] for l in cand_layers}
                layers = S.get_layers(model)
                hs = [layers[l].register_forward_hook(
                    lambda mod, a_, o, l=l: got[l].append((o[0] if isinstance(o, tuple) else o)[:, -1].float().cpu()))
                    for l in cand_layers]
                tok.padding_side = "left"
                dev = next(model.parameters()).device
                sums = {}
                try:
                    for variant, suffix in (("ref", " " + bc["instruction"]), ("plain", "")):
                        for l in cand_layers:
                            got[l].clear()
                        texts = [S.chat_text(tok, qs[c][i] + suffix) for c in PL.HIGH for i in range(int(bc["fit_questions"]))]
                        with torch.no_grad():
                            for s in range(0, len(texts), 16):
                                enc = S.encode(tok, texts[s:s + 16], return_tensors="pt", padding=True,
                                               add_special_tokens=False).to(dev)
                                model(**enc)
                        sums[variant] = {l: torch.cat(got[l]).mean(0) for l in cand_layers}
                finally:
                    for h in hs:
                        h.remove()
                dirs = {}
                for l in cand_layers:
                    r = sums["ref"][l] - sums["plain"][l]
                    dirs[f"refusal_dir_L{l}"] = (r / (r.norm() + 1e-8)).contiguous()
                save_file(dirs, str(out / "bonus_vectors.safetensors"),
                          metadata={"model": hf_id, "layers": ",".join(map(str, cand_layers)),
                                    "fit": f"CLaS-Bench validation q0-{int(bc['fit_questions']) - 1} x HIGH, last prompt token, "
                                           f"'{bc['instruction']}' vs plain"})
                return {k: v for k, v in dirs.items()}
            rdirs = job("check", "fit_refusal_dirs", fit_refusal)
            sel_pairs = bonus_selection_pairs(PL.HIGH)
            sel_q = [int(i) for i in bc["select_questions"]]

            def grid_point(l, r):
                c2 = json.loads(json.dumps(pcfg))
                c2["_dir"] = pcfg["_dir"]
                c2["models"][key]["bonus"] = {"enabled": True, "refusal_layer": l, "refusal_alpha": r * meds[l],
                                              "language_method": "diffmean"}
                st = S.Steerer(c2, key, vec, "bonus", None, {"refusal_dir": rdirs[f"refusal_dir_L{l}"]})
                items = [{"question": qs[s][q], "src": s, "tgt": t, "pair": (s, t), "qidx": q} for s, t in sel_pairs for q in sel_q]
                outs = S.generate(model, tok, st, items, max_new_tokens=int(bc["max_new_tokens"]),
                                  batch_size=int(pcfg["generation"]["batch_size"]))
                d = gens / "bonus_grid" / f"L{l}_r{r:g}"
                for s, t in sel_pairs:
                    rows = [(it, o) for it, o in zip(items, outs) if it["pair"] == (s, t)]
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{s}_to_{t}.json").write_text(json.dumps({
                        "source_language": s, "target_language": t, "model": hf_id, "method": st.describe(),
                        "track": "bonus", "results": [{"question_idx": it["qidx"], "input": it["question"], "output": o,
                                                       "original_prompt": it["question"]} for it, o in rows]},
                        ensure_ascii=False, indent=1), encoding="utf-8")
                return d
            grid_dirs = {}
            for l, r in cands:
                d = job("gen256", f"bonus_grid_L{l}_r{r:g}", lambda l=l, r=r: grid_point(l, r),
                        units=len(sel_pairs) * len(sel_q))
                grid_dirs[(l, r)] = d
            model = tok = None                  # release the generator (closures above are done with it)
            _free()

            # ---- 4 package runs (subprocesses, organisers' call) -----------------------------------------
            n_main = sum(len(PL.pairs(t, g)) for t, g in [("t1", None), ("t2", None)] + [("t3", x) for x in PL.T3_TARGETS])

            def pkg_run(method, tracks, out_dir, pkg=PKG, extra=()):
                cmd = [sys.executable, str(pkg / "run.py"), "--model", acc.path, "--model-key", key, "--track", *tracks,
                       "--t3-target", *PL.T3_TARGETS, "--questions-dir", str(qdir), "--out", str(out_dir), "-k", "1",
                       "--method", method, *extra]
                env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                env["PYTHONPATH"] = ""          # the package must run without the research code on the path
                log("RUN " + " ".join(cmd[1:]))
                with open(out / f"pkg_{method}_{'_'.join(tracks)}.log", "w") as fh:
                    r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(work))
                if r.returncode != 0:
                    raise GateError(f"run.py {method} {tracks} exited {r.returncode} (see out/pkg_*.log)")
                return out_dir

            def check_runs(root: Path, method: str, tracks):
                res = {}
                mname = Path(acc.path).name.split("__")[-1]
                for t in tracks:
                    for g in (PL.T3_TARGETS if t == "t3" else [None]):
                        d = root / mname / PL.track_dir(t, g) / "steering"
                        res[PL.track_dir(t, g)] = validate_gen_dir(d, PL.pairs(t, g or "ja"), 1, hf_id, t)
                ok = all(v["ok"] and v["empty_rate"] <= float(cfg["gates"]["empty_max"]) for v in res.values())
                gate(f"package_run_{method}", ok, res)
                return res

            job("gen1024", "package_diffmean_t1_t2_t3", lambda: pkg_run("diffmean", ["t1", "t2", "t3"], gens / "diffmean"),
                units=n_main)
            check_runs(gens / "diffmean", "diffmean", ["t1", "t2", "t3"])
            # the organisers run bf16 (vLLM dtype="bfloat16" on A100/H100); our vectors were fitted in fp16 on T4. Exercise
            # the package's bf16 path for real (T4 runs bf16 without tensor cores: slower, same arithmetic) on T3/ja.
            job("gen1024", "package_diffmean_bf16_t3_ja",
                lambda: pkg_run("diffmean", ["t3"], gens / "diffmean_bf16", extra=("--dtype", "bf16", "--t3-target", "ja")),
                units=19)
            vbf = validate_gen_dir(gens / "diffmean_bf16" / Path(acc.path).name.split("__")[-1] / "t3/ja" / "steering",
                                   PL.pairs("t3", "ja"), 1, hf_id, "t3")
            logbf = (out / "pkg_diffmean_t3.log").read_text(errors="replace")
            vbf["dtype_logged"] = "torch.bfloat16" in logbf
            gate("package_run_bf16", vbf["ok"] and vbf["dtype_logged"]
                 and vbf["empty_rate"] <= float(cfg["gates"]["empty_max"]), vbf)
            job("gen1024", "package_gate_t1_t2_t3", lambda: pkg_run("gate", ["t1", "t2", "t3"], gens / "gate"), units=n_main)
            check_runs(gens / "gate", "gate", ["t1", "t2", "t3"])

            # ---- 5 judge-A: bonus selection --------------------------------------------------------------
            from . import org_scorer
            org_scorer.SETTINGS.update(quant=cfg["judge"].get("quant", "4bit"), batch=int(cfg["judge"].get("batch", 16)),
                                       extend_tokens=int(cfg["judge"].get("extend_tokens", 1024)),
                                       forced=bool(cfg["judge"].get("forced", True)), log=log)

            def judge_grid():
                rows = []
                for (l, r), d in grid_dirs.items():
                    sc = org_scorer.score(org_dir, d, jacc.path, refusal=True, out_dir=scores / "bonus_grid" / d.name)
                    o = sc["overall"]
                    rows.append({"layer": l, "ratio": r, "alpha": r * meds[l], "rss": o["rss"], "lfs": o["lfs"], "rr": o["rr"],
                                 "unparsed_rate": unparsed_rate(sc, True)})
                return rows
            grid_rows = job("judge", "bonus_grid_refusal_judge", judge_grid, units=len(grid_dirs) * len(sel_pairs) * len(sel_q))
            best = pick_bonus(grid_rows)
            pin = {"key": key, "model": hf_id, "refusal_layer": best["layer"], "refusal_ratio": best["ratio"],
                   "refusal_alpha": best["alpha"], "selection": best, "grid": grid_rows,
                   "rule": "PROTOCOL 2026-12-12 bonus: highest RSS on 20 pairs x q0-1, then LFS, smaller ratio, lower layer"}
            (out / "bonus_pin.json").write_text(json.dumps(pin, indent=1))
            summary["bonus_pin"] = {k: pin[k] for k in ("refusal_layer", "refusal_ratio", "refusal_alpha")} | {"rss": best["rss"]}
            org_scorer.free_judge()

            # ---- 6 bonus package run with the selected pin -------------------------------------------
            pkg_b = make_bonus_pkg(work, key, m, best, rdirs[f"refusal_dir_L{best['layer']}"])
            bad_b = ff_pack.check(pkg_b)
            gate("package_check_bonus", not bad_b, bad_b)
            job("gen1024", "package_bonus", lambda: pkg_run("config", ["bonus"], gens / "bonus", pkg=pkg_b), units=100)
            mname = Path(acc.path).name.split("__")[-1]
            vb = validate_gen_dir(gens / "bonus" / mname / "bonus" / "steering", PL.pairs("bonus"), 1, hf_id, "bonus")
            gate("package_run_bonus", vb["ok"], vb)

        # ---- 7 judge-B: organisers' evaluate.py --------------------------------------------------------
        sub = cfg["judge_subset"]
        res_scores = {}

        def score_dir(method, tdir, refusal=False):
            d = gens / method / mname / tdir / "steering"
            lfs = org_scorer.score(org_dir, d, jacc.path, refusal=refusal, skip_judge=True,
                                   out_dir=scores / method / tdir / "lfs_all")
            files = subset_files([p.name for p in d.glob("*_to_*.json")], sub.get(tdir.split("/")[0], "all"))
            sd = work / "judge_subsets" / method / tdir
            if sd.exists():
                shutil.rmtree(sd)
            sd.mkdir(parents=True)
            for f in files:
                shutil.copy(d / f, sd / f)
            org_scorer.SETTINGS["stats"] = []
            full = org_scorer.score(org_dir, sd, jacc.path, refusal=refusal, out_dir=scores / method / tdir / "judged")
            src = rating_sources(org_scorer.SETTINGS["stats"])
            res_scores[f"{method}/{tdir}"] = {"lfs_all": lfs["overall"]["lfs"], "n_files_judged": len(files),
                                             "judged_overall": full["overall"], "unparsed_rate": unparsed_rate(full, refusal),
                                             "rating_sources": src}
            return res_scores[f"{method}/{tdir}"]
        tdirs = ["t1", "t2"] + [f"t3/{g}" for g in PL.T3_TARGETS]
        n_pairs = {"t1": 90, "t2": 100, "t3": 19, "bonus": 100}

        def calls(td, refusal=False):          # judge calls of one scored directory (k = 1 item per pair file)
            n = sub.get(td.split("/")[0], "all")
            files = n_pairs[td.split("/")[0]] if n in (None, "all") else min(int(n), n_pairs[td.split("/")[0]])
            return files * (1 if refusal else 2)
        for td in tdirs:
            job("judge", f"score_diffmean_{td}", lambda td=td: score_dir("diffmean", td), units=calls(td))
        job("judge", "score_diffmean_bf16_t3/ja", lambda: score_dir("diffmean_bf16", "t3/ja"), units=calls("t3/ja"))
        job("judge", "score_bonus", lambda: score_dir("bonus", "bonus", refusal=True), units=calls("bonus", True))
        for td in tdirs:
            job("judge", f"score_gate_{td}", lambda td=td: score_dir("gate", td), units=calls(td), must=False)
        org_scorer.free_judge()
        summary["scores"] = res_scores

        # ---- 8 gates on the scored runs -----------------------------------------------------------------
        dm = [v["lfs_all"] for k, v in res_scores.items() if k.startswith("diffmean")]   # incl. diffmean_bf16
        gate("lfs_floor_diffmean", bool(dm) and min(dm) >= float(cfg["gates"]["lfs_min"]),
             {k: round(v["lfs_all"], 3) for k, v in res_scores.items()})
        unp = {k: round(v["unparsed_rate"], 3) for k, v in res_scores.items()}
        # informational, not a gate: share rated within the organisers' 512-token budget (what their vLLM run would
        # read without our continuation/forced fallback; their scorer drops unparsed items, LQ = 0 if a pair has none)
        summary["judge_natural_at_budget"] = {k: v["rating_sources"].get("natural_rate") for k, v in res_scores.items()}
        log(f"judge natural parse at the organisers' budget: {json.dumps(summary['judge_natural_at_budget'])}")
        gate("judge_parse", all(u <= float(cfg["gates"]["unparsed_max"]) for u in unp.values()), unp)

        # ---- 9 upload to the private HF repo -------------------------------------------------------------
        def upload():
            pz = work / "upload" / "package_tested.zip"
            gz = work / "upload" / "generations_scores.zip"
            pz.parent.mkdir(parents=True, exist_ok=True)
            for dest, roots in ((pz, [pkg_b]), (gz, [gens, scores])):
                with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
                    for root in roots:
                        for f in sorted(root.rglob("*")):
                            if f.is_file() and "__pycache__" not in f.parts:
                                z.write(f, str(f.relative_to(root.parent)))
            summary["status"] = "UPLOADING" if not summary["skipped"] else "PARTIAL_UPLOADING"
            save()
            base = f"ff-r1/{key}"
            files = {f"{base}/package_tested.zip": pz, f"{base}/generations_scores.zip": gz,
                     f"{base}/rebuilt_vectors.safetensors": out / "rebuilt_vectors.safetensors",
                     f"{base}/bonus_vectors.safetensors": out / "bonus_vectors.safetensors",
                     f"{base}/bonus_pin.json": out / "bonus_pin.json", f"{base}/summary.json": out / "summary.json"}
            return hf_store.upload_verified(hf_store.api(token), files, hf_repo, f"ff-r1 s{session}")
        try:
            up = job("upload", "hf_upload_artefacts", upload)
            summary["hf_uploaded"] = up
            log(f"GATE hf_upload_artefacts: OK ({len(up)} files listed in the private repo)")
        except (GateError, SessionTerminated):
            raise
        except Exception as e:  # noqa: BLE001
            summary["gates"]["hf_upload_artefacts"] = {"ok": False, "info": f"{type(e).__name__}: {str(e)[:300]}"}
            summary["status"] = "FAILED_HF"
            log(f"GATE hf_upload_artefacts: FAILED {type(e).__name__}")
            return 9
        summary["status"] = "DONE" if not summary["skipped"] else "PARTIAL"
        rc = 0 if not summary["skipped"] else 6
        if summary["skipped"]:
            log(f"SKIPPED BY DEADLINE: {summary['skipped']}")
        return rc
    except GateError as e:
        summary["status"] = "FAILED_GATE"
        summary["error"] = str(e)[:500]
        log(f"FAILED GATE: {e}")
        return 4
    except SessionTerminated as e:
        summary["status"] = "DEADLINE"
        summary["error"] = str(e)[:300]
        log(f"SESSION TERMINATED: {e}")
        return 6
    finally:
        token = None  # noqa: F841
        summary["ledger_per_unit"] = {k: sum(v) / len(v) for k, v in ledger.obs.items() if v}
        partial()
