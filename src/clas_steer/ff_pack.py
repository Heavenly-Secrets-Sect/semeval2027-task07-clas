"""Final-fit tooling for the code submission in submission/ (round ff-r1). CPU only, no model is ever loaded.

    python -m clas_steer.ff_pack import-vectors --model llama <c3 zip with out/vectors_small.pt>
    python -m clas_steer.ff_pack select <c3-r2 s1 zip> <c3-r2 s2 zip> [--write]   # PROTOCOL rule -> method switch
    python -m clas_steer.ff_pack import-bonus <ff_smoke_s<k>.zip> [--write]       # bonus pin from the ff-r1 session
    python -m clas_steer.ff_pack check [submission]                               # layout / consistency check
    python -m clas_steer.ff_pack pack [--out dist]                                # check, then zip the package
    python -m clas_steer.ff_pack push-vectors                                     # local vectors -> private HF repo
    python -m clas_steer.ff_pack fetch-vectors [submission]                       # private HF repo -> submission/vectors
    python -m clas_steer.ff_pack push-resume <ff_smoke zip> --session N           # earlier session zip -> private HF (re-judge)

The steering vectors are LEARNED artefacts (FLORES language means + probe): the GitHub repo is public, so they are
never committed (.gitignore *.safetensors). Only submission/vectors/vectors.lock.json is committed: sha256 + size of
every vectors file. The files live in the PRIVATE HF repo kietnt0603/semeval2027-task07-clas-finalfit under
submission/vectors/<name>; run_kaggle.sh fetches them with HF_TOKEN before anything else, `check` refuses any file
whose sha256 differs from the lock, and the organisers' zip (`pack`) is assembled locally after `fetch-vectors`.

Nothing here decides between DiffMean and the gate: `select` only applies the pre-registered rule (PROTOCOL
2026-12-05 (b) + final-submission rule, as read in FINAL-FIT-PLAN 7: per required model, gate x1 iff the paired
question-bootstrap CI of LSS(proposed) - LSS(dm_best) on held-out q30-69, primary judge Qwen3-8B, excludes 0 and is
positive; otherwise DiffMean) and writes config.json only with --write.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "submission"
LANGS20 = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko",
           "cs", "el", "fa", "vi", "uk", "mt", "no", "sw", "th", "tr"]
MODELS = {   # key -> (hf id, hidden size, n layers, vectors file)
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", 4096, 32, "vectors/llama-3.1-8b-instruct.safetensors"),
    "aya": ("CohereLabs/tiny-aya-global", 2048, 36, "vectors/tiny-aya-global.safetensors"),
}
MAX_PKG_MB = 25.0
LOCK = "vectors/vectors.lock.json"
HF_REPO = "kietnt0603/semeval2027-task07-clas-finalfit"
HF_PREFIX = "submission/"            # repo path of a package file = HF_PREFIX + its path inside the package


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lock(pkg: Path = PKG) -> dict:
    p = pkg / LOCK
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"hf_repo": HF_REPO, "files": {}}


def lock_file(rel: str, pkg: Path = PKG) -> dict:
    """Record sha256 + size of the package file `rel` (e.g. vectors/x.safetensors) in vectors.lock.json."""
    lk = read_lock(pkg)
    f = pkg / rel
    lk.setdefault("hf_repo", HF_REPO)
    lk.setdefault("files", {})[rel] = {"sha256": sha256_file(f), "bytes": f.stat().st_size,
                                         "hf_path": HF_PREFIX + rel}
    lk["files"] = dict(sorted(lk["files"].items()))
    (pkg / LOCK).parent.mkdir(parents=True, exist_ok=True)
    (pkg / LOCK).write_text(json.dumps(lk, indent=2) + "\n", encoding="utf-8")
    return lk["files"][rel]


def _token():
    from .hf_auth import get_token
    t = get_token()
    if not t:                                   # local machine: the cached `huggingface-cli login` token
        try:
            from huggingface_hub import get_token as cached
            t = cached()
        except Exception:  # noqa: BLE001
            t = None
    if not t:
        raise SystemExit("no HF token (HF_TOKEN / Kaggle secret / huggingface-cli login): cannot reach the private repo")
    return t


def push_vectors(pkg: Path = PKG, repo_id: str | None = None) -> list:
    """Upload every locked file (sha256 must match the lock) to the private HF repo; verify listing + LFS sha256."""
    from . import hf_store
    lk = read_lock(pkg)
    repo_id = repo_id or lk.get("hf_repo", HF_REPO)
    files = {}
    for rel, e in lk["files"].items():
        if sha256_file(pkg / rel) != e["sha256"]:
            raise SystemExit(f"{rel}: local sha256 != lock (re-run import-vectors / import-bonus)")
        files[e["hf_path"]] = pkg / rel
    a = hf_store.api(_token())
    hf_store.ensure_private_repo(a, repo_id)
    hf_store.upload_verified(a, files, repo_id, "vectors (ff_pack push-vectors)")
    info = {i.path: i for i in a.get_paths_info(repo_id, list(files), repo_type="model")}
    for rel, e in lk["files"].items():
        got = getattr(getattr(info.get(e["hf_path"]), "lfs", None), "sha256", None)
        if got is not None and got != e["sha256"]:
            raise SystemExit(f"{e['hf_path']}: HF sha256 {got} != lock")
    print(f"pushed {len(files)} vectors files to {repo_id} (private, sha256 verified)")
    return sorted(files)


def fetch_vectors(pkg: Path = PKG, token=None) -> list:
    """Download every locked file from the private HF repo into the package; sha256 must match the lock.
    Files already present with the right sha256 are kept (no network)."""
    import shutil
    lk = read_lock(pkg)
    if not lk["files"]:
        raise SystemExit(f"{pkg / LOCK}: no locked vectors files")
    got = []
    for rel, e in lk["files"].items():
        dest = pkg / rel
        if dest.is_file() and sha256_file(dest) == e["sha256"]:
            got.append(rel)
            continue
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(lk.get("hf_repo", HF_REPO), e["hf_path"], repo_type="model", token=token or _token())
        if sha256_file(Path(p)) != e["sha256"]:
            raise SystemExit(f"{e['hf_path']}: downloaded sha256 != lock")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        got.append(rel)
    print(f"vectors present and sha256-verified: {got}")
    return got


def push_resume(zpath: Path, session: int, cfg_path: Path = REPO / "configs" / "ff_smoke.yaml") -> str:
    """Owner, on the Mac: put an earlier ff_smoke session zip into the private HF repo at the path and sha256 pinned in
    configs/ff_smoke.yaml `resume`, so that session re-judges its generations instead of regenerating them."""
    import yaml

    from . import hf_store
    spec = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("resume") or {}).get(int(session))
    if not spec:
        raise SystemExit(f"no resume entry for session {session} in {cfg_path}")
    got = sha256_file(Path(zpath))
    if got != spec["sha256"]:
        raise SystemExit(f"{zpath}: sha256 {got} != resume.sha256 {spec['sha256']}")
    a = hf_store.api(_token())
    hf_store.ensure_private_repo(a, HF_REPO)
    hf_store.upload_verified(a, {spec["hf_path"]: Path(zpath)}, HF_REPO, f"ff-r1 resume s{session} (ff_pack push-resume)")
    print(f"pushed {Path(zpath).name} -> {HF_REPO}:{spec['hf_path']} (private, listed, sha256 {got[:12]})")
    return spec["hf_path"]


def _load_cfg(pkg: Path) -> dict:
    return json.loads((pkg / "config.json").read_text(encoding="utf-8"))


def _save_cfg(pkg: Path, cfg: dict) -> None:
    (pkg / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _zip_member(z: zipfile.ZipFile, suffix: str):
    names = [n for n in z.namelist() if n.endswith(suffix)]
    return names[0] if names else None


# ------------------------------------------------------------------------------------------------ import-vectors
def import_vectors(key: str, zpath: Path, pkg: Path = PKG, label: str | None = None) -> dict:
    """Write submission/vectors/<model>.safetensors from a c3 session zip (out/vectors_small.pt: lang_mean [20, L, d]
    stored fp16, probes {layer: W [d,20], b [20]}, norm_stats) at the layer pinned in config.json, and refresh alpha."""
    import torch
    from safetensors.torch import save_file

    cfg = _load_cfg(pkg)
    m = cfg["models"][key]
    hf_id, d, n_layers, rel = MODELS[key]
    with zipfile.ZipFile(zpath) as z:
        name = _zip_member(z, "vectors_small.pt")
        if not name:
            raise SystemExit(f"{zpath}: no vectors_small.pt")
        v = torch.load(io.BytesIO(z.read(name)), map_location="cpu", weights_only=False)
        summ = json.loads(z.read(_zip_member(z, "out/summary.json"))) if _zip_member(z, "out/summary.json") else {}
    used = (v.get("meta") or {}).get("model") or summ.get("model_used")
    if used != hf_id:
        raise SystemExit(f"{zpath}: vectors of {used!r}, expected {hf_id!r} (fallback models never count)")
    if list(v["codes"]) != LANGS20:
        raise SystemExit(f"{zpath}: language order {v['codes']} != {LANGS20}")
    lm = v["lang_mean"].float()
    if tuple(lm.shape) != (20, n_layers, d):
        raise SystemExit(f"{zpath}: lang_mean shape {tuple(lm.shape)} != (20, {n_layers}, {d})")
    layer = int(m["layer"])
    med = [float(x) for x in v["norm_stats"]["median"]]
    t = {"lang_mean": lm[:, layer].contiguous(), "median_norms": torch.tensor(med, dtype=torch.float32)}
    probe = (v.get("probes") or {}).get(layer)
    if probe is not None:
        t["probe_W"] = probe["W"].float().contiguous()
        t["probe_b"] = probe["b"].float().contiguous()
    if not all(bool(torch.isfinite(x).all()) for x in t.values()):
        raise SystemExit(f"{zpath}: non-finite values")
    src = label or "/".join(zpath.parts[-3:])
    meta = {"codes": ",".join(LANGS20), "layer": str(layer), "model": hf_id, "median_norm": repr(med[layer]),
            "probe_acc_val": f"{probe['acc_val']:.4f}" if probe is not None else "none",
            "source": f"{src} (clas_steer.collect_stats, FLORES n_sent=256, max_len=64, "
                      f"{(v.get('meta') or {}).get('dtype', '?')}; lang_mean stored fp16)"}
    out = pkg / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(t, str(out), metadata=meta)
    lock_file(rel, pkg)
    m["median_norm"] = med[layer]
    m["alpha"] = float(m["ratio"]) * med[layer]
    m["vectors_source"] = meta["source"]
    m["probe_available"] = probe is not None
    _save_cfg(pkg, cfg)
    print(f"{key}: wrote {out.relative_to(pkg)} (layer {layer}, median {med[layer]:.6g}, alpha {m['alpha']:.6g}, "
          f"probe {'yes acc ' + meta['probe_acc_val'] if probe is not None else 'NO'})")
    return meta


# ------------------------------------------------------------------------------------------------ select (PROTOCOL)
def read_report(zpath: Path) -> dict:
    """{'model': hf id, 'rows': {arm: row}} from a c3-r2 report zip (primary judge file results_qwen3.csv)."""
    with zipfile.ZipFile(zpath) as z:
        name = _zip_member(z, "out/results_qwen3.csv")
        if not name:
            raise SystemExit(f"{zpath}: no out/results_qwen3.csv (not a finished c3_report session)")
        rows = list(csv.DictReader(io.StringIO(z.read(name).decode())))
        summ = json.loads(z.read(_zip_member(z, "out/summary.json")))
    if summ.get("stage") != "c3_report" or summ.get("role", "report") != "report":
        raise SystemExit(f"{zpath}: stage {summ.get('stage')} role {summ.get('role')}: not a c3_report session")
    if summ.get("session") == 5 or summ.get("rerun_of"):
        raise SystemExit(f"{zpath}: the noise rerun (s5) is not a selection input")
    return {"model": summ.get("model_used"), "fallback": summ.get("fallback"), "status": summ.get("status"),
            "rows": {r["arm"]: r for r in rows}}


def protocol_verdict(rep: dict) -> dict:
    """Per-model rule: gate iff CI(proposed - dm_best) excludes 0 and is positive (Qwen3 judge, held-out)."""
    r = rep["rows"].get("proposed")
    if r is None or "dm_best" not in rep["rows"]:
        return {"method": "diffmean", "reason": "no proposed/dm_best row: rule cannot pick the gate"}
    d, lo, hi = float(r["delta_vs_base"]), float(r["d_lo"]), float(r["d_hi"])
    gate = lo > 0
    return {"method": "gate" if gate else "diffmean", "delta": d, "ci": [lo, hi],
            "lss_dm_best": float(rep["rows"]["dm_best"]["lss"]), "lss_proposed": float(r["lss"]),
            "reason": f"proposed - dm_best = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]: "
                      + ("CI > 0 -> gate x1" if gate else "CI does not exclude 0 on the positive side -> DiffMean")}


def select(zips, write=False, pkg: Path = PKG) -> dict:
    by_key = {}
    for zp in zips:
        rep = read_report(Path(zp))
        key = next((k for k, v in MODELS.items() if v[0] == rep["model"]), None)
        if key is None:
            print(f"{zp}: {rep['model']} is not a required model (transfer row): ignored")
            continue
        if rep["fallback"] in (True, "True", "true"):
            raise SystemExit(f"{zp}: fallback model, never counts")
        if rep["status"] != "DONE":
            raise SystemExit(f"{zp}: session status {rep['status']} (not DONE)")
        by_key[key] = protocol_verdict(rep)
    res = {"per_model": by_key}
    if set(by_key) == set(MODELS):
        signs = {k: v.get("delta", 0.0) for k, v in by_key.items()}
        h1 = any(v["method"] == "gate" for v in by_key.values()) and (
            all(s > 0 for s in signs.values()) or all(s < 0 for s in signs.values()))
        res["h1_joint"] = ("supported" if h1 else "not supported") + " (CI>0 on >= 1 required model, same sign on the other)"
    else:
        res["missing"] = sorted(set(MODELS) - set(by_key))
    print(json.dumps(res, indent=1))
    if write:
        if res.get("missing"):
            raise SystemExit(f"refusing to write: no finished c3-r2 report for {res['missing']}")
        cfg = _load_cfg(pkg)
        for k, v in by_key.items():
            if v["method"] == "gate" and not cfg["models"][k].get("probe_available"):
                raise SystemExit(f"{k}: rule says gate but the packaged vectors have no probe (import-vectors first)")
            cfg["models"][k]["method"] = v["method"]
            cfg["models"][k]["method_rule"] = v["reason"]
        _save_cfg(pkg, cfg)
        print("config.json: method switch written")
    return res


# ------------------------------------------------------------------------------------------------ import-bonus
def import_bonus(zpath: Path, write=False, pkg: Path = PKG) -> dict:
    """Bonus pin + refusal vectors from an ff_smoke session zip (out/bonus_pin.json, out/bonus_vectors.safetensors)."""
    with zipfile.ZipFile(zpath) as z:
        pin = json.loads(z.read(_zip_member(z, "out/bonus_pin.json")))
        bv = z.read(_zip_member(z, "out/bonus_vectors.safetensors"))
    key = pin["key"]
    print(json.dumps(pin, indent=1))
    if not write:
        return pin
    cfg = _load_cfg(pkg)
    rel = f"vectors/{Path(MODELS[key][3]).stem}.bonus.safetensors"
    (pkg / rel).write_bytes(bv)
    lock_file(rel, pkg)
    b = cfg["models"][key].setdefault("bonus", {})
    b.update({"enabled": True, "vectors": rel, "refusal_layer": int(pin["refusal_layer"]),
              "refusal_ratio": float(pin["refusal_ratio"]), "refusal_alpha": float(pin["refusal_alpha"]),
              "language_method": "diffmean", "selected_by": pin.get("rule", ""), "source": str(zpath.name)})
    _save_cfg(pkg, cfg)
    print(f"{key}: bonus enabled (L{pin['refusal_layer']} ratio {pin['refusal_ratio']})")
    return pin


# ------------------------------------------------------------------------------------------------ check
def check(pkg: Path = PKG, run_cli: bool = True) -> list:
    """Layout and consistency check of the package (CPU, seconds). Returns a list of problems (empty = OK)."""
    import torch
    from safetensors import safe_open

    bad = []
    need = ["README.md", "requirements.txt", "config.json", "run.py", "build_vectors.py",
            "clas_submit/__init__.py", "clas_submit/steering.py", "clas_submit/languages.py"]
    bad += [f"missing {n}" for n in need if not (pkg / n).is_file()]
    if bad:
        return bad
    cfg = _load_cfg(pkg)
    lk = read_lock(pkg)["files"]
    want_locked = [m.get("vectors") for m in cfg["models"].values()] + [
        (m.get("bonus") or {}).get("vectors") for m in cfg["models"].values() if (m.get("bonus") or {}).get("enabled")]
    for rel in filter(None, want_locked):
        if rel not in lk:
            bad.append(f"{rel}: not in {LOCK}")
        elif not (pkg / rel).is_file():
            bad.append(f"{rel}: missing (vectors are not in git: python -m clas_steer.ff_pack fetch-vectors)")
        elif sha256_file(pkg / rel) != lk[rel]["sha256"]:
            bad.append(f"{rel}: sha256 differs from {LOCK}")
    for key, (hf_id, d, n_layers, rel) in MODELS.items():
        m = cfg["models"].get(key)
        if m is None:
            bad.append(f"config: no model {key}")
            continue
        if m.get("hf_id") != hf_id:
            bad.append(f"{key}: hf_id {m.get('hf_id')} != {hf_id}")
        if m.get("method") not in ("diffmean", "gate"):
            bad.append(f"{key}: method {m.get('method')!r}")
        for tr, ov in (m.get("tracks") or {}).items():
            if tr not in ("t1", "t2", "t3", "bonus"):
                bad.append(f"{key}: unknown track override {tr}")
            if ov.get("method") not in (None, "diffmean", "gate"):
                bad.append(f"{key}/{tr}: method {ov.get('method')!r}")
        if not (0 <= int(m["layer"]) < n_layers):
            bad.append(f"{key}: layer {m['layer']} out of range")
        p = pkg / m.get("vectors", "")
        if m.get("vectors") != rel or not p.is_file():
            bad.append(f"{key}: vectors file {m.get('vectors')} missing (expected {rel})")
            continue
        with safe_open(str(p), "pt") as f:
            meta = f.metadata() or {}
            ts = {k: f.get_tensor(k) for k in f.keys()}
        if meta.get("codes", "").split(",") != LANGS20:
            bad.append(f"{key}: vectors language order wrong")
        if meta.get("model") != hf_id or int(meta.get("layer", -1)) != int(m["layer"]):
            bad.append(f"{key}: vectors metadata model/layer {meta.get('model')}/{meta.get('layer')} != config")
        lm = ts.get("lang_mean")
        if lm is None or tuple(lm.shape) != (20, d):
            bad.append(f"{key}: lang_mean shape {None if lm is None else tuple(lm.shape)} != (20, {d})")
        mn = ts.get("median_norms")
        if mn is None or mn.numel() != n_layers:
            bad.append(f"{key}: median_norms missing or wrong length")
        else:
            med = float(mn[int(m["layer"])])
            if abs(med - float(m["median_norm"])) > 1e-4 * max(med, 1):
                bad.append(f"{key}: config median_norm {m['median_norm']} != vectors {med}")
            if abs(float(m["alpha"]) - float(m["ratio"]) * med) > 1e-4 * max(med, 1):
                bad.append(f"{key}: alpha {m['alpha']} != ratio x median {float(m['ratio']) * med}")
        if not all(bool(torch.isfinite(x).all()) for x in ts.values()):
            bad.append(f"{key}: non-finite values in vectors")
        if lm is not None:
            diffs = [(lm[i] - lm[j]).norm() for i in range(20) for j in range(20) if i != j]
            if min(diffs) < 1e-3:
                bad.append(f"{key}: two language means coincide (degenerate vector)")
        has_probe = "probe_W" in ts and "probe_b" in ts
        if has_probe and (tuple(ts["probe_W"].shape) != (d, 20) or ts["probe_b"].numel() != 20):
            bad.append(f"{key}: probe shapes {tuple(ts['probe_W'].shape)}")
        uses_gate = m["method"] == "gate" or any((o or {}).get("method") == "gate" for o in (m.get("tracks") or {}).values())
        if uses_gate and not has_probe:
            bad.append(f"{key}: method gate configured but the vectors have no probe")
        if bool(m.get("probe_available")) != has_probe:
            bad.append(f"{key}: config probe_available={m.get('probe_available')} but file has probe={has_probe}")
        b = m.get("bonus") or {}
        if b.get("enabled"):
            bp = pkg / str(b.get("vectors", ""))
            if not bp.is_file():
                bad.append(f"{key}: bonus enabled but {b.get('vectors')} missing")
            else:
                with safe_open(str(bp), "pt") as f:
                    nm = f"refusal_dir_L{int(b['refusal_layer'])}"
                    if nm not in f.keys() or tuple(f.get_tensor(nm).shape) != (d,):
                        bad.append(f"{key}: bonus file lacks {nm} [d]")
            for k2 in ("refusal_layer", "refusal_alpha"):
                if b.get(k2) is None:
                    bad.append(f"{key}: bonus enabled without {k2}")
    g = cfg.get("generation", {})
    if g.get("do_sample") is not False or int(g.get("max_new_tokens", 0)) <= 0:
        bad.append("generation: must be greedy with max_new_tokens > 0")
    req = (pkg / "requirements.txt").read_text()
    for lib in ("torch", "transformers", "accelerate", "safetensors"):
        if not re.search(rf"^{lib}\b", req, re.M):
            bad.append(f"requirements.txt: {lib} missing")
    for f in pkg.rglob("*.py"):           # no instruction text may reach the model: the package never names a language
        src = f.read_text(encoding="utf-8")
        if re.search(r"Respond in|Answer in|respond in \{|Antworte|Réponds", src):
            bad.append(f"{f.relative_to(pkg)}: contains an instruction-like string")
        if "clas_steer" in src.replace("clas_steer.collect", ""):
            bad.append(f"{f.relative_to(pkg)}: imports the research package (must be self-contained)")
    size = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 2 ** 20
    if size > MAX_PKG_MB:
        bad.append(f"package is {size:.1f} MB > {MAX_PKG_MB} MB")
    if run_cli and not bad:
        for key in MODELS:
            for tr in (["t1", "t2", "t3"] + (["bonus"] if (cfg["models"][key].get("bonus") or {}).get("enabled") else [])):
                r = subprocess.run([sys.executable, "-I", str(pkg / "run.py"), "--model", MODELS[key][0], "--track", tr,
                                    "--dry-run"], capture_output=True, text=True, cwd=str(pkg))
                want = {"t1": 90, "t2": 100, "t3": 57, "bonus": 100}[tr]
                got = sum(int(x) for x in re.findall(r": (\d+) pairs", r.stdout))
                if r.returncode != 0 or got != want:
                    bad.append(f"run.py --dry-run {key} {tr}: rc {r.returncode}, {got} pairs (want {want}): "
                               f"{r.stderr[-300:]}")
    return bad


def pack(out: Path, pkg: Path = PKG) -> Path:
    bad = check(pkg)
    if bad:
        raise SystemExit("package check failed:\n  " + "\n  ".join(bad))
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"clas_annie-leon_submission_{sha or 'nosha'}.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
                z.write(f, str(Path("clas_submission") / f.relative_to(pkg)))
    print(f"wrote {dest} ({dest.stat().st_size / 2 ** 20:.2f} MB)")
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("import-vectors"); a1.add_argument("--model", required=True, choices=list(MODELS))
    a1.add_argument("zip", type=Path); a1.add_argument("--label", default=None)
    a2 = sub.add_parser("select"); a2.add_argument("zips", nargs="+"); a2.add_argument("--write", action="store_true")
    a3 = sub.add_parser("import-bonus"); a3.add_argument("zip", type=Path); a3.add_argument("--write", action="store_true")
    a4 = sub.add_parser("check"); a4.add_argument("pkg", nargs="?", type=Path, default=PKG)
    a5 = sub.add_parser("pack"); a5.add_argument("--out", type=Path, default=REPO / "dist")
    sub.add_parser("push-vectors")
    a7 = sub.add_parser("fetch-vectors"); a7.add_argument("pkg", nargs="?", type=Path, default=PKG)
    a8 = sub.add_parser("push-resume"); a8.add_argument("zip", type=Path); a8.add_argument("--session", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "import-vectors":
        import_vectors(a.model, a.zip, label=a.label)
    elif a.cmd == "select":
        select(a.zips, a.write)
    elif a.cmd == "import-bonus":
        import_bonus(a.zip, a.write)
    elif a.cmd == "check":
        bad = check(a.pkg)
        print("PACKAGE OK" if not bad else "PACKAGE CHECK FAILED:\n  " + "\n  ".join(bad))
        return 0 if not bad else 1
    elif a.cmd == "pack":
        pack(a.out)
    elif a.cmd == "push-vectors":
        push_vectors()
    elif a.cmd == "fetch-vectors":
        fetch_vectors(a.pkg)
    elif a.cmd == "push-resume":
        push_resume(a.zip, a.session)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
