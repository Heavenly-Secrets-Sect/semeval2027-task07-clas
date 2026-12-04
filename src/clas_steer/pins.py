"""Write the c3-r2 pins (configs/c3_report.yaml) from the c3-r1 + c3-r1b result zips: verified, never guessed.

    python -m clas_steer.pins ZIP [ZIP ...] [--write configs/c3_report.yaml] [--json configs/c3_report_pins.json]

Inputs: every c3_select (c3-r1, incl. the tiny-aya rerun c3-r1-s2) and c3_grid (c3-r1b) session zip. Each zip's
out/summary.json names the model actually used; FALLBACK sessions are ignored (a fallback never stands in for a
required model). Rules (PROTOCOL change log 2026-12-04, written before any c3-r1b result):
  1. Anchor check: every c3_grid session re-ran the c3-r1 base; its proxy LSS must match the c3-r1 value within
     ANCHOR_TOL (greedy decoding is deterministic). Otherwise that model is refused (sessions not comparable).
  2. Base (dm_best) = best DiffMean point over the union of the c3-r1 grid and the c3-r1b grids of that model, by
     proxy LSS, then LFS, then OR (the value from the earliest session where the point ran).
  3. Edge check: the base needs a tried layer below it (or layer <= 2, the design floor) and above it, and a tried
     ratio below and above it AT ITS LAYER. A base on an edge is refused (widen the grid first).
  4. lape_rate = c3-r1 baseline.json best_lape of that model.
  5. proposed (one component set for every model): a component (gate_m1, gate_m1.5, orth_k8) is kept iff its c3-r1
     paired CI vs the pinned base excludes 0 and is positive on >= 1 required model (Llama-3.1-8B, tiny-aya-global)
     with the same sign on the other. Both required models must be present, else proposed stays null (c3-r2 refuses).
     gate_mult = the passing gate multiplier with the larger mean gain over the two required models.
     The gate twin at the new base (c3-r1b) is reported in the provenance, not re-selected.
A model that fails a check keeps a null pin, so only its c3-r2 session refuses to start (exit 8, PIN REQUIRED).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

ANCHOR_TOL = 0.02
FLOOR_LAYER = 2
REQUIRED = ("llama", "aya")
KEYS = {"meta-llama/Llama-3.1-8B-Instruct": "llama", "CohereLabs/tiny-aya-global": "aya",
        "Qwen/Qwen2.5-7B-Instruct": "qwen", "mistralai/Mistral-7B-Instruct-v0.3": "mistral"}
DM = re.compile(r"^dm_l(\d+)_r([0-9.]+)$")


class PinError(RuntimeError):
    pass


def _find(z: zipfile.ZipFile, name: str):
    for n in z.namelist():
        if n == name or n.endswith("/" + name):
            return n
    return None


def _csv(z, name):
    n = _find(z, name)
    return list(csv.DictReader(io.StringIO(z.read(n).decode("utf-8")))) if n else []


def _json(z, name):
    n = _find(z, name)
    return json.loads(z.read(n)) if n else None


def read_session(path) -> dict:
    with zipfile.ZipFile(path) as z:
        summ = _json(z, "out/summary.json") or {}
        sn = _find(z, "out/summary.json")
        return {"path": str(path), "time": tuple(z.getinfo(sn).date_time) if sn else (0,), "stage": summ.get("stage", ""), "session": summ.get("session"),
                "role": summ.get("role", ""), "model_used": summ.get("model_used", ""),
                "fallback": bool(summ.get("fallback", False)), "status": summ.get("status", ""),
                "results": _csv(z, "out/results_proxy.csv"), "components": _csv(z, "out/components_proxy.csv"),
                "twins": _csv(z, "out/twins_proxy.csv"), "baseline": _json(z, "out/baseline.json"),
                "n_layers": (_json(z, "out/norms.json") or {}).get("n_layers")}


def _f(x):
    return float(x) if x not in ("", None) else None


def dm_points(rows) -> dict:
    out = {}
    for r in rows:
        m = DM.match(r["arm"])
        if m:
            out[(int(m.group(1)), float(m.group(2)))] = {"arm": r["arm"], "lss": _f(r["lss"]), "lfs": _f(r["lfs"]),
                                                          "or": _f(r["or"])}
    return out


def edge_problems(base, tried) -> list:
    l, r = base
    layers = sorted({p[0] for p in tried})
    ratios = sorted({p[1] for p in tried if p[0] == l})
    out = []
    if l > FLOOR_LAYER and not any(x < l for x in layers):
        out.append("lowest_layer")
    if not any(x > l for x in layers):
        out.append("highest_layer")
    if not any(x < r for x in ratios):
        out.append("smallest_ratio_at_layer")
    if not any(x > r for x in ratios):
        out.append("largest_ratio_at_layer")
    return out


def latest_selection(sel: list) -> dict:
    """The selection session to trust: the latest DONE one (by the time of its summary.json), else the latest."""
    sel = sorted(sel, key=lambda s: s["time"])
    done = [s for s in sel if s["status"] == "DONE"]
    return (done or sel)[-1]


def model_pin(sessions: list) -> dict:
    """sessions: read_session() dicts of ONE model (no fallbacks). Returns the pin + provenance or raises PinError."""
    sel = [s for s in sessions if s["role"] == "select"]
    grid = [s for s in sessions if s["role"] == "grid"]
    if not sel:
        raise PinError("no c3-r1 select session")
    r1 = latest_selection(sel)
    pts = {}
    src = {}
    for p, v in dm_points(r1["results"]).items():
        pts[p], src[p] = v, f"c3-r1 s{r1['session']}"
    anchors = []
    for g in grid:
        gp = dm_points(g["results"])
        shared = [p for p in gp if p in dm_points(r1["results"])]
        if not shared:
            raise PinError(f"grid session s{g['session']} has no anchor shared with c3-r1")
        for p in shared:
            d = gp[p]["lss"] - pts[p]["lss"]
            anchors.append({"session": g["session"], "arm": gp[p]["arm"], "r1": pts[p]["lss"], "r1b": gp[p]["lss"], "diff": d})
            if abs(d) > ANCHOR_TOL:
                raise PinError(f"anchor {gp[p]['arm']} moved by {d:+.3f} (> {ANCHOR_TOL}) in grid session s{g['session']}: "
                               "sessions are not comparable")
        for p, v in gp.items():
            if p not in pts:
                pts[p], src[p] = v, f"c3-r1b s{g['session']}"
    if not pts:
        raise PinError("no DiffMean point scored")
    base = max(pts, key=lambda p: (pts[p]["lss"], pts[p]["lfs"], pts[p]["or"]))
    edges = edge_problems(base, list(pts))
    if edges:
        raise PinError(f"base {pts[base]['arm']} ({pts[base]['lss']:.3f}) sits at the grid edge {edges}: widen the grid")
    bl = r1["baseline"] or {}
    lape = (bl.get("best_lape") or {}).get("arm", "")
    m = re.match(r"^lape_r([0-9.]+)$", lape)
    if not m:
        raise PinError("c3-r1 baseline.json has no best_lape")
    twin = None
    for g in grid:
        for t in g["twins"]:
            if t["base"] == pts[base]["arm"]:
                twin = {"session": g["session"], "twin": t["twin"], "delta": _f(t["delta"]), "ci": [_f(t["d_lo"]), _f(t["d_hi"])]}
    rate = float(m.group(1))
    return {"pin": {"layer": base[0], "ratio": base[1], "lape_rate": int(rate) if rate.is_integer() else rate},
            "provenance": {"dm_best": pts[base]["arm"], "lss_proxy_q0_29": pts[base]["lss"], "from": src[base],
                           "r1_base": bl.get("arm"), "n_points": len(pts), "anchors": anchors, "gate_twin_at_base": twin,
                           "best_lape": lape, "n_layers": r1["n_layers"]}}


def decide_proposed(comp_by_model: dict) -> tuple:
    """comp_by_model: {"llama": [components_proxy rows], "aya": [...]} from c3-r1. Returns (proposed | None, reasons)."""
    miss = [k for k in REQUIRED if not comp_by_model.get(k)]
    if miss:
        return None, {"error": f"required model(s) {miss} have no c3-r1 component table: proposed stays null"}
    fam = {k: {r["family"]: r for r in comp_by_model[k]} for k in REQUIRED}
    reasons, passing = {}, {}
    for c in ("gate_m1", "gate_m1.5", "orth_k8"):
        rows = [fam[k].get(c) for k in REQUIRED]
        if any(r is None for r in rows):
            reasons[c] = "missing on a required model"
            continue
        lo = [_f(r["ci_lo"]) for r in rows]
        gain = [_f(r["gain"]) for r in rows]
        ok = any(l > 0 for l in lo) and all(g > 0 for g in gain)
        reasons[c] = {"ci_lo": dict(zip(REQUIRED, lo)), "gain": dict(zip(REQUIRED, gain)), "kept": ok}
        if ok:
            passing[c] = sum(gain) / len(gain)
    gates = [c for c in passing if c.startswith("gate_m")]
    gm = max(gates, key=lambda c: passing[c]) if gates else None
    prop = {"gate_mult": float(gm[len("gate_m"):]) if gm else None, "orth": "orth_k8" in passing,
            "heads": False, "cgate": False}
    if prop["gate_mult"] is None and not prop["orth"]:
        prop = {}
    return prop, reasons


def build_pins(paths) -> dict:
    sess = [read_session(p) for p in paths]
    by: dict = {}
    ignored = []
    for s in sess:
        key = KEYS.get(s["model_used"])
        if key is None or s["fallback"] or s["role"] not in ("select", "grid"):
            ignored.append({"path": s["path"], "model_used": s["model_used"], "fallback": s["fallback"], "role": s["role"]})
            continue
        by.setdefault(key, []).append(s)
    out = {"pins": {}, "provenance": {}, "errors": {}, "ignored": ignored}
    comp = {}
    for key, ss in by.items():
        sel = [s for s in ss if s["role"] == "select"]
        if sel:
            comp[key] = latest_selection(sel)["components"]
        try:
            mp = model_pin(ss)
            out["pins"][key] = mp["pin"]
            out["provenance"][key] = mp["provenance"]
        except PinError as e:
            out["errors"][key] = str(e)
    prop, why = decide_proposed(comp)
    out["proposed"] = prop
    out["proposed_reasons"] = why
    for key in list(out["pins"]):
        out["pins"][key]["proposed"] = prop
    return out


NULL_PIN = {"layer": None, "layer_frac": None, "ratio": None, "lape_rate": None, "proposed": None}


def write_yaml(cfg_path: Path, pins: dict, clear=()):
    """Replace the one-line `  <key>: {...}` entries under `pins:`. Keys in `clear` (models that now fail a check)
    are reset to null, so an old pin can never survive a failed re-check."""
    lines = cfg_path.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.startswith("pins:"))
    for i in range(i0 + 1, len(lines)):
        if not lines[i].startswith("  "):
            break
        m = re.match(r"^  (\w+):\s*\{", lines[i])
        if m and m.group(1) in clear and m.group(1) not in pins:
            lines[i] = f"  {m.group(1)}: {json.dumps(NULL_PIN)}   # cleared by clas_steer.pins: failed a check (see c3_report_pins.json)"
        elif m and m.group(1) in pins:
            p = pins[m.group(1)]
            body = json.dumps({"layer": p["layer"], "layer_frac": None, "ratio": p["ratio"], "lape_rate": p["lape_rate"],
                               "proposed": p["proposed"]})
            lines[i] = f"  {m.group(1)}: {body}   # written by clas_steer.pins (provenance: configs/c3_report_pins.json)"
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--write", default=None, help="configs/c3_report.yaml to update (only verified pins)")
    ap.add_argument("--json", default=None, help="provenance file, e.g. configs/c3_report_pins.json")
    a = ap.parse_args(argv)
    res = build_pins([Path(p) for p in a.zips])
    print(json.dumps({k: res[k] for k in ("pins", "errors", "proposed", "proposed_reasons")}, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if a.write:
        write_yaml(Path(a.write), res["pins"] if res["proposed"] is not None else
                   {k: dict(v, proposed=None) for k, v in res["pins"].items()}, clear=set(res["errors"]))
    return 0 if not res["errors"] and res["proposed"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
