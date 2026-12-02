"""Data access. Nothing here is committed: data/ is git-ignored (licences).

train/<code>.txt       FLORES-200 sentences (parallel across languages, same order)
validation/<code>.txt  CLaS-Bench questions (70 parallel questions per language)

FLORES source: the organizers' download_data.py uses openlanguagedata/flores_plus, which is
GATED on Hugging Face (needs an HF token + accepted terms). We use the ungated mirror
mteb/flores (FLORES-200 dev + devtest, 204 languages, parallel columns) instead.
"""
from pathlib import Path

from . import langs as L

CLAS_REPO = "DGurgurov/CLaS-Bench"  # ungated HF dataset, one parquet per language
CLAS_CODE_OVERRIDES = {"cs": "cz"}  # organizers' naming quirk


def _read_lines(path: Path, k=None) -> list:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[:k] if k else lines


def load_lines(data_dir, kind: str, codes, k=None) -> dict:
    out = {}
    for c in codes:
        p = Path(data_dir) / kind / f"{c}.txt"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run: python -m clas_steer.data --out {data_dir}")
        out[c] = _read_lines(p, k)
    return out


def fetch_validation(code: str) -> list:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    last = None
    for cid in dict.fromkeys([code, CLAS_CODE_OVERRIDES.get(code, code)]):
        try:
            p = hf_hub_download(CLAS_REPO, f"{cid}/train-00000-of-00001.parquet", repo_type="dataset")
            df = pd.read_parquet(p).sort_values("question_id").drop_duplicates("question_id")
            return [str(q) for q in df["question"].tolist()]
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"validation fetch failed for {code}: {last}")


def fetch_flores(codes, splits=("dev", "devtest")) -> dict:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    frames = [pd.read_parquet(hf_hub_download("mteb/flores", f"{s}.parquet", repo_type="dataset"))
              for s in splits]
    df = pd.concat(frames, ignore_index=True)
    out = {}
    for c in codes:
        col = L.get(c).flores
        if col not in df.columns:
            raise KeyError(f"{col} not in mteb/flores")
        out[c] = [" ".join(str(s).split()) for s in df[col].tolist()]
    return out


def download(out_dir, codes=None, skip_train=False, skip_validation=False) -> None:
    codes = list(codes or L.ALL)
    out = Path(out_dir)
    if not skip_validation:
        for c in codes:
            p = out / "validation" / f"{c}.txt"
            if p.exists():
                continue
            qs = fetch_validation(c)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(q.strip().replace("\n", " ") for q in qs) + "\n", encoding="utf-8")
            print(f"validation {c}: {len(qs)}")
    if not skip_train:
        todo = [c for c in codes if not (out / "train" / f"{c}.txt").exists()]
        if todo:
            fl = fetch_flores(todo)
            for c, sents in fl.items():
                p = out / "train" / f"{c}.txt"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(sents) + "\n", encoding="utf-8")
                print(f"train {c}: {len(sents)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--langs", nargs="+", default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-validation", action="store_true")
    a = ap.parse_args()
    download(a.out, a.langs, a.skip_train, a.skip_validation)
