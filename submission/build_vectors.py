#!/usr/bin/env python3
"""Rebuild the steering vectors of one model from FLORES-200 (optional: the shipped vectors/*.safetensors are
what the submission uses; this script documents and reproduces how they were made).

    python build_vectors.py --model meta-llama/Llama-3.1-8B-Instruct --layer 6 --out vectors/rebuilt_llama.safetensors

Data: the first 256 sentences of FLORES-200 dev+devtest (HF dataset mteb/flores, ungated mirror) for the 20 track
languages, whitespace-normalised. Per language: token-weighted mean of the decoder-layer output at --layer over all
tokens except the first one (attention sink), max 64 tokens per sentence, batch 16, right padding. Also: the median
per-token residual norm at every layer (alpha = ratio x median at the pinned layer) and a linear language-ID probe
at --layer (multinomial logistic regression on 6 sampled tokens per sentence, seed 0), used only by method "gate".
This is the same procedure (and random stream) as clas_steer.collect.collect_stats in our research code.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clas_submit import languages as L  # noqa: E402
from clas_submit.steering import encode, get_layers, load_model  # noqa: E402

FLORES_COL = {"ar": "arb_Arab", "cs": "ces_Latn", "de": "deu_Latn", "el": "ell_Grek", "en": "eng_Latn",
              "es": "spa_Latn", "fa": "pes_Arab", "fr": "fra_Latn", "hi": "hin_Deva", "ja": "jpn_Jpan",
              "ko": "kor_Hang", "mt": "mlt_Latn", "no": "nob_Latn", "ru": "rus_Cyrl", "sw": "swh_Latn",
              "th": "tha_Thai", "tr": "tur_Latn", "uk": "ukr_Cyrl", "vi": "vie_Latn", "zh": "zho_Hans"}


def fetch_flores(codes, n_sent: int) -> dict:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.concat([pd.read_parquet(hf_hub_download("mteb/flores", f"{s}.parquet", repo_type="dataset"))
                    for s in ("dev", "devtest")], ignore_index=True)
    return {c: [" ".join(str(s).split()) for s in df[FLORES_COL[c]].tolist()][:n_sent] for c in codes}


@torch.enable_grad()
def fit_probe(X, y, n_classes, steps=150, wd=1e-3, lr=0.05, val_frac=0.15, seed=0, device="cpu") -> dict:
    g = torch.Generator().manual_seed(seed)
    N = X.shape[0]
    perm = torch.randperm(N, generator=g)
    nv = max(1, int(N * val_frac))
    vi, ti = perm[:nv], perm[nv:]
    Xf = X.float()
    mu = Xf[ti].mean(0)
    sd = Xf[ti].std(0).clamp_min(1e-4)
    Z = ((Xf - mu) / sd).to(device)
    yy = y.to(device)
    W = torch.zeros(Z.shape[1], n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z[ti.to(device)] @ W + b, yy[ti.to(device)]) + wd * (W ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (Z @ W + b).argmax(-1)
        acc_v = (pred[vi.to(device)] == yy[vi.to(device)]).float().mean().item()
        Wr = (W / sd.to(device)[:, None]).cpu()
        br = (b - (mu.to(device) / sd.to(device)) @ W).cpu()
    return {"W": Wr.float(), "b": br.float(), "acc_val": acc_v}


@torch.no_grad()
def collect(model, tok, sentences: dict, layer: int, max_len=64, batch_size=16, tokens_per_sent=6, seed=0,
            log=print) -> dict:
    codes = list(sentences)
    layers = get_layers(model)
    n_layers = len(layers)
    dev = next(model.parameters()).device
    tok.padding_side = "right"
    g = torch.Generator().manual_seed(seed)
    st = {"mask": None, "mean": None, "sample": None}
    norms = [[] for _ in range(n_layers)]
    lang_sum = torch.zeros(len(codes), model.config.hidden_size, dtype=torch.float64)
    lang_cnt = torch.zeros(len(codes), dtype=torch.float64)
    PX, Py = [], []

    def make(li):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            m = st["mask"].to(h.device)
            hf = h.float()
            norms[li].append(hf.norm(dim=-1)[m > 0].half().cpu())
            if li == layer:
                st["mean"] = ((hf * m[..., None]).sum(1) / m.sum(1).clamp_min(1)[:, None]).cpu()
                B, S = m.shape
                k = min(tokens_per_sent, S)
                pos = torch.multinomial(m.cpu() + 1e-9, k, replacement=False, generator=g)
                rows = torch.arange(B)[:, None].expand(-1, k)
                sel = m.cpu()[rows, pos] > 0
                st["sample"] = hf.cpu()[rows, pos][sel].half()
        return hook

    hs = [layers[i].register_forward_hook(make(i)) for i in range(n_layers)]
    try:
        for ci, c in enumerate(codes):
            sents = sentences[c]
            for s in range(0, len(sents), batch_size):
                enc = encode(tok, sents[s:s + batch_size], return_tensors="pt", padding=True, truncation=True,
                             max_length=max_len)
                m = enc["attention_mask"].clone().float()
                m[torch.arange(m.shape[0]), m.argmax(1)] = 0.0          # drop the first real token (attention sink)
                if m.sum() == 0:
                    continue
                st["mask"] = m
                model(**{k: v.to(dev) for k, v in enc.items()})
                lang_sum[ci] += (st["mean"].double() * m.sum(1).clamp_min(1)[:, None].double()).sum(0)
                lang_cnt[ci] += float(m.sum())
                PX.append(st["sample"])
                Py.append(torch.full((st["sample"].shape[0],), ci, dtype=torch.long))
            log(f"collected {c}: {int(lang_cnt[ci])} tokens")
    finally:
        for h in hs:
            h.remove()
    med = [float(torch.cat(v).float().median()) for v in norms]
    probe = fit_probe(torch.cat(PX), torch.cat(Py), len(codes), seed=seed,
                      device="cuda" if torch.cuda.is_available() else "cpu")
    log(f"probe layer {layer}: val acc {probe['acc_val']:.3f}")
    return {"codes": codes, "lang_mean": (lang_sum / lang_cnt[:, None]).float(), "median_norms": med, "probe": probe}


def save(path: Path, res: dict, layer: int, model_id: str, source: str) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"lang_mean": res["lang_mean"].contiguous(), "probe_W": res["probe"]["W"].contiguous(),
               "probe_b": res["probe"]["b"].contiguous(),
               "median_norms": torch.tensor(res["median_norms"], dtype=torch.float32)},
              str(path), metadata={"codes": ",".join(res["codes"]), "layer": str(layer), "model": model_id,
                                   "median_norm": repr(res["median_norms"][layer]),
                                   "probe_acc_val": f"{res['probe']['acc_val']:.4f}", "source": source})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-sent", type=int, default=256)
    p.add_argument("--dtype", default="auto")
    a = p.parse_args(argv)
    model, tok = load_model(a.model, a.dtype)
    res = collect(model, tok, fetch_flores(L.TRACK_LANGS, a.n_sent), a.layer)
    save(a.out, res, a.layer, a.model, f"build_vectors.py n_sent={a.n_sent} dtype={next(model.parameters()).dtype}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
