"""fp16 (Kaggle T4) vs bf16 (A100/H100) vs fp32 reference: is the steering hook dtype-safe?

Stats are collected once in fp32; the same steering (gated + orthogonal + source-ablation, the most
numerically involved variant) is then run in every dtype. Reports max |delta logit|, top-1 agreement
over all prompt positions, KL at the last position, finiteness and greedy-text prefix agreement
against fp32. T4 has no native bf16 (emulated, slow); bf16 results are still informative on CPU/A100.
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch

from .collect import collect_stats
from .data import load_lines
from .model import chat_text, encode, generate, get_layers, load_model, model_device
from .steer import SteerConfig, SteeringController

DEFAULT_PROMPTS = ["How can I improve my time management skills?",
                   "What are the main causes of climate change?",
                   "Explain how a neural network learns."]


def _steered_logits(model, tok, items, ctrl):
    tok.padding_side = "left"
    texts = [chat_text(tok, it["prompt"]) for it in items]
    enc = encode(tok, texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model_device(model))
    ctrl.set_batch(items)
    with torch.no_grad():
        return model(**enc).logits.float().cpu(), enc["attention_mask"].cpu()


def run(model_id: str, data_dir="data", dtypes=("fp32", "bf16", "fp16"), device="cpu", langs=("en", "de", "fr"),
        n_sent=48, layer: int | None = None, alpha: float = 5.0, out_csv=None, token=None, log=print) -> list:
    model, tok = load_model(model_id, "fp32", device=device, token=token)
    n_layers = len(get_layers(model))
    layer = layer if layer is not None else int(0.6 * n_layers)
    fl = load_lines(data_dir, "train", list(langs), n_sent)
    stats = collect_stats(model, tok, fl, probe_layers=[layer], n_sent=n_sent, batch_size=16, log=lambda *a: None)
    cfg = SteerConfig(layers=[layer], alpha=alpha, gate=True, orth_k=4, ablate_src=True)
    items = [{"src": "en", "tgt": "de", "prompt": p, "question": p} for p in DEFAULT_PROMPTS]
    ref = None
    rows = []
    for name in dtypes:
        try:
            if name != "fp32":
                del model
                model, tok = load_model(model_id, name, device=device, token=token)
            ctrl = SteeringController(stats, cfg).attach(model)
            lg, am = _steered_logits(model, tok, items, ctrl)
            txt = generate(model, tok, items, controller=ctrl, max_new_tokens=24, batch_size=3)
            ctrl.detach()
            if ref is None:
                ref = (lg, am, txt)
            rl, ram, rt = ref
            m = am.bool()
            row = {"dtype": name, "device": device, "layer": layer, "alpha": alpha,
                   "finite": bool(torch.isfinite(lg[m]).all()),
                   "max_abs_dlogit": float((lg - rl)[m].abs().max()),
                   "top1_agree": float((lg.argmax(-1) == rl.argmax(-1))[m].float().mean()),
                   "kl_last": float(torch.nn.functional.kl_div(torch.log_softmax(lg[:, -1], -1),
                                                               torch.softmax(rl[:, -1], -1), reduction="batchmean")),
                   "text_prefix_agree": sum(_prefix(a, b) for a, b in zip(txt, rt)) / len(txt)}
        except Exception as e:  # noqa: BLE001
            row = {"dtype": name, "device": device, "layer": layer, "alpha": alpha, "finite": False,
                   "error": f"{type(e).__name__}: {e}"[:200]}
        log(row)
        rows.append(row)
    if out_csv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: ["dtype", "device", "layer", "alpha"].index(k)
                      if k in ("dtype", "device", "layer", "alpha") else 9)
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return rows


def _prefix(a: str, b: str) -> float:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(b), 1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="dtype_check.csv")
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "bf16", "fp16"])
    a = ap.parse_args()
    run(a.model, dtypes=a.dtypes, device=a.device, out_csv=a.out)
