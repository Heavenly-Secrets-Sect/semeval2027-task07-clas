"""Model loading, layer lookup and batched greedy generation (HF transformers).

Model-agnostic: any causal chat LM whose decoder layers live in a ModuleList called `layers`
(or `h`) works (Llama, Qwen2, Cohere2/tiny-aya, Mistral, Gemma...).
"""
from __future__ import annotations

import torch

DTYPES = {"fp16": torch.float16, "float16": torch.float16, "bf16": torch.bfloat16,
          "bfloat16": torch.bfloat16, "fp32": torch.float32, "float32": torch.float32}


def resolve_dtype(name: str, device: str = "cuda") -> torch.dtype:
    if name == "auto":
        if device == "cuda" and torch.cuda.is_available():
            # native bf16 needs sm80+ (A100/H100); T4 (sm75) only emulates it slowly -> fp16 there
            return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        return torch.float32
    return DTYPES[name]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id: str, dtype: str = "auto", quant: str = "none", device: str | None = None,
               token: str | None = None):
    """Return (model, tokenizer). quant: none | 4bit | 8bit (bitsandbytes, CUDA only)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    td = resolve_dtype(dtype, device)
    kw = dict(torch_dtype=td, trust_remote_code=False)
    if token:
        kw["token"] = token
    if quant in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quant == "4bit", load_in_8bit=quant == "8bit",
            bnb_4bit_compute_dtype=td, bnb_4bit_quant_type="nf4")
        kw["device_map"] = "auto"
    elif device == "cuda":
        kw["device_map"] = "auto" if torch.cuda.device_count() > 1 else {"": 0}
    tok = AutoTokenizer.from_pretrained(model_id, **({"token": token} if token else {}))
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model.to(device)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def encode(tok, texts, **kw):
    """tok(texts, **kw) without `token_type_ids`: some tokenizers (CohereLabs/tiny-aya-global, Cohere2) return them and
    generate() / forward() of decoder-only models reject or misuse them (c3-r1-s2: ValueError model_kwargs not used).
    Every encode for generation or a forward pass goes through here."""
    enc = tok(texts, **kw)
    if "token_type_ids" in enc:
        enc.pop("token_type_ids")
    return enc


def get_layers(model) -> torch.nn.ModuleList:
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers",
                 "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
        except AttributeError:
            continue
        if isinstance(obj, torch.nn.ModuleList):
            return obj
    raise RuntimeError("cannot locate decoder layers; extend model.get_layers")


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def chat_text(tok, prompt: str) -> str:
    """Chat template, user turn only (no system prompt: a target-language instruction is forbidden)."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, items: list, controller=None, max_new_tokens: int = 128,
             batch_size: int = 32, progress=None) -> list:
    """Greedy batched generation. items: dicts with 'prompt' (+ 'src','tgt' used by the controller).
    Returns decoded strings in input order. Items are grouped by controller.group_key and sorted
    by length so padding is small."""
    tok.padding_side = "left"
    dev = model_device(model)
    texts = [chat_text(tok, it["prompt"]) for it in items]
    lens = [len(t) for t in texts]
    groups: dict = {}
    for i, it in enumerate(items):
        key = controller.group_key(it) if controller is not None else None
        groups.setdefault(key, []).append(i)
    out = [""] * len(items)
    done = 0
    for key, idxs in groups.items():
        idxs.sort(key=lambda i: lens[i])
        for s in range(0, len(idxs), batch_size):
            b = idxs[s:s + batch_size]
            enc = encode(tok, [texts[i] for i in b], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(dev)
            if controller is not None:
                controller.set_batch([items[i] for i in b])
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for j, i in enumerate(b):
                out[i] = tok.decode(new[j], skip_special_tokens=True).strip()
            done += len(b)
            if progress:
                progress(done, len(items))
    return out
