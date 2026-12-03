"""Gated-model access for C3: fail fast with a loud 'GATED ACCESS DENIED' banner, optional ungated fallback,
download to a local dir (so later loads need no token), then scrub the token from the environment.

Llama-3.1-8B-Instruct is manually gated by Meta; CohereLabs/tiny-aya-global is auto-gated (form). The bot
injects HF_TOKEN (manifest `secrets: ["HF_TOKEN"]`), but whether that account accepted the licences is
unconfirmed. The token is never printed; only "token present: yes/no".
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

TOKEN_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
# weights + tokenizer + templates only; skips Meta's original/*.pth and Mistral's duplicate consolidated.safetensors
ALLOW = ["*.json", "model*.safetensors", "*.model", "tokenizer*", "*.tiktoken", "*.jinja", "merges.txt", "vocab.txt"]
IGNORE = ["original/*", "consolidated*", "*.pth", "*.bin", "*.gguf", "*.png", "*.jpg", "signatures/*"]


class GatedAccessDenied(RuntimeError):
    pass


@dataclass
class Access:
    requested: str
    used: str
    path: str
    fallback: bool = False
    reason: str = ""
    attempts: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def is_access_error(e: BaseException) -> bool:
    name = type(e).__name__
    msg = str(e)
    return ("Gated" in name or "Unauthorized" in name or "RepositoryNotFound" in name
            or bool(re.search(r"\b(401|403)\b", msg)) or "gated" in msg.lower() or "restricted" in msg.lower())


def banner(lines, log=print):
    bar = "!" * 100
    log(bar)
    for ln in lines:
        log(f"!!! {ln}")
    log(bar)


def safe_dirname(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_id)


def _default_downloader(model_id: str, dest: Path, token):
    from huggingface_hub import hf_hub_download, snapshot_download
    hf_hub_download(model_id, "config.json", token=token)          # cheap probe first: fails in seconds if gated
    snapshot_download(model_id, local_dir=str(dest), allow_patterns=ALLOW, ignore_patterns=IGNORE, token=token)


def _default_validator(dest: Path):
    """Can the installed transformers build this model? Config + tokenizer + a meta-device init (no weights, seconds)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(str(dest))
    AutoTokenizer.from_pretrained(str(dest))
    try:
        from accelerate import init_empty_weights
        with init_empty_weights():
            AutoModelForCausalLM.from_config(cfg)
    except ImportError:
        with __import__("torch").device("meta"):
            AutoModelForCausalLM.from_config(cfg)


def mirror_allowed(env=None) -> bool:
    """Owner policy (2026-12-03): mirrors of gated models (e.g. unsloth/Llama-3.1-8B-Instruct) stay OFF unless
    ALLOW_LLAMA_MIRROR=1 is set explicitly (it is not set in kaggle-run.yml)."""
    env = os.environ if env is None else env
    return env.get("ALLOW_LLAMA_MIRROR") == "1"


def candidates(sess: dict, env=None) -> list:
    """Fallback chain of a session: `fallbacks` always; `mirror_fallbacks` only when mirror_allowed()."""
    out = list(sess.get("fallbacks") or [])
    if mirror_allowed(env):
        out = list(sess.get("mirror_fallbacks") or []) + out
    return out


def resolve_model(model_id: str, fallbacks, token, store: Path, log=print, downloader=None, validator=None,
                  skip=()) -> Access:
    """Return an Access with a local path. Local paths pass through. A gated/denied error prints the
    'GATED ACCESS DENIED' banner; a model the installed transformers cannot build ('unsupported') prints
    'MODEL UNSUPPORTED'; both move on to the next fallback. Nothing left -> GatedAccessDenied (exit 7).
    skip: model ids already found unusable (e.g. by the smoke gate's real load)."""
    if Path(model_id).exists():
        return Access(model_id, model_id, model_id)
    downloader = downloader or _default_downloader
    validator = validator or _default_validator
    store = Path(store)
    chain = [model_id] + list(fallbacks or [])
    attempts, reason = [], ""
    acc = None
    for i, mid in enumerate(chain):
        nxt = chain[i + 1] if i + 1 < len(chain) else None
        tail = f"trying fallback: {nxt}" if nxt else "no fallback left: this session cannot run the requested model"
        if mid in skip:
            attempts.append({"model": mid, "status": "skipped (failed earlier in this session)"})
            continue
        dest = store / safe_dirname(mid)
        cached = (dest / "config.json").exists() and any(dest.glob("*.safetensors"))
        if not cached:
            try:
                downloader(mid, dest, token)
            except Exception as e:  # noqa: BLE001
                if not is_access_error(e):
                    raise
                attempts.append({"model": mid, "status": f"denied: {type(e).__name__}"})
                reason = reason or f"denied: {type(e).__name__}"
                banner([f"GATED ACCESS DENIED: {mid}",
                        f"token present: {'yes' if token else 'no'}; error: {type(e).__name__}",
                        "the HF account behind HF_TOKEN must have accepted this model's licence on huggingface.co",
                        tail], log)
                continue
        try:
            validator(dest)
        except Exception as e:  # noqa: BLE001
            attempts.append({"model": mid, "status": f"unsupported: {type(e).__name__}"})
            reason = reason or f"unsupported: {type(e).__name__}"
            banner([f"MODEL UNSUPPORTED: {mid} cannot be built by the installed transformers",
                    f"error: {type(e).__name__}: {str(e)[:200]}", tail], log)
            continue
        attempts.append({"model": mid, "status": "cached" if cached else "ok"})
        acc = Access(model_id, mid, str(dest), fallback=i > 0, reason=reason, attempts=attempts)
        break
    if acc is None:
        raise GatedAccessDenied(f"GATED ACCESS DENIED (or unsupported) for {model_id} and every fallback "
                                f"{list(fallbacks or [])}; attempts: {attempts}")
    if acc.fallback:
        banner([f"FALLBACK IN USE: requested {model_id} -> running {acc.used} ({reason})",
                "every result of this session is labelled with the model actually used (model_used / fallback columns)"], log)
    return acc


def scrub_token():
    """Remove the HF token from this process's environment once the gated download is done."""
    for k in TOKEN_KEYS:
        os.environ.pop(k, None)


def write_access(path: Path, accs: dict):
    Path(path).write_text(json.dumps({k: v.to_dict() for k, v in accs.items()}, indent=1))
