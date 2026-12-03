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


def resolve_model(model_id: str, fallbacks, token, store: Path, log=print, downloader=None) -> Access:
    """Return an Access with a local path. Local paths pass through. On a gated/denied error the banner is
    printed and the fallbacks are tried in order; if none works -> GatedAccessDenied (stage exits non-zero)."""
    if Path(model_id).exists():
        return Access(model_id, model_id, model_id)
    downloader = downloader or _default_downloader
    store = Path(store)
    attempts, reason = [], ""
    for i, mid in enumerate([model_id] + list(fallbacks or [])):
        dest = store / safe_dirname(mid)
        if (dest / "config.json").exists() and any(dest.glob("*.safetensors")):
            attempts.append({"model": mid, "status": "cached"})
            acc = Access(model_id, mid, str(dest), fallback=i > 0, reason=reason, attempts=attempts)
            break
        try:
            downloader(mid, dest, token)
            attempts.append({"model": mid, "status": "ok"})
            acc = Access(model_id, mid, str(dest), fallback=i > 0, reason=reason, attempts=attempts)
            break
        except Exception as e:  # noqa: BLE001
            if not is_access_error(e):
                raise
            attempts.append({"model": mid, "status": f"denied: {type(e).__name__}"})
            reason = reason or f"{type(e).__name__}"
            banner([f"GATED ACCESS DENIED: {mid}",
                    f"token present: {'yes' if token else 'no'}; error: {type(e).__name__}",
                    "the HF account behind HF_TOKEN must have accepted this model's licence on huggingface.co",
                    ("trying fallback: " + str((list(fallbacks or []) + [None])[i])) if i < len(fallbacks or [])
                    else "no fallback left: this session cannot run the requested model"], log)
    else:
        raise GatedAccessDenied(f"GATED ACCESS DENIED for {model_id} and every fallback {list(fallbacks or [])}")
    if acc.fallback:
        banner([f"FALLBACK IN USE: requested {model_id} -> running {acc.used}",
                "every result of this session is labelled with the model actually used (access.json, summary)"], log)
    return acc


def scrub_token():
    """Remove the HF token from this process's environment once the gated download is done."""
    for k in TOKEN_KEYS:
        os.environ.pop(k, None)


def write_access(path: Path, accs: dict):
    Path(path).write_text(json.dumps({k: v.to_dict() for k, v in accs.items()}, indent=1))
