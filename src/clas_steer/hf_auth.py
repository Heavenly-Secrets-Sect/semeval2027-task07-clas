"""Hugging Face access: token discovery (never printed) and a pre-GPU gating check."""
from __future__ import annotations

import os
from pathlib import Path


def get_token():
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    try:  # Kaggle: Add-ons > Secrets, label HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # noqa: BLE001
        return None


class GatedModelError(RuntimeError):
    pass


def preflight_model(model_id: str, token=None) -> str:
    """Fail fast (before loading anything on the GPU) if the model cannot be read.
    Local directories (e.g. a Kaggle Models input under /kaggle/input) pass without network."""
    if Path(model_id).exists():
        return "local"
    from huggingface_hub import hf_hub_download
    try:
        hf_hub_download(model_id, "config.json", token=token)
        return "ok"
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        if "Gated" in name or "401" in str(e) or "403" in str(e) or "Unauthorized" in name:
            raise GatedModelError(
                f"{model_id} is gated on Hugging Face and no valid token/access: set a Kaggle secret "
                f"HF_TOKEN (account must have accepted the licence) or attach the weights as a Kaggle "
                f"Models input and set model to its /kaggle/input/... path. ({name})") from e
        raise
