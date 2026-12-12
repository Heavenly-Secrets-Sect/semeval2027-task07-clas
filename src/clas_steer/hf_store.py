"""Private Hugging Face model repo for final-fit artefacts (owner decision D2, 2026-12-12).

The token is passed in as a value (read once from the bot-injected HF_TOKEN before the environment is scrubbed);
it is never printed or written. The repo must be PRIVATE: an existing public repo is refused, nothing is uploaded.
"""
from __future__ import annotations

from pathlib import Path

REPO_ID = "kietnt0603/semeval2027-task07-clas-finalfit"


class StoreError(RuntimeError):
    pass


def api(token):
    from huggingface_hub import HfApi

    if not token:
        raise StoreError("no HF token: the manifest must pass secrets: [\"HF_TOKEN\"] (write scope)")
    return HfApi(token=token)


def ensure_private_repo(a, repo_id: str = REPO_ID) -> None:
    a.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    info = a.repo_info(repo_id, repo_type="model")
    if not getattr(info, "private", False):
        raise StoreError(f"{repo_id} exists and is PUBLIC: refusing to upload")


def upload_verified(a, files: dict, repo_id: str = REPO_ID, message: str = "ff-r1 upload") -> list:
    """files: {path_in_repo: local path}. Uploads each file, then checks every path is listed in the repo."""
    for dest, src in files.items():
        src = Path(src)
        if not src.is_file():
            raise StoreError(f"missing local file {src}")
        a.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=repo_id, repo_type="model",
                      commit_message=f"{message}: {dest}")
    listed = set(a.list_repo_files(repo_id, repo_type="model"))
    missing = sorted(set(files) - listed)
    if missing:
        raise StoreError(f"upload not visible in {repo_id}: {missing}")
    return sorted(files)
