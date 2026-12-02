"""Language compliance exactly as the organizers' evaluate.py (LFS): fastText lid218
(facebook/fasttext-language-identification, NLLB LID), a hit needs P >= 0.9, with a script-based
fallback for pure CJK text (zh/ja/ko). Anything else counts as 'unk' (a miss)."""
from __future__ import annotations

from . import langs as L


def load_lid(repo: str = "facebook/fasttext-language-identification"):
    import fasttext
    from huggingface_hub import hf_hub_download
    try:  # silence the harmless load_model warning
        fasttext.FastText.eprint = lambda *a, **k: None
    except Exception:  # noqa: BLE001
        pass
    return fasttext.load_model(hf_hub_download(repo, "model.bin"))


def _ft_predict(lid, text: str):
    try:
        labels, probs = lid.predict(text, k=1)
        return labels[0], float(probs[0])
    except ValueError:  # numpy>=2 vs old fasttext wheels: use the raw binding
        res = lid.f.predict(text + "\n", 1, 0.0, "strict")
        return res[0][1], float(res[0][0])


def script_lang(text: str, min_ratio: float = 0.9):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    han = sum("一" <= c <= "鿿" or "㐀" <= c <= "䶿" for c in letters)
    kana = sum("぀" <= c <= "ヿ" for c in letters)
    hangul = sum("가" <= c <= "힯" or "ᄀ" <= c <= "ᇿ" or "㄰" <= c <= "㆏" for c in letters)
    n = len(letters)
    if hangul / n >= min_ratio:
        return "ko"
    if (han + kana) / n >= min_ratio:
        return "ja" if kana else "zh"
    return None


def predict_lang(lid, text: str, mapping: dict | None = None, min_confidence: float = 0.9) -> str:
    mapping = mapping or L.flores_to_code()
    text = " ".join(text.split())
    if not text:
        return "unk"
    label, prob = _ft_predict(lid, text)
    if prob < min_confidence:
        return script_lang(text) or "unk"
    label = label.replace("__label__", "")
    return mapping.get(label, label)
