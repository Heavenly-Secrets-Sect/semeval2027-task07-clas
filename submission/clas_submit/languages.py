"""Languages and track pairs of the CLaS shared task.

Copied from the organisers' repository d-gurgurov/CLaS-SemEval-2027 (clas/languages.py at commit 65a43da, MIT licence,
(c) 2026 Daniil Gurgurov) so that this package has no dependency on it. Only codes, English names and the pair lists
are kept; no target-language instruction text is used anywhere in this package.
"""
from __future__ import annotations

NAMES = {
    "ar": "Arabic", "cs": "Czech", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "fa": "Persian", "fr": "French", "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "mt": "Maltese",
    "no": "Norwegian", "ru": "Russian", "sw": "Swahili", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian",
    "vi": "Vietnamese", "zh": "Chinese",
}
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
LOW = ["cs", "el", "fa", "vi", "uk", "mt", "no", "sw", "th", "tr"]
TRACK_LANGS = HIGH + LOW            # the 20 languages every vectors file must cover (same order as the vectors)
T3_TARGETS = ["ja", "ru", "de"]
TRACKS = ["t1", "t2", "t3", "bonus"]


def pairs(track: str, t3_target: str = "ja") -> list:
    """(source, target) pairs of a track, exactly as the organisers' clas.languages.pairs."""
    track = track.lower()
    if track == "t1":
        return [(s, t) for s in HIGH for t in HIGH if s != t]
    if track == "t2":
        return [(s, t) for s in HIGH for t in LOW if s != t]
    if track == "t3":
        if t3_target not in T3_TARGETS:
            raise ValueError(f"T3 target must be one of {T3_TARGETS}, got {t3_target!r}")
        return [(s, t3_target) for s in TRACK_LANGS if s != t3_target]
    if track == "bonus":
        return [(s, t) for s in HIGH for t in HIGH]
    raise ValueError(f"unknown track: {track}")


def track_dir(track: str, t3_target: str | None = None) -> str:
    """Directory of a track run, as the organisers' run_baseline.py (t1, t2, t3/<target>, bonus)."""
    return f"t3/{t3_target}" if track == "t3" else track
