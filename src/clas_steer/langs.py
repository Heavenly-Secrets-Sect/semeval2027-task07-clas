"""Language registry for the CLaS task.

Vendored (names, FLORES codes, track lists) from the organizers' repo
d-gurgurov/CLaS-SemEval-2027 (MIT licence, (c) 2026 Daniil Gurgurov) so that this
repo works on Kaggle without the git-ignored data/task-repo copy.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Lang:
    code: str
    name: str
    flores: str


REGISTRY = {l.code: l for l in [
    Lang("ar", "Arabic", "arb_Arab"), Lang("cs", "Czech", "ces_Latn"),
    Lang("de", "German", "deu_Latn"), Lang("el", "Greek", "ell_Grek"),
    Lang("en", "English", "eng_Latn"), Lang("es", "Spanish", "spa_Latn"),
    Lang("fa", "Persian", "pes_Arab"), Lang("fr", "French", "fra_Latn"),
    Lang("hi", "Hindi", "hin_Deva"), Lang("it", "Italian", "ita_Latn"),
    Lang("ja", "Japanese", "jpn_Jpan"), Lang("ka", "Georgian", "kat_Geor"),
    Lang("ko", "Korean", "kor_Hang"), Lang("mt", "Maltese", "mlt_Latn"),
    Lang("no", "Norwegian", "nob_Latn"), Lang("ru", "Russian", "rus_Cyrl"),
    Lang("sk", "Slovak", "slk_Latn"), Lang("sw", "Swahili", "swh_Latn"),
    Lang("th", "Thai", "tha_Thai"), Lang("tr", "Turkish", "tur_Latn"),
    Lang("uk", "Ukrainian", "ukr_Cyrl"), Lang("vi", "Vietnamese", "vie_Latn"),
    Lang("zh", "Chinese", "zho_Hans"),
]}
ALL = list(REGISTRY)
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
LOW = ["cs", "el", "fa", "vi", "uk", "mt", "no", "sw", "th", "tr"]
T3_TARGETS = ["ja", "de", "ru"]

# FLORES labels the LID classifier may emit that we count as a registry language.
LID_ALIASES = {
    "zho_Hant": "zh", "yue_Hant": "zh", "cmn_Hans": "zh", "cmn_Hant": "zh",
    "fas_Arab": "fa", "arz_Arab": "ar", "ary_Arab": "ar", "acm_Arab": "ar",
    "apc_Arab": "ar", "ars_Arab": "ar", "aeb_Arab": "ar",
}


def get(code: str) -> Lang:
    return REGISTRY[code]


def flores_to_code() -> dict:
    return {**{l.flores: l.code for l in REGISTRY.values()}, **LID_ALIASES}


def pairs(track: str, t3_target: str = "ja") -> list:
    track = track.lower()
    if track == "t1":
        return [(s, t) for s in HIGH for t in HIGH if s != t]
    if track == "t2":
        return [(s, t) for s in HIGH for t in LOW if s != t]
    if track == "t3":
        return [(s, t3_target) for s in HIGH + LOW if s != t3_target]
    raise ValueError(track)
