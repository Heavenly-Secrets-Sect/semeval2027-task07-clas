"""Aggregation, bootstrap CIs over questions and pairwise-agreement ranking of configs.

Organizers' aggregation (evaluate.py::report): LSS = harmonic(mean LFS, mean OR, mean LQ) where OR and
LQ are the 0/1/2 judge scores divided by 2 and means run over all items (pairs equally weighted).
"""
from __future__ import annotations

import numpy as np


def harmonic(*xs) -> float:
    return 0.0 if min(xs) <= 0 else len(xs) / sum(1.0 / x for x in xs)


def lss_from_arrays(lfs: np.ndarray, orr: np.ndarray, lq: np.ndarray) -> float:
    return harmonic(float(lfs.mean()), float(orr.mean()), float(lq.mean()))


def bootstrap_lss(lfs, orr, lq, idx):
    """Arrays are [P, Q] (pairs x questions, values in [0,1]); idx [B, Q] resampled question ids.
    Returns (lss [B], lfs_mean [B], or_mean [B], lq_mean [B]) with the SAME resamples for every config."""
    m = [a[:, idx].mean(axis=(0, 2)) for a in (lfs, orr, lq)]  # [P,B,Q] -> [B]
    h = np.where(np.minimum(np.minimum(m[0], m[1]), m[2]) <= 0, 0.0,
                 3.0 / (1.0 / np.maximum(m[0], 1e-12) + 1.0 / np.maximum(m[1], 1e-12) + 1.0 / np.maximum(m[2], 1e-12)))
    return h, m[0], m[1], m[2]


def ci(x: np.ndarray, level: float = 0.95):
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def make_resamples(n_q: int, B: int = 1000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_q, size=(B, n_q))


def pairwise_win_matrix(scores: np.ndarray) -> np.ndarray:
    """scores [C, B] bootstrap scores -> P[a,b] = P(score_a > score_b) (ties count 1/2)."""
    C = scores.shape[0]
    P = np.zeros((C, C))
    for a in range(C):
        for b in range(C):
            if a != b:
                P[a, b] = (scores[a] > scores[b]).mean() + 0.5 * (scores[a] == scores[b]).mean()
    return P


def rank_configs(names, scores: np.ndarray, sig: float = 0.95):
    """Rank by mean pairwise win probability (Borda over bootstrap). Returns list of dicts sorted best
    first with: mean_win, n_sig_better_than (configs it beats with P>=sig), n_sig_worse_than."""
    P = pairwise_win_matrix(scores)
    C = len(names)
    out = []
    for a in range(C):
        others = [b for b in range(C) if b != a]
        out.append({"config": names[a], "mean_win": float(P[a, others].mean()) if others else 0.5,
                    "n_beats": int(sum(P[a, b] >= sig for b in others)),
                    "n_beaten_by": int(sum(P[b, a] >= sig for b in others))})
    return sorted(out, key=lambda r: -r["mean_win"])


def pairwise_agreement(x, y) -> float:
    """Fraction of config pairs ordered the same way by two score lists (ties skipped)."""
    n, agree, tot = len(x), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 or dy == 0:
                continue
            tot += 1
            agree += (dx > 0) == (dy > 0)
    return agree / tot if tot else float("nan")


# ---- C3: items need not form a full pairs x questions grid (report pairs get different question ids) ----
def question_counts(n_universe: int, B: int = 1000, seed: int = 0) -> np.ndarray:
    """[B, n_universe] multiplicities of each question id in B bootstrap resamples (resample unit =
    question id; all pairs of one question move together). Same counts for every arm -> paired deltas."""
    idx = np.random.default_rng(seed).integers(0, n_universe, size=(B, n_universe))
    out = np.zeros((B, n_universe))
    for b in range(B):
        out[b] = np.bincount(idx[b], minlength=n_universe)
    return out


def bootstrap_items(lfs, orr, lq, qpos, counts):
    """lfs/orr/lq: [N] item scores in [0,1]; qpos: [N] index of each item's question in the universe.
    Returns (lss [B], m_lfs [B], m_or [B], m_lq [B]): item means weighted by question multiplicity, then the
    organizers' harmonic mean of the three means."""
    W = counts[:, np.asarray(qpos)]                       # [B, N]
    den = np.maximum(W.sum(1), 1e-12)
    m = [(W @ np.asarray(a, dtype=float)) / den for a in (lfs, orr, lq)]
    lo = np.minimum(np.minimum(m[0], m[1]), m[2])
    h = np.where(lo <= 0, 0.0, 3.0 / (1 / np.maximum(m[0], 1e-12) + 1 / np.maximum(m[1], 1e-12) + 1 / np.maximum(m[2], 1e-12)))
    return h, m[0], m[1], m[2]


def kendall_tau(x, y) -> float:
    """tau-a over pairs without ties in either list (= 2 * pairwise agreement - 1)."""
    a = pairwise_agreement(list(x), list(y))
    return float("nan") if a != a else 2 * a - 1


def weighted_kappa(a, b, k: int = 3) -> float:
    """Quadratic-weighted Cohen's kappa for integer ratings 0..k-1 (judge vs judge, item level)."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if len(a) == 0:
        return float("nan")
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (w * E).sum()
    return float("nan") if den == 0 else float(1 - (w * O).sum() / den)
