"""Threshold-free, threshold-dependent and calibration metrics for yes/no scores.

Scores are real-valued (higher = "yes"); labels are boolean (True = object present).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def _check(scores, labels):
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError("scores and labels must be 1-D arrays of equal length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    return scores, labels


def _average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    boundaries = np.flatnonzero(np.diff(sorted_values)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(values)]])
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + end + 1) / 2.0  # 1-based average rank
    return ranks


def auroc(scores, labels) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    scores, labels = _check(scores, labels)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    ranks = _average_ranks(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_summary(scores, labels, tau: float) -> dict:
    scores, labels = _check(scores, labels)
    pred = scores > tau
    tp, fp = int((pred & labels).sum()), int((pred & ~labels).sum())
    fn, tn = int((~pred & labels).sum()), int((~pred & ~labels).sum())
    n = len(labels)
    precision = 100.0 * tp / (tp + fp) if tp + fp else 0.0
    recall = 100.0 * tp / (tp + fn) if tp + fn else 0.0
    f1 = 100.0 * 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": 100.0 * (tp + tn) / n,
            "precision": precision, "recall": recall, "f1": f1, "yes_ratio": 100.0 * (tp + fp) / n}


def best_threshold(scores, labels) -> float:
    """Accuracy-maximising threshold over midpoints; ties -> threshold closest to 0."""
    scores, labels = _check(scores, labels)
    values = np.unique(scores)
    candidates = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2.0, [values[-1] + 1.0]])
    order = np.argsort(scores, kind="mergesort")
    s, y = scores[order], labels[order]
    # predicted yes = scores > tau. For each candidate count positives above and negatives at/below.
    idx = np.searchsorted(s, candidates, side="right")  # number of scores <= tau
    neg_cum = np.concatenate([[0], np.cumsum(~y)])
    pos_cum = np.concatenate([[0], np.cumsum(y)])
    correct = neg_cum[idx] + (pos_cum[-1] - pos_cum[idx])
    best = correct.max()
    tied = candidates[correct == best]
    return float(tied[np.argmin(np.abs(tied))])


def threshold_for_yes_ratio(scores, ratio: float) -> float:
    """Threshold giving yes-ratio as close as possible to ``ratio`` (a fraction in [0, 1])."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(scores)
    k = int(round(ratio * n))  # number of yes predictions wanted
    if k <= 0:
        return float(scores[-1] + 1.0)
    if k >= n:
        return float(scores[0] - 1.0)
    return float((scores[n - k - 1] + scores[n - k]) / 2.0)


def oracle_accuracy(scores, labels) -> float:
    return binary_summary(scores, labels, best_threshold(scores, labels))["accuracy"]


def platt_fit(scores, labels, iterations: int = 100) -> tuple[float, float]:
    """Logistic regression p = sigmoid(a*s + b) by Newton's method."""
    scores, labels = _check(scores, labels)
    y = labels.astype(np.float64)
    X = np.stack([scores, np.ones_like(scores)], axis=1)
    w = np.zeros(2)
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -500, 500)))
        grad = X.T @ (p - y)
        hess = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(w[0]), float(w[1])


def platt_apply(scores, ab) -> np.ndarray:
    a, b = ab
    return 1.0 / (1.0 + np.exp(-np.clip(a * np.asarray(scores, dtype=np.float64) + b, -500, 500)))


def ece(probs, labels, bins: int = 15) -> float:
    probs, labels = np.asarray(probs, dtype=np.float64), np.asarray(labels, dtype=bool)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return float(total)


def brier(probs, labels) -> float:
    return float(np.mean((np.asarray(probs, dtype=np.float64) - np.asarray(labels, dtype=np.float64)) ** 2))


def cluster_bootstrap(stat: Callable[[np.ndarray], float], groups, n: int = 2000, seed: int = 17,
                      max_redraws: int = 100) -> dict:
    """Percentile bootstrap resampling whole groups (e.g. images) with replacement.

    ``stat`` receives row indices. A resample on which ``stat`` raises
    ``ValueError`` (e.g. a single-class AUROC) is redrawn.
    """
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        for attempt in range(max_redraws):
            chosen = rng.integers(0, len(unique), len(unique))
            idx = np.concatenate([members[g] for g in chosen])
            try:
                values.append(float(stat(idx)))
                break
            except ValueError:
                if attempt == max_redraws - 1:
                    raise
    values = np.asarray(values)
    full = float(stat(np.arange(len(groups))))
    return {"estimate": full, "mean": float(values.mean()), "lo": float(np.percentile(values, 2.5)),
            "hi": float(np.percentile(values, 97.5)), "n": n}


def mcnemar(correct_a, correct_b) -> dict:
    """Exact two-sided McNemar test on paired correctness."""
    from math import comb
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    k, m = min(only_a, only_b), only_a + only_b
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)
    return {"a_only": only_a, "b_only": only_b, "p_value": p}
