"""Multilabel metrics. y is a 0/1 matrix [movies, genres]; p holds predicted probabilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """One probability threshold for all genres, picked on the DEV split to maximise micro-F1."""
    grid = np.round(np.arange(0.05, 0.951, 0.025), 3)
    scores = [f1_score(y, p >= t, average="micro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def per_genre_ap(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Average precision of each genre (area under its precision-recall curve). No threshold involved."""
    return np.array([average_precision_score(y[:, k], p[:, k]) if y[:, k].any() else np.nan for k in range(y.shape[1])])


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    ap = per_genre_ap(y, p)
    return {
        "threshold": float(threshold),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),      # every (movie, genre) decision counts equally
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),      # every genre counts equally
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "samples_f1": float(f1_score(y, pred, average="samples", zero_division=0)),  # every movie counts equally
        "macro_ap": float(np.nanmean(ap)),
        "per_genre_ap": [float(v) for v in ap],
        "per_genre_f1": [float(v) for v in f1_score(y, pred, average=None, zero_division=0)],
    }
