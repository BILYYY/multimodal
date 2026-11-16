"""MM-IMDb (Arevalo et al., 2017): reading the raw files and the prepared feature arrays.

Raw layout (after extracting mmimdb.tar.gz into data/):
    data/mmimdb/split.json            {"train": [...], "dev": [...], "test": [...]}  official split, used unchanged
    data/mmimdb/dataset/<id>.json     movie metadata ("genres", "plot", "title", ...)
    data/mmimdb/dataset/<id>.jpeg     movie poster

scripts/extract_features.py turns this into arrays in features/ (one row per movie, same order
as the official id lists), and everything else reads only those arrays.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = ("train", "dev", "test")


def load_split(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "split.json").read_text(encoding="utf-8"))


def load_movie(data_dir: str | Path, movie_id: str) -> dict:
    return json.loads((Path(data_dir) / "dataset" / f"{movie_id}.json").read_text(encoding="utf-8"))


def poster_path(data_dir: str | Path, movie_id: str) -> Path:
    return Path(data_dir) / "dataset" / f"{movie_id}.jpeg"


def plot_text(movie: dict) -> str:
    """A movie can have several plot summaries; the longest one is used (as in the dataset paper)."""
    plots = movie.get("plot") or []
    if isinstance(plots, str):
        plots = [plots]
    return max(plots, key=len).strip() if plots else ""


def choose_genres(train_movies: list, min_count: int = 100) -> list:
    """Genres with at least ``min_count`` TRAINING movies, most frequent first.

    The rule only looks at the training split. It removes genres that are too rare to learn
    or to evaluate (for example a genre with two training movies).
    """
    counts = Counter(g for m in train_movies for g in set(m.get("genres") or []))
    return [g for g, c in counts.most_common() if c >= min_count]


def label_matrix(movies: list, genres: list) -> np.ndarray:
    index = {g: i for i, g in enumerate(genres)}
    y = np.zeros((len(movies), len(genres)), dtype=np.float32)
    for row, m in enumerate(movies):
        for g in set(m.get("genres") or []):
            if g in index:
                y[row, index[g]] = 1.0
    return y


class Features:
    """The prepared arrays of one split."""

    def __init__(self, features_dir: str | Path, split: str):
        d = Path(features_dir)
        if not (d / f"{split}_labels.npy").exists():
            raise FileNotFoundError(f"{d} has no features for '{split}'. Run: python scripts/extract_features.py")
        self.labels = np.load(d / f"{split}_labels.npy")
        self.text = np.load(d / f"{split}_text.npy")
        self.image = np.load(d / f"{split}_image.npy")
        meta = json.loads((d / f"{split}_meta.json").read_text(encoding="utf-8"))
        self.ids, self.titles, self.plots = meta["ids"], meta["titles"], meta["plots"]

    def __len__(self) -> int:
        return len(self.ids)


def load_genres(features_dir: str | Path) -> list:
    return json.loads((Path(features_dir) / "genres.json").read_text())["genres"]


def standardise(train_array: np.ndarray):
    """Return a function that standardises features with the TRAINING mean and standard deviation.

    Two guards against features that barely vary in training: a near-zero standard deviation is
    replaced by 1, and standardised values are clipped to [-10, 10]. Without them a tiny
    difference in another split would become an enormous input and saturate the network.
    """
    mean, std = train_array.mean(0), train_array.std(0)
    std = np.where(std < 1e-4, 1.0, std)
    return lambda x: np.clip((x - mean) / std, -10.0, 10.0).astype(np.float32)
