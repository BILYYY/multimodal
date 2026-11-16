"""Hand-checkable cases for the metric and label code.   python tests/test_metrics.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm import data, metrics  # noqa: E402


def test_f1_by_hand():
    y = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    p = np.array([[0.9, 0.2], [0.4, 0.8], [0.6, 0.7], [0.1, 0.1]])
    m = metrics.evaluate(y, p, 0.5)
    # genre 0: predictions 1,0,1,0 -> TP 1, FP 1, FN 1 -> F1 0.5 ; genre 1: 0,1,1,0 -> TP 2 -> F1 1.0
    assert np.allclose(m["per_genre_f1"], [0.5, 1.0])
    assert abs(m["macro_f1"] - 0.75) < 1e-9
    assert abs(m["micro_f1"] - 2 * 3 / (2 * 3 + 1 + 1)) < 1e-9      # TP 3, FP 1, FN 1


def test_perfect_ranking_gives_ap_one():
    y = np.array([[1], [1], [0], [0]], dtype=float)
    assert metrics.per_genre_ap(y, np.array([[0.9], [0.8], [0.3], [0.1]]))[0] == 1.0


def test_threshold_is_best_on_grid():
    rng = np.random.default_rng(0)
    y = (rng.random((200, 5)) < 0.3).astype(float)
    p = np.clip(0.5 * y + rng.random((200, 5)) * 0.6, 0, 1)
    t = metrics.choose_threshold(y, p)
    best = max(metrics.evaluate(y, p, g)["micro_f1"] for g in np.arange(0.05, 0.951, 0.025))
    assert abs(metrics.evaluate(y, p, t)["micro_f1"] - best) < 1e-9


def test_genre_rule_and_labels():
    movies = [{"genres": ["Drama", "Comedy"]}] * 3 + [{"genres": ["Drama"]}, {"genres": ["News"]}]
    genres = data.choose_genres(movies, min_count=2)
    assert genres == ["Drama", "Comedy"]                    # News (1 movie) is dropped, most frequent first
    y = data.label_matrix(movies, genres)
    assert y.tolist() == [[1, 1]] * 3 + [[1, 0], [0, 0]]


def test_longest_plot_is_used():
    assert data.plot_text({"plot": ["short", "a much longer plot"]}) == "a much longer plot"
    assert data.plot_text({}) == ""


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
