"""Baseline: TF-IDF of the plot text + one logistic regression per genre."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from mm import metrics  # noqa: E402
from mm.data import Features, load_genres  # noqa: E402
from mm.train import save_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_path.ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--features", default=str(_path.ROOT / "features"))
    ap.add_argument("--out", default=str(_path.ROOT / "results" / "runs"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    train, dev, test = (Features(args.features, s) for s in ("train", "dev", "test"))
    start = time.time()

    tf = cfg["tfidf"]
    vec = TfidfVectorizer(lowercase=True, ngram_range=tuple(tf["ngram_range"]), sublinear_tf=tf["sublinear_tf"],
                          min_df=tf["min_df"], max_features=tf["max_features"])
    x_train = vec.fit_transform(train.plots)            # vocabulary and IDF weights from training plots only
    x_dev, x_test = vec.transform(dev.plots), vec.transform(test.plots)

    best, selection = None, []
    for c in cfg["logreg"]["C_grid"]:
        clf = OneVsRestClassifier(LogisticRegression(C=c, max_iter=cfg["logreg"]["max_iter"]), n_jobs=-1).fit(x_train, train.labels)
        ap_dev = float(np.nanmean(metrics.per_genre_ap(dev.labels, clf.predict_proba(x_dev))))
        selection.append({"C": c, "dev_macro_ap": ap_dev})
        print(f"  C={c:<4} dev macro-AP {ap_dev:.4f}", flush=True)
        if best is None or ap_dev > best[0]:
            best = (ap_dev, c, clf)
    dev_ap, c, clf = best
    threshold = metrics.choose_threshold(dev.labels, clf.predict_proba(x_dev))
    probs = {"full": clf.predict_proba(x_test)}
    test_metrics = metrics.evaluate(test.labels, probs["full"], threshold)
    result = {"model": cfg["name"], "modalities": ["text"], "seed": 0, "genres": load_genres(args.features),
              "dev_macro_ap": dev_ap, "conditions": {"full": test_metrics}, "test": test_metrics,
              "compute": {"device": "cpu", "train_seconds": round(time.time() - start, 1), "best_epoch": 0,
                          "parameters": int(x_train.shape[1] * train.labels.shape[1]), "selected_C": c,
                          "C_selection": selection, "tfidf_features": int(x_train.shape[1])}}
    save_run(Path(args.out) / cfg["name"] / "seed0", cfg, 0, result, probs)
    print(f"{cfg['name']}: micro-F1 {test_metrics['micro_f1']:.4f}  macro-F1 {test_metrics['macro_f1']:.4f}  macro-AP {test_metrics['macro_ap']:.4f}")


if __name__ == "__main__":
    main()
