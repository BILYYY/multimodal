"""Look at individual movies, so the numbers can be explained with examples.

    python scripts/error_analysis.py

Writes results/error_analysis.md and results/figures/poster_helped.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from mm.data import Features, load_genres, poster_path  # noqa: E402


def first(runs: Path, model: str):
    seeds = sorted((runs / model).glob("seed*/metrics.json"), key=lambda p: int(p.parent.name[4:]))
    if not seeds:
        return None
    return json.loads(seeds[0].read_text()), {k: v.astype(np.float32) for k, v in np.load(seeds[0].parent / "predictions.npz").items()}


def clip(text: str, n: int = 110) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def genre_names(row, genres):
    return ", ".join(g for g, v in zip(genres, row) if v) or "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(_path.ROOT / "results" / "runs"))
    ap.add_argument("--features", default=str(_path.ROOT / "features"))
    ap.add_argument("--data-dir", default=str(_path.ROOT / "data" / "mmimdb"))
    ap.add_argument("--out", default=str(_path.ROOT / "results"))
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    test, genres = Features(args.features, "test"), load_genres(args.features)
    info = json.loads((Path(args.features) / "genres.json").read_text())
    y = test.labels.astype(bool)
    got = {m: first(runs, m) for m in ("tfidf-lr", "text-only", "image-only", "fusion", "fusion-moddrop")}
    got = {m: g for m, g in got.items() if g is not None}
    lines = ["# Error analysis (test split, first seed of each model)", ""]

    lines += ["## Average precision per genre", "", "| Genre | Training movies | " + " | ".join(got) + " |",
              "|---|---|" + "---|" * len(got)]
    for k, g in enumerate(genres):
        lines.append(f"| {g} | {info['train_counts'][g]} | "
                     + " | ".join(f"{100 * m['test']['per_genre_ap'][k]:.1f}" for m, _ in got.values()) + " |")

    if "fusion" in got and "text-only" in got:
        p_text, p_fus = got["text-only"][1]["full"], got["fusion"][1]["full"]
        thr = got["fusion"][0]["test"]["threshold"]
        delta = p_fus - p_text

        def rows(mask, order):
            idx = np.argwhere(mask)
            idx = idx[np.argsort(order[mask])][: args.top]
            return [f"| {clip(test.titles[i], 40)} | {genres[k]} | {p_text[i, k]:.2f} | {p_fus[i, k]:.2f} | "
                    f"{genre_names(y[i], genres)} | {clip(test.plots[i])} |" for i, k in idx], idx

        head = ["| Movie | Genre | Text only | Fusion | True genres | Plot |", "|---|---|---|---|---|---|"]
        helped, helped_idx = rows(y, -delta)
        lines += ["", "## The poster helped: true genres whose probability rose most when the poster was added", ""] + head + helped
        hurt, _ = rows(~y, -delta)
        lines += ["", "## The poster misled: wrong genres whose probability rose most", ""] + head + hurt
        lost, _ = rows(y, delta)
        lines += ["", "## The poster hurt: true genres whose probability fell most", ""] + head + lost

        fp = np.argwhere(~y & (p_fus >= thr))
        fp = fp[np.argsort(-p_fus[~y & (p_fus >= thr)])][: args.top]
        lines += ["", "## Most confident wrong genres of the fusion model", "",
                  "Read these critically: some are arguably missing labels in the dataset, not model mistakes.", "",
                  "| Movie | Predicted (wrong) | Probability | True genres | Plot |", "|---|---|---|---|---|"]
        lines += [f"| {clip(test.titles[i], 40)} | {genres[k]} | {p_fus[i, k]:.2f} | {genre_names(y[i], genres)} | {clip(test.plots[i])} |"
                  for i, k in fp]

        n_true, n_pred = y.sum(1), (p_fus >= thr).sum(1)
        lines += ["", "## Does the number of genres matter?", "", "| True genres per movie | Movies | Genres predicted (mean) | Movies with no genre predicted |",
                  "|---|---|---|---|"]
        for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 99)):
            mask = (n_true >= lo) & (n_true <= hi)
            if mask.any():
                lines.append(f"| {lo if hi < 99 else '4+'} | {int(mask.sum())} | {n_pred[mask].mean():.2f} | {100 * (n_pred[mask] == 0).mean():.1f}% |")

        figs = out / "figures"
        figs.mkdir(parents=True, exist_ok=True)
        shown = [(i, k) for i, k in helped_idx if poster_path(args.data_dir, test.ids[i]).exists()][:8]
        if shown:
            fig, axes = plt.subplots(2, 4, figsize=(10, 7.6))
            for ax in axes.flat:
                ax.axis("off")
            for ax, (i, k) in zip(axes.flat, shown):
                ax.imshow(plt.imread(poster_path(args.data_dir, test.ids[i]), format="jpeg"))
                ax.set_title(f"{clip(test.titles[i], 26)}\n{genres[k]}: {p_text[i, k]:.2f} → {p_fus[i, k]:.2f}", fontsize=8, loc="left")
            fig.suptitle("Posters that raised the probability of a true genre the most (text only → fusion)", fontsize=10, x=0.02, ha="left")
            fig.tight_layout()
            fig.savefig(figs / "poster_helped.png", dpi=160, bbox_inches="tight")
            plt.close(fig)

    for m in ("fusion", "fusion-moddrop"):
        if m in got and "text_missing" in got[m][0]["conditions"]:
            c = got[m][0]["conditions"]
            full, no_plot, no_poster = (np.array(c[k]["per_genre_ap"]) for k in ("full", "text_missing", "image_missing"))
            lines += ["", f"## {m}: average precision per genre when an input is missing", "",
                      "| Genre | Both inputs | Plot missing | Poster missing |", "|---|---|---|---|"]
            lines += [f"| {genres[k]} | {100 * full[k]:.1f} | {100 * no_plot[k]:.1f} | {100 * no_poster[k]:.1f} |"
                      for k in np.argsort(no_plot - full)]
    out.mkdir(parents=True, exist_ok=True)
    (out / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'error_analysis.md'}")


if __name__ == "__main__":
    main()
