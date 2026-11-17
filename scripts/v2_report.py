"""Figures, error analysis and poster check for version 2. Run after scripts/v2.py:
    python scripts/v2_report.py
Writes results_v2/figures/*.png, results_v2/error_analysis.md, results_v2/poster_check/best and /worst."""
import argparse, json, shutil, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mm import data

BLUE, ORANGE, AQUA, MUTED, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#0b0b0b", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
PCT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}")


def clip(t, n=100):
    return t if len(t) <= n else t[:n - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "mmimdb"))
    ap.add_argument("--features", default=str(ROOT / "features_v2"))
    ap.add_argument("--out", default=str(ROOT / "results_v2"))
    ap.add_argument("--v1", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    out, fdir = Path(args.out), Path(args.features)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    saved = json.loads((out / "results.json").read_text())
    genres, res = saved["genres"], saved["results"]
    mean = lambda n, k, c="full": float(np.mean([r[c][k] for r in res[n] if c in r]))
    std = lambda n, k, c="full": float(np.std([r[c][k] for r in res[n] if c in r], ddof=1)) if len(res[n]) > 1 else 0.0
    gap = {n: 100 * np.mean([r["full"]["genre_ap"] for r in res[n]], axis=0) for n in res}

    # Figure 1: macro-AP of every model, with version 1 next to it where the same model exists
    v1 = {}
    for p in Path(args.v1).glob("*/seed*/metrics.json"):
        m = json.loads(p.read_text())
        v1.setdefault(m["model"], []).append(m["test"]["macro_ap"])
    names = list(res)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, n in enumerate(names):
        if n in v1:
            ax.bar(i - 0.2, np.mean(v1[n]), 0.38, color=BLUE, label="Version 1" if i == 0 else None)
            ax.annotate(f"{100 * np.mean(v1[n]):.1f}", (i - 0.2, np.mean(v1[n])), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        x = i + 0.2 if n in v1 else i
        ax.bar(x, mean(n, "macro_ap"), 0.38, color=ORANGE, label="Version 2" if i == 0 else None,
               yerr=std(n, "macro_ap") or None, error_kw={"lw": 1, "capsize": 2})
        ax.annotate(f"{100 * mean(n, 'macro_ap'):.1f}", (x, mean(n, "macro_ap") + std(n, "macro_ap")), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(names)), [n.replace("-", "\n") for n in names])
    ax.set_ylabel("macro average precision (%, test)")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    fig.savefig(figs / "models_v1_vs_v2.png"); plt.close(fig)

    # Figure 2: per genre, plot only vs poster only vs both
    order = np.argsort(gap["fusion"])
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(genres) + 1))
    for k, g in enumerate(order):
        ax.plot([min(gap["text-only"][g], gap["image-only"][g]), gap["fusion"][g]], [k, k], color=GRID, lw=2, zorder=1)
    for n, c, lab in (("text-only", BLUE, "Plot only"), ("image-only", ORANGE, "Poster only"), ("fusion", AQUA, "Both")):
        ax.scatter(gap[n][order], range(len(genres)), s=36, color=c, label=lab, zorder=2, edgecolors="white", linewidths=0.8)
    ax.set_yticks(range(len(genres)), [genres[g] for g in order])
    ax.set_xlabel("average precision (test, mean over seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.savefig(figs / "per_genre_inputs.png"); plt.close(fig)

    # Figure 3: what the release year adds to the plot, per genre
    gain = gap["text-year"] - gap["text-only"]
    order = np.argsort(gain)
    fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(genres) + 1.2))
    ax.barh(range(len(genres)), gain[order], color=[BLUE if v >= 0 else ORANGE for v in gain[order]], height=0.7)
    for k, v in enumerate(gain[order]):
        ax.annotate(f"{v:+.1f}", (v, k), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(genres)), [genres[g] for g in order])
    ax.set_xlabel("change in average precision when the release year is added to the plot (points)")
    ax.grid(axis="y", visible=False); ax.margins(x=0.12)
    fig.savefig(figs / "year_effect_per_genre.png"); plt.close(fig)

    # Figure 4: one input missing at test time (single-input models shown as reference lines, named in the legend)
    multi = [n for n in res if "image_missing" in res[n][0] and "text_missing" in res[n][0]]
    fig, ax = plt.subplots(figsize=(1.7 * len(multi) + 1.5, 3.8))
    for j, (c, lab, col) in enumerate((("full", "All inputs", BLUE), ("image_missing", "Poster missing", ORANGE), ("text_missing", "Plot missing", AQUA))):
        for i, n in enumerate(multi):
            x = i + (j - 1) * 0.27
            ax.bar(x, mean(n, "macro_ap", c), 0.25, color=col, label=lab if i == 0 else None)
            ax.annotate(f"{100 * mean(n, 'macro_ap', c):.1f}", (x, mean(n, "macro_ap", c)), xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=8, zorder=5, bbox={"fc": "white", "ec": "none", "pad": 0.6})
    ax.axhline(mean("text-only", "macro_ap"), color=INK, lw=1, ls="--", label=f"Plot-only model ({100 * mean('text-only', 'macro_ap'):.1f})")
    ax.axhline(mean("image-only", "macro_ap"), color=INK, lw=1, ls=":", label=f"Poster-only model ({100 * mean('image-only', 'macro_ap'):.1f})")
    ax.set_xticks(range(len(multi)), [n.replace("-", "\n") for n in multi])
    ax.set_xlim(-0.5, len(multi) - 0.5); ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("macro average precision (%, test)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.savefig(figs / "missing_input.png"); plt.close(fig)

    # Figure 5: how many training movies each genre has
    ytr = np.load(fdir / "train_labels.npy")
    counts = ytr.sum(0)
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(genres) + 1.2))
    ax.barh(range(len(genres)), counts[order], color=BLUE, height=0.7)
    for k, v in enumerate(counts[order]):
        ax.annotate(f"{int(v)}  ({100 * v / len(ytr):.0f}%)", (v, k), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(genres)), [genres[g] for g in order])
    ax.set_xlabel(f"training movies with this genre (of {len(ytr)}; a movie can have several)")
    ax.grid(axis="y", visible=False); ax.margins(x=0.18)
    fig.savefig(figs / "genre_distribution.png"); plt.close(fig)

    # Error analysis on the first seed: plot-only model against fusion
    meta = json.loads((fdir / "test_meta.json").read_text())
    y = np.load(fdir / "test_labels.npy").astype(bool)
    P = lambda n: np.load(out / "runs" / n / "test_probs.npy").astype(float)
    t, f = P("text-only"), P("fusion")
    delta = f - t
    true_names = lambda i: ", ".join(g for g, v in zip(genres, y[i]) if v) or "-"
    head = ["| Movie | Genre | Plot only | Fusion | True genres | Plot |", "|---|---|---|---|---|---|"]

    def table(mask, key):
        idx = np.argwhere(mask)
        idx = idx[np.argsort(key[mask])][:args.top]
        return [f"| {clip(meta['titles'][i], 40)} | {genres[k]} | {t[i, k]:.2f} | {f[i, k]:.2f} | {true_names(i)} | {clip(meta['plots'][i])} |" for i, k in idx]

    md = ["# Version 2 error analysis (test split, first seed)", "",
          "Counts below use a probability of 0.5 as the decision line for both models.", ""]
    fixed, broke = ((t >= 0.5) != y) & ((f >= 0.5) == y), ((t >= 0.5) == y) & ((f >= 0.5) != y)
    md += [f"Genre decisions the poster fixed: {int(fixed.sum())}. Broke: {int(broke.sum())}. Wrong with and without it: {int((((t >= 0.5) != y) & ((f >= 0.5) != y)).sum())}.", "",
           "| Genre | Fixed | Broke | Net |", "|---|---|---|---|"]
    md += [f"| {genres[k]} | {int(fixed[:, k].sum())} | {int(broke[:, k].sum())} | {int(fixed[:, k].sum() - broke[:, k].sum()):+d} |" for k in np.argsort(-(fixed.sum(0) - broke.sum(0)))]
    md += ["", "## The poster helped: true genres whose probability rose most", ""] + head + table(y, -delta)
    md += ["", "## The poster misled: wrong genres whose probability rose most", ""] + head + table(~y, -delta)
    md += ["", "## The poster hurt: true genres whose probability fell most", ""] + head + table(y, delta)
    md += ["", "## Most confident wrong genres of the fusion model (some may be missing labels)", ""] + head + table(~y, -f)
    (out / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Poster check: the 40 test posters that helped most and the 40 that hurt most
    help_score = np.where(y, delta, -delta).clip(0).sum(1)
    harm_score = np.where(y, -delta, delta).clip(0).sum(1)
    for name, sc in (("best", help_score), ("worst", harm_score)):
        folder = out / "poster_check" / name
        folder.mkdir(parents=True, exist_ok=True)
        rows = ["rank,id,title,score,true_genres"]
        for r, i in enumerate(np.argsort(-sc)[:40], 1):
            src = data.poster_path(args.data_dir, meta["ids"][i])
            if src.exists():
                shutil.copy(src, folder / f"{r:02d}_{meta['ids'][i]}.jpeg")
            rows.append(f'{r},{meta["ids"][i]},"{meta["titles"][i]}",{sc[i]:.2f},"{true_names(i)}"')
        (folder / "list.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Figure 6: four posters that helped most and four that hurt most, with the genre that moved most
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 8.6))
    for row, (sc, sign, label) in enumerate(((help_score, 1, "helped"), (harm_score, -1, "hurt"))):
        for ax, i in zip(axes[row], np.argsort(-sc)[:4]):
            ax.axis("off")
            k = int(np.argmax(np.where(y[i], delta[i], -delta[i]) * sign))      # genre pushed most in that direction
            src = data.poster_path(args.data_dir, meta["ids"][i])
            if src.exists():
                ax.imshow(plt.imread(src, format="jpeg"))
            ax.set_title(f"Poster {label}: {clip(meta['titles'][i], 24)}\n{genres[k]} ({'true' if y[i, k] else 'not true'}): {t[i, k]:.2f} → {f[i, k]:.2f}", fontsize=8, loc="left")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(figs / "poster_examples.png", dpi=160); plt.close(fig)
    print(f"figures: {figs}\nerror analysis: {out / 'error_analysis.md'}\nposters: {out / 'poster_check'} (best and worst)")


if __name__ == "__main__":
    main()