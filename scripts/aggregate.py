"""Collect every finished run into tables and figures.   python scripts/aggregate.py"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402

# Display name and fixed colour per model (first slots of a colour-blind-checked palette).
MODELS = {"tfidf-lr": ("TF-IDF + LR (plot)", "#2a78d6"), "text-only": ("Text only", "#eb6834"),
          "image-only": ("Image only", "#1baf7a"), "fusion": ("Fusion", "#eda100"),
          "fusion-moddrop": ("Fusion + modality dropout", "#e87ba4")}
COND = {"full": "Both inputs", "image_missing": "Poster missing", "text_missing": "Plot missing"}
KEYS = [("micro_f1", "Micro-F1"), ("macro_f1", "Macro-F1"), ("samples_f1", "Samples-F1"), ("macro_ap", "Macro-AP")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white"})


def name(m):
    return MODELS.get(m, (m, MUTED))[0]


def colour(m):
    return MODELS.get(m, (m, MUTED))[1]


def load(runs: Path) -> dict:
    """model -> list of metrics dicts (one per seed), in display order."""
    found = {}
    for path in sorted(runs.glob("*/seed*/metrics.json")):
        m = json.loads(path.read_text())
        m["dir"] = path.parent
        found.setdefault(m["model"], []).append(m)
    return {m: found[m] for m in list(MODELS) + sorted(set(found) - set(MODELS)) if m in found}


def stat(values, latex=False) -> str:
    v = 100 * np.asarray(values, dtype=float)
    if len(v) == 1:
        return f"{v[0]:.1f}"
    return f"{v.mean():.1f} {'$\\pm$' if latex else '±'} {v.std(ddof=1):.1f}"


def vals(runs, key, cond="full"):
    return [r["conditions"][cond][key] for r in runs if cond in r["conditions"]]


def tables(models: dict, out: Path) -> None:
    (out / "tables").mkdir(parents=True, exist_ok=True)
    with open(out / "per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "condition", "threshold"] + [k for k, _ in KEYS] + ["train_seconds"])
        for m, runs in models.items():
            for r in runs:
                for c, v in r["conditions"].items():
                    w.writerow([m, r["seed"], c, v["threshold"]] + [v[k] for k, _ in KEYS] + [r["compute"]["train_seconds"]])
    md = ["# Test results (percent, mean ± standard deviation over seeds)", "",
          "One threshold per model, chosen on the dev split. Macro-AP needs no threshold.", "",
          "## Investigation 1: which inputs help?", "",
          "| Model | Seeds | " + " | ".join(t for _, t in KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    for m, runs in models.items():
        md.append(f"| {name(m)} | {len(runs)} | " + " | ".join(stat(vals(runs, k)) for k, _ in KEYS) + " |")
    two = {m: r for m, r in models.items() if "text_missing" in r[0]["conditions"]}
    if two:
        md += ["", "## Investigation 2: what happens when one input is missing at test time?", "",
               "| Model | Metric | " + " | ".join(COND.values()) + " |", "|---|---|---|---|---|"]
        for m, runs in two.items():
            for k, t in (("micro_f1", "Micro-F1"), ("macro_ap", "Macro-AP")):
                md.append(f"| {name(m)} | {t} | " + " | ".join(stat(vals(runs, k, c)) for c in COND) + " |")
        md += ["", "Reference points: " + "; ".join(
            f"{name(m)} macro-AP {stat(vals(models[m], 'macro_ap'))}" for m in ("text-only", "image-only") if m in models) + "."]
    md += ["", "## Computing resources", "", "| Model | Device | Trainable parameters | Train time per seed (s) |", "|---|---|---|---|"]
    for m, runs in models.items():
        c = runs[0]["compute"]
        md.append(f"| {name(m)} | {c['device']} | {c['parameters']:,} | {np.mean([r['compute']['train_seconds'] for r in runs]):.0f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")

    def tex(file, header, body):
        lines = [r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
        lines += [" & ".join(row) + r" \\" for row in body] + [r"\bottomrule", r"\end{tabular}"]
        (out / "tables" / file).write_text("\n".join(lines) + "\n")

    tex("investigation1_models.tex", ["Model"] + [t for _, t in KEYS],
        [[name(m)] + [stat(vals(r, k), True) for k, _ in KEYS] for m, r in models.items()])
    if two:
        tex("investigation2_missing.tex", ["Model (macro-AP)"] + list(COND.values()),
            [[name(m)] + [stat(vals(r, "macro_ap", c), True) for c in COND] for m, r in two.items()])


def pct(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}"))


def fig_models(models, out):
    fig, axes = plt.subplots(1, len(KEYS), figsize=(11.5, 3.0))
    for ax, (key, title) in zip(axes, KEYS):
        for i, (m, runs) in enumerate(models.items()):
            v = np.array(vals(runs, key))
            ax.scatter(np.full(len(v), i), v, s=14, color=colour(m), alpha=0.35, linewidths=0, zorder=2)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=7, color=colour(m), mec="white",
                        mew=1.5, capsize=3, lw=1.5, zorder=3, label=name(m))
            ax.annotate(f"{100 * v.mean():.1f}", (i, v.mean()), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(models) - 0.2)
        ax.margins(y=0.2)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.1f}"))
    axes[0].set_ylabel("percent (test)")
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(l))
    fig.savefig(out / "investigation1_models.png")
    plt.close(fig)


def mean_genre_ap(runs, cond="full"):
    return np.nanmean([r["conditions"][cond]["per_genre_ap"] for r in runs], axis=0)


def fig_genres(models, out):
    """Per genre: AP of the fusion model minus AP of the text-only model (positive = the poster helped)."""
    if "fusion" not in models or "text-only" not in models:
        return
    genres = models["fusion"][0]["genres"]
    gain = mean_genre_ap(models["fusion"]) - mean_genre_ap(models["text-only"])
    order = np.argsort(gain)
    fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(genres) + 1.2))
    ax.barh(range(len(genres)), gain[order], color=["#2a78d6" if g >= 0 else "#eb6834" for g in gain[order]], height=0.7)
    for y, g in enumerate(gain[order]):
        ax.annotate(f"{100 * g:+.1f}", (g, y), xytext=(4 if g >= 0 else -4, 0), textcoords="offset points",
                    va="center", ha="left" if g >= 0 else "right", fontsize=8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(genres)), [genres[k] for k in order])
    ax.set_xlabel("change in average precision when the poster is added (points)")
    ax.set_title("Fusion minus text only, per genre")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    pct(ax, "x")
    fig.savefig(out / "investigation1_per_genre.png")
    plt.close(fig)


def fig_missing(models, out):
    two = {m: r for m, r in models.items() if "text_missing" in r[0]["conditions"]}
    if not two:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    width = 0.8 / len(two)
    for j, (m, runs) in enumerate(two.items()):
        for i, cond in enumerate(COND):
            v = np.array(vals(runs, "macro_ap", cond))
            x = i + (j - (len(two) - 1) / 2) * width
            err = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            ax.bar(x, v.mean(), width * 0.92, color=colour(m), label=name(m) if i == 0 else None,
                   yerr=err or None, error_kw={"lw": 1, "ecolor": INK, "capsize": 2})
            ax.annotate(f"{100 * v.mean():.1f}", (x, v.mean() + err), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for m, style in (("text-only", "--"), ("image-only", ":")):
        if m in models:
            ref = np.mean(vals(models[m], "macro_ap"))
            ax.axhline(ref, color=MUTED, lw=1, ls=style)
            ax.annotate(f"{name(m).lower()} model", (len(COND) - 0.5, ref), xytext=(-2, 3), textcoords="offset points",
                        ha="right", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(COND)), list(COND.values()))
    ax.set_xlim(-0.5, len(COND) - 0.5)
    ax.set_ylabel("macro average precision (%)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    pct(ax)
    fig.tight_layout()
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(l))
    fig.savefig(out / "investigation2_missing_input.png")
    plt.close(fig)


def fig_curves(models, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    for m, runs in models.items():
        hists = [json.loads((r["dir"] / "history.json").read_text()) for r in runs if (r["dir"] / "history.json").exists()]
        if not hists:
            continue
        for ax, key in zip(axes, ("train_loss", "dev_macro_ap")):
            ax.plot([h["epoch"] for h in hists[0]], np.mean([[h[key] for h in hist] for hist in hists], axis=0),
                    color=colour(m), label=name(m))
    axes[0].set_title("Training loss (binary cross-entropy)")
    axes[1].set_title("Dev macro-AP (%)")
    pct(axes[1])
    for ax in axes:
        ax.set_xlabel("epoch")
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(l))
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(_path.ROOT / "results" / "runs"))
    ap.add_argument("--out", default=str(_path.ROOT / "results"))
    args = ap.parse_args()
    models = load(Path(args.runs))
    if not models:
        sys.exit(f"no finished runs under {args.runs}")
    out = Path(args.out)
    tables(models, out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for f in (fig_models, fig_genres, fig_missing, fig_curves):
        f(models, figs)
    print((out / "summary.md").read_text())
    print(f"figures: {figs}")
