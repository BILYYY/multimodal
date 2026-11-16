"""Version 2 in ONE file. Run:  python scripts/v2.py
Writes features_v2/ and results_v2/. Nothing from version 1 is changed.
New compared with v1: CLIP poster encoder, MPNet plot encoder on the whole plot, TF-IDF and
release-year inputs, one threshold per genre, rare genres weighted in the loss."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mm import data                      # v1 helpers: split, plots, genres, labels
from mm.models import FusionClassifier   # v1 network, unchanged

MODELS = {  # name: (inputs, modality dropout)
    "text-only": (["text"], 0.0), "image-only": (["image"], 0.0), "fusion": (["text", "image"], 0.0),
    "fusion-moddrop": (["text", "image"], 0.3), "text-year": (["text", "year"], 0.0),
    "fusion-tfidf": (["text", "image", "tfidf"], 0.0), "fusion-all": (["text", "image", "tfidf", "year"], 0.0)}
GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


class Posters(torch.utils.data.Dataset):
    def __init__(self, data_dir, ids, size):
        from torchvision import transforms as T
        self.d, self.ids, self.size = data_dir, ids, size
        self.tf = T.Compose([T.Resize((size, size)), T.ToTensor(),
                             T.Normalize((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))])
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        try:
            return self.tf(Image.open(data.poster_path(self.d, self.ids[i])).convert("RGB"))
        except Exception:
            return torch.zeros(3, self.size, self.size)


@torch.no_grad()
def encode_posters(net, data_dir, ids, device):
    out = []
    loader = torch.utils.data.DataLoader(Posters(data_dir, ids, net.config.image_size), batch_size=64, num_workers=6)
    for x in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(net(pixel_values=x.to(device)).pooler_output.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def encode_plots(tok, net, plots, device, max_len=256, max_pieces=8):
    """Whole plot: cut into pieces of 256 tokens, encode each, average the pieces weighted by length."""
    start = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    end = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    pieces, owner, weight = [], [], []
    for i, plot in enumerate(plots):
        ids = tok(plot, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        for j in list(range(0, max(len(ids), 1), max_len - 2))[:max_pieces]:
            part = ids[j:j + max_len - 2]
            pieces.append([start] + part + [end]); owner.append(i); weight.append(max(len(part), 1))
    vecs = []
    for i in range(0, len(pieces), 64):
        b = pieces[i:i + 64]
        w = max(len(x) for x in b)
        ids = torch.tensor([x + [pad] * (w - len(x)) for x in b], device=device)
        mask = torch.tensor([[1] * len(x) + [0] * (w - len(x)) for x in b], device=device)
        h = net(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        vecs.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
    vecs = np.concatenate(vecs)
    out, total = np.zeros((len(plots), vecs.shape[1])), np.zeros(len(plots))
    for v, o, w in zip(vecs, owner, weight):
        out[o] += w * v; total[o] += w
    return (out / total[:, None]).astype(np.float32)


def year_matrix(movies):
    """A 1 in the column of the movie's 5-year period (1900..2020); last column = year unknown."""
    x = np.zeros((len(movies), 26), dtype=np.float32)
    for r, m in enumerate(movies):
        try:
            x[r, int(np.clip((int(str(m.get("year"))[:4]) - 1900) // 5, 0, 24))] = 1.0
        except (TypeError, ValueError):
            x[r, 25] = 1.0
    return x


def make_features(args, out, device):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from transformers import AutoModel, AutoTokenizer, CLIPVisionModel
    split = data.load_split(args.data_dir)
    movies = {s: [data.load_movie(args.data_dir, i) for i in split[s]] for s in data.SPLITS}
    genres = data.choose_genres(movies["train"], args.min_genre_count)
    plots = {s: [data.plot_text(m) for m in movies[s]] for s in data.SPLITS}
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100000)
    svd = TruncatedSVD(min(args.lsa_dim, len(plots["train"]) - 1), random_state=0)
    svd.fit(vec.fit_transform(plots["train"]))                       # fitted on training plots only
    tok, text_net = AutoTokenizer.from_pretrained(args.text_model), AutoModel.from_pretrained(args.text_model).to(device).eval()
    clip = CLIPVisionModel.from_pretrained(args.image_model).to(device).eval()
    for s in data.SPLITS:
        print(f"{s}: {len(split[s])} movies, encoding plots and posters ...", flush=True)
        yr = year_matrix(movies[s])
        np.save(out / f"{s}_labels.npy", data.label_matrix(movies[s], genres))
        np.save(out / f"{s}_year.npy", yr)
        np.save(out / f"{s}_tfidf.npy", svd.transform(vec.transform(plots[s])).astype(np.float32))
        np.save(out / f"{s}_text.npy", encode_plots(tok, text_net, plots[s], device))
        np.save(out / f"{s}_image.npy", encode_posters(clip, args.data_dir, split[s], device))
        (out / f"{s}_meta.json").write_text(json.dumps({"ids": split[s], "titles": [m.get("title", "") for m in movies[s]], "plots": plots[s]}))
        print(f"{s}: unknown year for {int(yr[:, 25].sum())} movies", flush=True)
    (out / "genres.json").write_text(json.dumps({"genres": genres, "text_encoder": args.text_model, "image_encoder": args.image_model}, indent=1))


def genre_ap(y, p):
    return np.array([average_precision_score(y[:, k], p[:, k]) if y[:, k].any() else np.nan for k in range(y.shape[1])])


def thresholds(y, p):
    """On DEV: one threshold for all genres (best micro-F1) and one per genre (best F1 of that genre)."""
    one = GRID[int(np.argmax([f1_score(y, p >= t, average="micro", zero_division=0) for t in GRID]))]
    per = np.array([f1_score(y, p >= t, average=None, zero_division=0) for t in GRID])     # [grid, genres]
    return float(one), GRID[per.argmax(0)]


def score(y, p, one, per):
    ap = genre_ap(y, p)
    f = lambda t, avg: float(f1_score(y, p >= t, average=avg, zero_division=0))
    return {"micro_f1": f(per, "micro"), "macro_f1": f(per, "macro"), "micro_f1_one_thr": f(one, "micro"),
            "macro_f1_one_thr": f(one, "macro"), "macro_ap": float(np.nanmean(ap)), "genre_ap": ap.tolist()}


def train_one(name, seed, feats, y, device, epochs):
    inputs, drop = MODELS[name]
    inputs = sorted(inputs)
    torch.manual_seed(seed); np.random.seed(seed)
    x = {}
    for m in inputs:                                   # standardise with training mean / std
        scale = data.standardise(feats["train"][m])
        for s in data.SPLITS:
            x.setdefault(s, {})[m] = torch.tensor(scale(feats[s][m]), device=device)
    yt = torch.tensor(y["train"], device=device)
    pos = yt.sum(0).clamp(min=1)
    pos_weight = ((len(yt) - pos) / pos).sqrt().clamp(max=10.0)        # rare genres count more
    model = FusionClassifier({m: x["train"][m].shape[1] for m in inputs}, yt.shape[1], 256, 512, 0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n, bs = len(yt), 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * math.ceil(n / bs), pct_start=0.1)
    gen = torch.Generator(device=device).manual_seed(seed)

    def predict(s, missing=None):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model({m: torch.zeros_like(x[s][m]) if m == missing else x[s][m] for m in inputs})).cpu().numpy()

    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n, device=device, generator=gen)
        for b in range(0, n, bs):
            idx = order[b:b + bs]
            xb = {m: x["train"][m][idx] for m in inputs}
            if drop > 0:                                # modality dropout: one input zeroed for some movies
                lose = torch.rand(len(idx), device=device, generator=gen) < drop
                which = torch.randint(len(inputs), (len(idx),), device=device, generator=gen)
                for k, m in enumerate(inputs):
                    xb[m] = xb[m] * (~(lose & (which == k))).unsqueeze(1)
            loss = F.binary_cross_entropy_with_logits(model(xb), yt[idx], pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        dev_ap = float(np.nanmean(genre_ap(y["dev"], predict("dev"))))
        if dev_ap > best:                               # model selection on dev
            best, state = dev_ap, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    one, per = thresholds(y["dev"], predict("dev"))
    conds = {"full": None, **({f"{m}_missing": m for m in inputs} if len(inputs) > 1 else {})}
    probs = {c: predict("test", miss) for c, miss in conds.items()}
    return {c: score(y["test"], p, one, per) for c, p in probs.items()}, probs["full"], state


def ms(v):
    v = 100 * np.asarray(v, dtype=float)
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "mmimdb"))
    ap.add_argument("--features", default=str(ROOT / "features_v2"))
    ap.add_argument("--out", default=str(ROOT / "results_v2"))
    ap.add_argument("--text-model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--image-model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lsa-dim", type=int, default=512)
    ap.add_argument("--min-genre-count", type=int, default=100)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fdir, out = Path(args.features), Path(args.out)
    fdir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)
    if not (fdir / "genres.json").exists():
        t0 = time.time(); make_features(args, fdir, device)
        print(f"features done in {(time.time() - t0) / 60:.1f} min", flush=True)
    genres = json.loads((fdir / "genres.json").read_text())["genres"]
    feats = {s: {m: np.load(fdir / f"{s}_{m}.npy") for m in ("text", "image", "tfidf", "year")} for s in data.SPLITS}
    y = {s: np.load(fdir / f"{s}_labels.npy") for s in data.SPLITS}
    meta = {s: json.loads((fdir / f"{s}_meta.json").read_text()) for s in data.SPLITS}
    results = {}

    # Baseline: TF-IDF + one logistic regression per genre, C chosen on dev
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100000)
    xtr = vec.fit_transform(meta["train"]["plots"])
    xdv, xte = vec.transform(meta["dev"]["plots"]), vec.transform(meta["test"]["plots"])
    best = None
    for c in (1, 4, 16, 64):
        clf = OneVsRestClassifier(LogisticRegression(C=c, max_iter=1000), n_jobs=-1).fit(xtr, y["train"])
        a = float(np.nanmean(genre_ap(y["dev"], clf.predict_proba(xdv))))
        if best is None or a > best[0]:
            best = (a, clf)
    one, per = thresholds(y["dev"], best[1].predict_proba(xdv))
    results["tfidf-lr"] = [{"full": score(y["test"], best[1].predict_proba(xte), one, per)}]
    print(f"tfidf-lr: macro-AP {results['tfidf-lr'][0]['full']['macro_ap']:.4f}", flush=True)

    for name in MODELS:
        results[name] = []
        for seed in args.seeds:
            r, probs, state = train_one(name, seed, feats, y, device, args.epochs)
            results[name].append(r)
            if seed == args.seeds[0]:                   # keep one checkpoint and its predictions per model
                (out / "runs" / name).mkdir(parents=True, exist_ok=True)
                torch.save(state, out / "runs" / name / "model.pt")
                np.save(out / "runs" / name / "test_probs.npy", probs.astype(np.float16))
            print(f"{name} seed {seed}: " + "  ".join(f"{c} mAP {v['macro_ap']:.4f}" for c, v in r.items()), flush=True)
    (out / "results.json").write_text(json.dumps({"genres": genres, "seeds": args.seeds, "results": results}, indent=1))

    col = lambda n, k, c="full": [r[c][k] for r in results[n] if c in r]
    md = ["# Version 2 test results (percent, mean ± std over seeds)", "",
          "| Model | Micro-F1 | Macro-F1 | Micro-F1 (one threshold) | Macro-F1 (one threshold) | Macro-AP |", "|---|---|---|---|---|---|"]
    for n in results:
        md.append(f"| {n} | " + " | ".join(ms(col(n, k)) for k in ("micro_f1", "macro_f1", "micro_f1_one_thr", "macro_f1_one_thr", "macro_ap")) + " |")
    md += ["", "## Macro-AP when one input is missing at test time", "", "| Model | All inputs | Poster missing | Plot missing |", "|---|---|---|---|"]
    for n in results:
        if col(n, "macro_ap", "image_missing") and col(n, "macro_ap", "text_missing"):
            md.append(f"| {n} | {ms(col(n, 'macro_ap'))} | {ms(col(n, 'macro_ap', 'image_missing'))} | {ms(col(n, 'macro_ap', 'text_missing'))} |")
    md += ["", "## Average precision per genre (mean over seeds)", "", "| Genre | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    gap = {n: np.mean([r["full"]["genre_ap"] for r in results[n]], axis=0) for n in results}
    for k, g in enumerate(genres):
        md.append(f"| {g} | " + " | ".join(f"{100 * gap[n][k]:.1f}" for n in results) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()