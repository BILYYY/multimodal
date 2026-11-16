"""Step 1: turn every movie into two fixed vectors with FROZEN pretrained encoders.

    python scripts/extract_features.py

plot text  -> sentence encoder (all-MiniLM-L6-v2), mean of the token vectors      -> 384 numbers
poster     -> ResNet-50 pretrained on ImageNet, output of global average pooling  -> 2048 numbers

The encoders are never trained here. Their outputs are saved in features/ so that the models
that ARE trained (scripts/run_neural.py) can be run many times in seconds.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from mm import data  # noqa: E402


class Posters(Dataset):
    def __init__(self, data_dir, ids):
        from torchvision import transforms as T
        self.data_dir, self.ids = data_dir, ids
        # The whole poster is squeezed to 224x224 (no cropping), so the title area and the edges are kept.
        self.tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        try:
            return self.tf(Image.open(data.poster_path(self.data_dir, self.ids[i])).convert("RGB")), True
        except Exception:                       # unreadable or missing poster: zeros, and it is counted
            return torch.zeros(3, 224, 224), False


@torch.no_grad()
def image_features(data_dir, ids, weights, device, batch_size, workers):
    from torchvision import models
    net = models.resnet50(weights=None if weights.lower() == "none" else weights)
    net.fc = torch.nn.Identity()
    net = net.to(device).eval()
    feats, ok = [], []
    for x, good in DataLoader(Posters(data_dir, ids), batch_size=batch_size, num_workers=workers):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats.append(net(x.to(device)).float().cpu().numpy())
        ok += good.tolist()
    return np.concatenate(feats).astype(np.float32), ok


@torch.no_grad()
def text_features(plots, model_name, device, batch_size, max_length=256):
    from transformers import AutoModel, AutoTokenizer
    tok, net = AutoTokenizer.from_pretrained(model_name), AutoModel.from_pretrained(model_name).to(device).eval()
    feats = []
    for i in range(0, len(plots), batch_size):
        enc = tok(plots[i:i + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        hidden = net(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        feats.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy())   # mean over real tokens
    return np.concatenate(feats).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(_path.ROOT / "data" / "mmimdb"))
    ap.add_argument("--out", default=str(_path.ROOT / "features"))
    ap.add_argument("--text-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--image-weights", default="IMAGENET1K_V2", help="torchvision ResNet-50 weights")
    ap.add_argument("--min-genre-count", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)

    split = data.load_split(args.data_dir)
    movies = {s: [data.load_movie(args.data_dir, i) for i in split[s]] for s in data.SPLITS}
    genres = data.choose_genres(movies["train"], args.min_genre_count)
    all_counts = Counter(g for m in movies["train"] for g in set(m.get("genres") or []))
    info = {"genres": genres, "train_counts": {g: all_counts[g] for g in genres},
            "dropped_genres": {g: c for g, c in all_counts.items() if g not in genres},
            "rule": f"genres with at least {args.min_genre_count} training movies",
            "text_encoder": args.text_model, "image_encoder": f"torchvision resnet50 {args.image_weights}", "splits": {}}
    print(f"{len(genres)} genres kept, dropped: {info['dropped_genres']}", flush=True)

    for s in data.SPLITS:
        ids, plots = split[s], [data.plot_text(m) for m in movies[s]]
        labels = data.label_matrix(movies[s], genres)
        print(f"{s}: {len(ids)} movies, encoding plots ...", flush=True)
        text = text_features(plots, args.text_model, device, args.batch_size)
        print(f"{s}: encoding posters ...", flush=True)
        image, ok = image_features(args.data_dir, ids, args.image_weights, device, args.batch_size, args.workers)
        np.save(out / f"{s}_labels.npy", labels)
        np.save(out / f"{s}_text.npy", text)
        np.save(out / f"{s}_image.npy", image)
        (out / f"{s}_meta.json").write_text(json.dumps(
            {"ids": ids, "titles": [m.get("title", "") for m in movies[s]], "plots": plots, "poster_ok": ok}), encoding="utf-8")
        info["splits"][s] = {"n": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                             "empty_plots": int(sum(not p for p in plots)), "unreadable_posters": int(len(ok) - sum(ok)),
                             "movies_without_kept_genre": int((labels.sum(1) == 0).sum()),
                             "genres_per_movie": round(float(labels.sum(1).mean()), 2)}
        print(f"{s}: {info['splits'][s]}", flush=True)
    (out / "genres.json").write_text(json.dumps(info, indent=1))
    print(f"features written to {out}")


if __name__ == "__main__":
    main()
