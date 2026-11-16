"""Training and evaluation of one neural run (one config, one seed) on the prepared features."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics
from .data import Features, load_genres, standardise
from .models import FusionClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def conditions_for(modalities: list) -> list:
    """Test conditions: everything present, and (for the two-input models) each input missing in turn."""
    return ["full"] + ([f"{m}_missing" for m in modalities] if len(modalities) > 1 else [])


def make_inputs(arrays: dict, modalities: list, missing: str | None = None) -> dict:
    return {m: torch.zeros_like(arrays[m]) if m == missing else arrays[m] for m in modalities}


@torch.no_grad()
def predict(model, arrays: dict, modalities: list, missing: str | None = None) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(make_inputs(arrays, modalities, missing))).cpu().numpy()


def run(cfg: dict, seed: int, features_dir, out_dir: Path, device) -> dict:
    set_seed(seed)
    t, modalities = cfg["train"], sorted(cfg["modalities"])
    splits = {s: Features(features_dir, s) for s in ("train", "dev", "test")}
    genres = load_genres(features_dir)

    # Standardise every feature with the TRAINING mean and standard deviation.
    data = {}
    for m in modalities:
        scale = standardise(getattr(splits["train"], m))
        for s, f in splits.items():
            data.setdefault(s, {})[m] = torch.tensor(scale(getattr(f, m)), device=device)
    y = {s: f.labels for s, f in splits.items()}
    y_train = torch.tensor(y["train"], device=device)

    dims = {m: data["train"][m].shape[1] for m in modalities}
    model = FusionClassifier(dims, len(genres), t["proj"], t["hidden"], t["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    n, bs = len(y_train), t["batch_size"]
    total_steps = t["epochs"] * math.ceil(n / bs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=t["lr"], total_steps=total_steps, pct_start=0.1)
    drop = float(t.get("modality_dropout", 0.0)) if len(modalities) > 1 else 0.0
    gen = torch.Generator(device=device).manual_seed(seed)

    history, best, best_state, best_epoch = [], -1.0, None, 0
    start = time.time()
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        order = torch.randperm(n, device=device, generator=gen)
        loss_sum = 0.0
        for b in range(0, n, bs):
            idx = order[b:b + bs]
            inputs = {m: data["train"][m][idx] for m in modalities}
            if drop > 0:
                # Modality dropout: with probability `drop` a movie loses ONE of its inputs (never both),
                # chosen at random, and that input is replaced by zeros, exactly as at test time.
                lose = torch.rand(len(idx), device=device, generator=gen) < drop
                which = torch.randint(len(modalities), (len(idx),), device=device, generator=gen)
                for k, m in enumerate(modalities):
                    keep = ~(lose & (which == k))
                    inputs[m] = inputs[m] * keep.unsqueeze(1)
            # Binary cross-entropy: an independent yes/no decision per genre.
            loss = F.binary_cross_entropy_with_logits(model(inputs), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(idx)
        dev_ap = float(np.nanmean(metrics.per_genre_ap(y["dev"], predict(model, data["dev"], modalities))))
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "dev_macro_ap": dev_ap})
        if dev_ap > best:                      # model selection on the dev split only
            best, best_epoch = dev_ap, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.time() - start
    model.load_state_dict(best_state)
    print(f"  best epoch {best_epoch}/{t['epochs']}  dev macro-AP {best:.4f}", flush=True)

    threshold = metrics.choose_threshold(y["dev"], predict(model, data["dev"], modalities))   # on dev, with all inputs
    result = {"model": cfg["name"], "modalities": modalities, "seed": seed, "genres": genres,
              "dev_macro_ap": best, "conditions": {}}
    probs = {}
    for cond in conditions_for(modalities):
        missing = None if cond == "full" else cond.replace("_missing", "")
        probs[cond] = predict(model, data["test"], modalities, missing)
        result["conditions"][cond] = metrics.evaluate(y["test"], probs[cond], threshold)
    result["test"] = result["conditions"]["full"]
    result["compute"] = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                         "train_seconds": round(train_seconds, 1), "best_epoch": best_epoch,
                         "parameters": int(sum(p.numel() for p in model.parameters()))}
    save_run(out_dir, cfg, seed, result, probs, history)
    torch.save({"state": best_state, "dims": dims}, out_dir / "model.pt")
    return result


def save_run(out_dir: Path, cfg: dict, seed: int, result: dict, probs: dict, history: list | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1))
    (out_dir / "config.json").write_text(json.dumps({**cfg, "seed": seed}, indent=1))
    if history is not None:
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    np.savez_compressed(out_dir / "predictions.npz", **{c: p.astype(np.float16) for c, p in probs.items()})
