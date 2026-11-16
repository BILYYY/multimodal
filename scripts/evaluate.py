"""Re-evaluate a saved checkpoint and check that it reproduces the saved test metrics.

    python scripts/evaluate.py results/runs/fusion/seed0
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from mm import metrics  # noqa: E402
from mm.data import Features, standardise  # noqa: E402
from mm.models import FusionClassifier  # noqa: E402
from mm.train import pick_device, predict  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--features", default=str(_path.ROOT / "features"))
    args = ap.parse_args()
    run = Path(args.run_dir)
    cfg, saved = json.loads((run / "config.json").read_text()), json.loads((run / "metrics.json").read_text())
    ckpt, device, t = torch.load(run / "model.pt", map_location="cpu"), pick_device(), cfg["train"]
    train, test = Features(args.features, "train"), Features(args.features, "test")
    mods = sorted(cfg["modalities"])
    x = {}
    for m in mods:
        x[m] = torch.tensor(standardise(getattr(train, m))(getattr(test, m)), device=device)
    model = FusionClassifier(ckpt["dims"], test.labels.shape[1], t["proj"], t["hidden"], t["dropout"]).to(device)
    model.load_state_dict(ckpt["state"])
    new = metrics.evaluate(test.labels, predict(model, x, mods), saved["test"]["threshold"])
    ok = True
    for key in ("micro_f1", "macro_f1", "macro_ap"):
        ok &= abs(new[key] - saved["test"][key]) < 2e-3
        print(f"{key:10s} checkpoint {new[key]:.4f}   saved {saved['test'][key]:.4f}")
    print("REPRODUCED" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)
