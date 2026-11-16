"""Train and evaluate one model for all seeds in its config.

    python scripts/run_neural.py --config configs/fusion.yaml
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from mm.train import pick_device, run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override, for quick tests")
    ap.add_argument("--features", default=str(_path.ROOT / "features"))
    ap.add_argument("--out", default=str(_path.ROOT / "results" / "runs"))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    device = pick_device()
    for seed in (args.seeds if args.seeds is not None else cfg["seeds"]):
        out_dir = Path(args.out) / cfg["name"] / f"seed{seed}"
        if args.skip_existing and (out_dir / "metrics.json").exists():
            print(f"skip {cfg['name']} seed {seed}")
            continue
        print(f"== {cfg['name']}  seed {seed}  on {device}", flush=True)
        r = run(cfg, seed, args.features, out_dir, device)
        line = "   ".join(f"{c}: micro-F1 {m['micro_f1']:.4f} macro-AP {m['macro_ap']:.4f}" for c, m in r["conditions"].items())
        print(f"   {line}", flush=True)


if __name__ == "__main__":
    main()
