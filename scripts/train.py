"""Train the baseline. Run from the repo root:

  python scripts/train.py --seed 0                 # full run (GPU)
  python scripts/train.py --seed 0 --subset 2000 --epochs 1   # quick pipeline check
  python scripts/train.py --seed 0 --resume        # continue after an interruption
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import yaml

from src.training.train import fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiment_config.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--subset", type=int, default=None, help="train on N random images only")
    p.add_argument("--out", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    cfg = yaml.safe_load(open(a.config))
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = a.out or f"experiments/baseline/seed{cfg['seed']}"
    print("device:", device, "| out:", out)
    best = fit(cfg, out, device, subset=a.subset, resume=a.resume)
    print("best val mean AUROC:", round(best, 4))


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
