"""Export raw model outputs (logits) so ALL later analysis can run anywhere, for free.

For each (split, condition): ONE deterministic eval pass + K Monte-Carlo-dropout passes on the
same batch (every batch is loaded once). Logits are saved, never probabilities, because
temperature scaling needs logits. The final linear layer is computed in float32.

  python scripts/export_predictions.py --ckpt experiments/baseline/seed0/best.pt --out-dir experiments/exports/seed0
  python scripts/export_predictions.py --ckpt experiments/smoke/best.pt --out-dir /tmp/exp_smoke --limit 256 --k 3   # quick test

NOTE: this only SAVES outputs. No test-set metric is computed here (see docs/protocol.md).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CXRDataset, load_table
from src.data.metadata import FINDINGS
from src.models.densenet import MedDenseNet
from src.robustness.corruptions import CONDITIONS, condition_name, make_corruption, patient_subset


def logits_fp32_head(model, x, device, use_amp):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        f = model.embed(x)
    return model.head(f.float())


@torch.no_grad()
def predict_with_mc(model, loader, device, k, use_amp):
    det, mc = [], []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        model.eval()
        det.append(logits_fp32_head(model, x, device, use_amp).cpu())
        model.enable_mc_dropout()
        mc.append(torch.stack([logits_fp32_head(model, x, device, use_amp) for _ in range(k)]).cpu())
        model.eval()
    return torch.cat(det).numpy(), torch.cat(mc, dim=1).numpy()   # (N,3), (K,N,3)


def export_one(model, cfg, df, split, kind, level, out_dir, args, device, use_amp):
    name = f"{split}__{condition_name(kind, level)}"
    labels = df[FINDINGS].to_numpy(np.float32)
    ds = CXRDataset(cfg["data"]["cache_path"], df["row"].to_numpy(), labels,
                    crop=cfg["data"]["image_size"], train=False,
                    corruption=make_corruption(kind, level))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    t0 = time.time()
    det, mc = predict_with_mc(model, loader, device, args.k, use_amp)
    np.savez_compressed(Path(out_dir) / f"{name}.npz",
                        image=df["image"].to_numpy(str), patient_id=df["patient_id"].to_numpy(),
                        view=df["view"].to_numpy(str), labels=labels,
                        logits_det=det.astype(np.float32), logits_mc=mc.astype(np.float32),
                        k=np.array(args.k), findings=np.array(FINDINGS))
    print(f"{name}: {len(df)} images, K={args.k}, {time.time() - t0:.0f}s "
          f"({len(df) * (1 + args.k) / (time.time() - t0):.0f} forward passes/s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", default="cal,test_iid,test_shift")
    p.add_argument("--k", type=int, default=20, help="Monte Carlo dropout passes")
    p.add_argument("--corrupt-n", type=int, default=4000,
                   help="approx. images (whole patients) of test_iid used for each corruption")
    p.add_argument("--no-corruptions", action="store_true")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only N images per task (quick test)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ck["config"]            # build the model from the checkpoint's own config, not the current YAML
    model = MedDenseNet(len(FINDINGS), pretrained=False,
                        block_drop=cfg["model"]["block_drop"], head_drop=cfg["model"]["head_drop"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    torch.manual_seed(cfg["seed"])

    table = load_table(cfg["data"]["root"], cfg["data"]["splits_csv"], cfg["data"]["cache_index"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(
        {"ckpt": args.ckpt, "epoch": ck["epoch"], "val_auroc_mean": ck["val_auroc_mean"],
         "k": args.k, "corrupt_n": args.corrupt_n, "config": cfg}, indent=2))

    for split in args.splits.split(","):
        sub = table[table["split"] == split]
        sub = sub.iloc[: args.limit] if args.limit else sub
        export_one(model, cfg, sub, split, "clean", 0, out_dir, args, device, use_amp)

    if not args.no_corruptions:
        sub = patient_subset(table[table["split"] == "test_iid"], args.corrupt_n, seed=0)
        sub = sub.iloc[: args.limit] if args.limit else sub
        for kind, level in CONDITIONS[1:]:
            export_one(model, cfg, sub, "test_iid", kind, level, out_dir, args, device, use_amp)
    print("export finished:", out_dir)


if __name__ == "__main__":
    main()
