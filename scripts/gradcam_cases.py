"""Grad-CAM on selected test_iid cases (CPU, a few minutes). EXPLORATORY, post-hoc (protocol E2).

  python scripts/gradcam_cases.py            # uses seed 0, gradcam_slice.npz, writes reports/gradcam/

Per finding, up to 4 cases each of: most confident true positives (TP), most confident false
positives (FP), most confident false negatives (FN), chosen with the cal-fitted F1 threshold.
Sanity check: the CPU logit of every case must match the exported GPU logit.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.dataset import CXRDataset
from src.data.metadata import FINDINGS
from src.explain.gradcam import border_fraction, gradcam
from src.models.densenet import MedDenseNet

N_PER_CASE = 4


def main(slice_path="gradcam_slice.npz", ckpt="experiments/baseline/seed0/best.pt",
         export="experiments/exports/seed0/test_iid__clean.npz", fits="reports/seed0/cal_fits.csv",
         out="reports/gradcam"):
    torch.set_grad_enabled(True)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sl = np.load(slice_path)
    ex = np.load(export)
    pos = {name: i for i, name in enumerate(ex["image"])}
    idx = np.array([pos[n] for n in sl["image"]])               # slice image -> export row
    z_exp, y, view = ex["logits_det"][idx], ex["labels"][idx], ex["view"][idx]
    thr = pd.read_csv(fits).set_index("finding")["f1_threshold_logit"]

    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = MedDenseNet(len(FINDINGS), pretrained=False,
                        block_drop=cfg["model"]["block_drop"], head_drop=cfg["model"]["head_drop"])
    model.load_state_dict(ck["model"]); model.eval()

    ds = CXRDataset("in-memory", np.arange(len(sl["images"])), y, crop=cfg["data"]["image_size"])
    ds._cache = sl["images"]                                    # same preprocessing as training/export

    rows = []
    for j, f in enumerate(FINDINGS):
        z, t = z_exp[:, j], thr[f]
        cases = {
            "TP": np.where((y[:, j] == 1) & (z >= t))[0], "FP": np.where((y[:, j] == 0) & (z >= t))[0],
            "FN": np.where((y[:, j] == 1) & (z < t))[0],
        }
        order = {"TP": lambda c: -z[c], "FP": lambda c: -z[c], "FN": lambda c: z[c]}
        fig, axes = plt.subplots(3, N_PER_CASE, figsize=(3.2 * N_PER_CASE, 10), squeeze=False)
        for r, (kind, cand) in enumerate(cases.items()):
            pick = cand[np.argsort(order[kind](cand))][:N_PER_CASE]
            for c in range(N_PER_CASE):
                ax = axes[r, c]; ax.axis("off")
                if c >= len(pick):
                    ax.set_title(f"{kind}: none available", fontsize=8); continue
                i = int(pick[c])
                x, _ = ds[i]
                cam, logit = gradcam(model, x.unsqueeze(0), j)
                img = x[0].numpy() * 0.229 + 0.485                # undo normalisation for display
                ax.imshow(img, cmap="gray"); ax.imshow(cam, cmap="jet", alpha=0.35)
                p = 1 / (1 + np.exp(-logit))
                ax.set_title(f"{kind}  p={p:.2f}  {view[i]}", fontsize=9)
                rows.append({"finding": f, "case": kind, "image": str(sl["image"][i]), "view": str(view[i]),
                             "label": int(y[i, j]), "logit_cpu": logit, "logit_export": float(z[i]),
                             "border_fraction": border_fraction(cam)})
        fig.suptitle(f"Grad-CAM, {f} (seed 0, test_iid). Rows: TP / FP / FN. EXPLORATORY.", fontsize=11)
        fig.tight_layout(); fig.savefig(out / f"gradcam_{f}.png", dpi=120); plt.close(fig)
        print("saved", out / f"gradcam_{f}.png", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "gradcam_cases.csv", index=False)
    diff = (df.logit_cpu - df.logit_export).abs().max()
    print(f"\nSanity: max |CPU logit - exported GPU logit| = {diff:.4f} "
          f"({'OK' if diff < 0.1 else 'MISMATCH: preprocessing differs, do not trust these maps'})")
    print("\nMean share of Grad-CAM mass in the outer 20 px border (uniform map = 0.325):")
    print(df.groupby(["finding", "case"]).border_fraction.agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
