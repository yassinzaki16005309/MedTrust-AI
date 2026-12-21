"""Extract the 600 cached images used for Grad-CAM into gradcam_slice.npz (about 40 MB), so Grad-CAM
can run on a laptop without the full image cache. Run where data/cache_256.npy exists (the GPU machine).

  python scripts/make_gradcam_slice.py

Same code that produced the slice used in reports/gradcam/ (first 600 images of the seed-0
corruption subset of test_iid).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import yaml

from src.data.dataset import load_table


def main(n=600, out="gradcam_slice.npz"):
    c = yaml.safe_load(open("configs/experiment_config.yaml"))["data"]
    t = load_table(c["root"], c["splits_csv"], c["cache_index"]).set_index("image")
    names = np.load("experiments/exports/seed0/test_iid__brightness1.npz")["image"][:n]
    rows = t.loc[names, "row"].to_numpy()
    imgs = np.load(c["cache_path"], mmap_mode="r")
    np.savez_compressed(out, images=np.stack([imgs[r] for r in rows]), image=names, row=rows)
    print("slice", len(rows), "images ->", out)


if __name__ == "__main__":
    main()
