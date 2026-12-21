"""Save a picture of one image at every corruption level (look at it BEFORE running experiments).

  python scripts/corruption_strip.py            # writes reports/figures/corruption_strip.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from src.robustness.corruptions import KINDS, corrupt


def main(cache="data/cache_256.npy", row=70000, out="reports/figures/corruption_strip.png"):
    img = np.array(np.load(cache, mmap_mode="r")[row])
    rows = [np.hstack([img] + [corrupt(img, k, lvl, seed=row) for lvl in (1, 2, 3)]) for k in KINDS]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(out)
    print("saved", out, "(rows: brightness, contrast, noise, blur; columns: clean, level 1, 2, 3)")


if __name__ == "__main__":
    main()
