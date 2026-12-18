"""Cache all PNGs listed in the metadata CSV as one uint8 array.

Run from the repo root (on the machine that has the images):
  python scripts/cache_images.py --image-dir /path/to/images --workers 8
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.cache import cache_images
from src.data.metadata import load_metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", required=True)
    p.add_argument("--data-dir", default="data/nih")
    p.add_argument("--out", default="data/cache_256.npy")
    p.add_argument("--index", default="data/cache_index.csv")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="only the first N images (smoke test)")
    a = p.parse_args()

    names = load_metadata(a.data_dir)["image"].tolist()
    if a.limit:
        names = names[: a.limit]
    cache_images(a.image_dir, names, a.out, a.index, size=a.size, workers=a.workers)
    print("done:", a.out, a.index)


if __name__ == "__main__":  # required on Windows (multiprocessing uses spawn)
    main()
