"""Stream NIH images straight into the uint8 cache (no big PNGs stored on disk).

  python scripts/fetch_and_cache.py --limit 40          # test first
  python scripts/fetch_and_cache.py                     # everything (resumable with --resume)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.cache import BASE_URL, fetch_and_cache
from src.data.metadata import load_metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/nih")
    p.add_argument("--out", default="data/cache_256.npy")
    p.add_argument("--index", default="data/cache_index.csv")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--limit", type=int, default=None, help="first N images only (test run)")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    names = load_metadata(a.data_dir)["image"].tolist()
    if a.limit:
        names = names[: a.limit]
    fetch_and_cache(names, a.base_url, a.out, a.index, size=a.size,
                    workers=a.workers, resume=a.resume)
    print("done:", a.out, a.index)


if __name__ == "__main__":
    main()
