"""One-time conversion of the 1024x1024 PNGs into a single uint8 array (N, S, S).

Decoding big PNGs is slower than the GPU forward pass, so we decode ONCE, shrink to
S x S (default 256) and store everything in one .npy file that training reads via memmap.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def find_images(image_dir) -> dict:
    """Map file name -> full path for every PNG under image_dir (any depth)."""
    return {p.name: p for p in Path(image_dir).rglob("*.png")}


def load_and_resize(args):
    path, size = args
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def cache_images(image_dir, names, out_path, index_path, size=256, workers=4):
    """Write out_path (.npy, shape (N,size,size), uint8) and index_path (image,row)."""
    found = find_images(image_dir)
    missing = [n for n in names if n not in found]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found under {image_dir}, e.g. {missing[:3]}")
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8,
                                    shape=(len(names), size, size))
    jobs = [(found[n], size) for n in names]
    with Pool(workers) as pool:
        for i, arr in enumerate(pool.imap(load_and_resize, jobs, chunksize=64)):
            out[i] = arr
            if i % 5000 == 0:
                print(f"cached {i}/{len(names)}", flush=True)
    out.flush()
    pd.DataFrame({"image": list(names), "row": np.arange(len(names))}).to_csv(index_path, index=False)
    return out_path
