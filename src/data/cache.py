"""One-time conversion of the 1024x1024 PNGs into a single uint8 array (N, S, S).

Decoding big PNGs is slower than the GPU forward pass, so we decode ONCE, shrink to
S x S (default 256) and store everything in one .npy file that training reads via memmap.
"""
import io
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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


# ---------------------------------------------------------------------------
# Streaming variant: download -> shrink in memory -> write into the cache.
# No full-size PNG ever touches the disk, so the disk only needs the cache itself.
# ---------------------------------------------------------------------------
BASE_URL = "https://storage.googleapis.com/gcs-public-data--healthcare-nih-chest-xray/png/"


def decode_resize(data: bytes, size: int) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def fetch_resize(name, base_url, size, retries=4, backoff=1.0):
    err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(base_url + name, timeout=60) as r:
                data = r.read()
            return decode_resize(data, size)
        except Exception as e:  # network error, HTTP error, truncated/corrupt PNG
            err = e
            time.sleep(backoff * 2 ** attempt)
    raise RuntimeError(f"{name}: {type(err).__name__}: {err}")


def fetch_and_cache(names, base_url, out_path, index_path, size=256, workers=24,
                    batch=1024, resume=False, backoff=1.0):
    """Stream `names` into out_path (.npy, (N,size,size) uint8) in order, batch by batch.

    A '<out_path>.progress' file records how many images are done, so an interrupted
    run continues with resume=True. Any image that still fails after all retries
    aborts the run (progress stays at the last finished batch).
    """
    out_path = Path(out_path)
    prog = Path(str(out_path) + ".progress")
    start = 0
    if resume and out_path.exists() and prog.exists():
        start = int(prog.read_text())
        arr = np.load(out_path, mmap_mode="r+")
        if arr.shape != (len(names), size, size):
            raise ValueError("existing cache has a different shape; run without resume")
        print(f"resuming at {start}/{len(names)}", flush=True)
    else:
        arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8,
                                        shape=(len(names), size, size))
        prog.write_text("0")

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for s in range(start, len(names), batch):
            chunk = names[s:s + batch]
            imgs = list(ex.map(lambda n: fetch_resize(n, base_url, size, backoff=backoff), chunk))
            arr[s:s + len(chunk)] = np.stack(imgs)
            arr.flush()
            prog.write_text(str(s + len(chunk)))
            done = s + len(chunk) - start
            print(f"{s + len(chunk)}/{len(names)}  {done / (time.time() - t0):.0f} img/s", flush=True)
    arr.flush()
    pd.DataFrame({"image": list(names), "row": np.arange(len(names))}).to_csv(index_path, index=False)
    return out_path
