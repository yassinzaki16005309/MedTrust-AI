"""Download the NIH ChestX-ray14 PNGs listed in the metadata CSV, in parallel.

Source: the public NIH bucket mirror (HTTPS, no account). Resumable: files that already
exist are skipped; each file is written to .part first, checked (size + PNG header),
then renamed, so an interrupted run never leaves a corrupt file behind.

  python scripts/download_images.py --out data/images --limit 20     # test first!
  python scripts/download_images.py --out data/images --workers 32   # everything
"""
import argparse
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.metadata import load_metadata

BASE = "https://storage.googleapis.com/gcs-public-data--healthcare-nih-chest-xray/png/"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def fetch(name, base, out_dir, retries=4):
    dest = out_dir / name
    if dest.exists() and dest.stat().st_size > 0:
        return name, "skip"
    tmp = dest.with_name(name + ".part")
    err = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(base + name, timeout=60) as r, open(tmp, "wb") as f:
                expected = r.headers.get("Content-Length")
                shutil.copyfileobj(r, f, 1 << 20)
            size = tmp.stat().st_size
            if expected is not None and size != int(expected):
                raise IOError(f"size {size} != Content-Length {expected}")
            with open(tmp, "rb") as f:
                if f.read(8) != PNG_MAGIC:
                    raise IOError("not a PNG (wrong header)")
            tmp.replace(dest)
            return name, "ok"
        except Exception as e:  # network errors, HTTP errors, truncated files
            err = f"{type(e).__name__}: {e}"
            tmp.unlink(missing_ok=True)  # never leave a partial file behind
            time.sleep(2 ** attempt)
    return name, "fail: " + err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/images")
    p.add_argument("--data-dir", default="data/nih")
    p.add_argument("--base-url", default=BASE)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()

    names = load_metadata(a.data_dir)["image"].tolist()
    if a.limit:
        names = names[: a.limit]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts, failures, t0 = {"ok": 0, "skip": 0, "fail": 0}, [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, n, a.base_url, out_dir) for n in names]
        for i, fut in enumerate(as_completed(futs), 1):
            name, status = fut.result()
            key = status.split(":")[0]
            counts[key] += 1
            if key == "fail":
                failures.append((name, status))
            if i % 2000 == 0 or i == len(names):
                rate = i / (time.time() - t0)
                print(f"{i}/{len(names)}  ok={counts['ok']} skip={counts['skip']} "
                      f"fail={counts['fail']}  {rate:.0f} files/s", flush=True)

    if failures:
        Path("download_failures.txt").write_text("\n".join(f"{n}\t{s}" for n, s in failures))
        print(f"{len(failures)} failures, see download_failures.txt (re-run to retry them)")
        print("first failure:", failures[0])
        sys.exit(1)
    print("all files present:", len(names))


if __name__ == "__main__":
    main()
