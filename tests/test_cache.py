import numpy as np
from PIL import Image

from src.data.cache import cache_images


def test_cache_shapes_values_and_order(tmp_path):
    rng = np.random.default_rng(0)
    img_dir = tmp_path / "images_001" / "images"
    img_dir.mkdir(parents=True)
    names = [f"0000000{i}_000.png" for i in range(5)]
    originals = {}
    for n in names:
        arr = rng.integers(0, 256, (80, 100), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / n)
        originals[n] = arr

    out, idx = tmp_path / "c.npy", tmp_path / "i.csv"
    cache_images(tmp_path, names[::-1], out, idx, size=32, workers=2)  # reversed order on purpose

    cache = np.load(out)
    assert cache.shape == (5, 32, 32) and cache.dtype == np.uint8
    expected = np.asarray(Image.fromarray(originals[names[0]]).resize((32, 32), Image.BILINEAR))
    assert np.array_equal(cache[4], expected)          # names[0] is last in the reversed list
    assert open(idx).read().splitlines()[1].startswith(names[-1])


def test_missing_image_is_reported(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        cache_images(tmp_path, ["nope.png"], tmp_path / "c.npy", tmp_path / "i.csv", size=8, workers=1)


# ---- streaming variant, tested against a local fake server (no internet) ----
import functools
import http.server
import threading

from src.data.cache import decode_resize, fetch_and_cache


def _serve(directory):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def test_fetch_and_cache_matches_decode_and_resumes(tmp_path):
    rng = np.random.default_rng(1)
    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    names = [f"{i:08d}_000.png" for i in range(6)]
    raw = {}
    for i, n in enumerate(names):
        mode_shape = (50, 70, 4) if i == 2 else (50, 70)          # one RGBA image, like some NIH files
        arr = rng.integers(0, 256, mode_shape, dtype=np.uint8)
        Image.fromarray(arr).save(srv_dir / n)
        raw[n] = (srv_dir / n).read_bytes()
    hidden = srv_dir / names[3]
    hidden.rename(tmp_path / "hidden.png")                         # name 3 is missing at first

    srv, base = _serve(srv_dir)
    out, idx = tmp_path / "c.npy", tmp_path / "i.csv"
    try:
        import pytest
        with pytest.raises(RuntimeError):
            fetch_and_cache(names, base, out, idx, size=16, workers=2, batch=2, backoff=0.01)
        assert int(open(str(out) + ".progress").read()) == 2        # batch 0 done, batch 1 failed

        (tmp_path / "hidden.png").rename(srv_dir / names[3])        # now it exists
        fetch_and_cache(names, base, out, idx, size=16, workers=2, batch=2, resume=True, backoff=0.01)
    finally:
        srv.shutdown()

    cache = np.load(out)
    assert cache.shape == (6, 16, 16) and cache.dtype == np.uint8
    for i, n in enumerate(names):
        assert np.array_equal(cache[i], decode_resize(raw[n], 16))
