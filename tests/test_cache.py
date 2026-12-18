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
