import numpy as np

from src.robustness.corruptions import CONDITIONS, KINDS, SEVERITIES, corrupt, patient_subset


def _img(seed=0):
    return np.random.default_rng(seed).integers(40, 200, (64, 64), dtype=np.uint8)


def test_shapes_dtype_and_determinism():
    img = _img()
    for kind in KINDS:
        for lvl in (1, 2, 3):
            a, b = corrupt(img, kind, lvl, 7), corrupt(img, kind, lvl, 7)
            assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    assert not np.array_equal(corrupt(img, "noise", 2, 1), corrupt(img, "noise", 2, 2))


def test_each_corruption_does_what_it_says_and_gets_stronger():
    img = _img()
    f = img.astype(float)
    mean = [corrupt(img, "brightness", l, 0).mean() for l in (1, 2, 3)]
    assert mean[0] < mean[1] < mean[2] and mean[0] > f.mean()
    std = [corrupt(img, "contrast", l, 0).std() for l in (1, 2, 3)]
    assert std[0] > std[1] > std[2] and std[0] < f.std()
    dev = [np.abs(corrupt(img, "noise", l, 0).astype(float) - f).mean() for l in (1, 2, 3)]
    assert dev[0] < dev[1] < dev[2]
    hf = lambda x: np.abs(np.diff(x.astype(float), axis=1)).mean()    # high-frequency energy
    h = [hf(corrupt(img, "blur", l, 0)) for l in (1, 2, 3)]
    assert h[0] > h[1] > h[2] and h[0] < hf(img)


def test_conditions_and_registered_severities():
    assert len(CONDITIONS) == 13 and CONDITIONS[0] == ("clean", 0)
    assert SEVERITIES == {"brightness": [25, 50, 75], "contrast": [0.7, 0.5, 0.3],
                          "noise": [10, 20, 40], "blur": [1, 2, 3]}   # frozen in docs/protocol.md


def test_patient_subset_keeps_whole_patients():
    import pandas as pd
    df = pd.DataFrame({"patient_id": np.repeat(np.arange(100), 3), "x": 1})
    sub = patient_subset(df, 50, seed=0)
    assert len(sub) >= 50 and len(sub) < 50 + 3
    assert (sub.groupby("patient_id").size() == 3).all()
    assert patient_subset(df, 50, seed=0).index.equals(sub.index)
