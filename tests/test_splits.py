from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.metadata import FINDINGS, load_metadata, read_image_list
from src.data.splits import FRACTIONS, make_splits

DATA = Path("data/nih")


def _synthetic(n_patients=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, n_patients + 1):
        for k in range(int(rng.integers(1, 6))):
            rows.append({"image": f"{pid:08d}_{k:03d}.png", "patient_id": pid,
                         "view": "PA", "Effusion": int(rng.random() < .1),
                         "Atelectasis": int(rng.random() < .1),
                         "Cardiomegaly": int(rng.random() < .05)})
    df = pd.DataFrame(rows)
    test_pat = set(range(1, n_patients + 1, 8))
    is_test = df["patient_id"].isin(test_pat)
    return df, set(df.loc[~is_test, "image"]), set(df.loc[is_test, "image"])


def _check_no_leakage(out):
    n_splits_per_patient = out.groupby("patient_id")["split"].nunique()
    assert (n_splits_per_patient == 1).all()


def test_synthetic_no_leakage_and_coverage():
    df, tv, te = _synthetic()
    out = make_splits(df, tv, te, seed=1)
    _check_no_leakage(out)
    assert len(out) == len(df) and out["image"].is_unique
    assert set(out.loc[out["split"] == "test_shift", "image"]) == te


def test_synthetic_deterministic_and_seed_sensitive():
    df, tv, te = _synthetic()
    a = make_splits(df, tv, te, seed=1)
    b = make_splits(df, tv, te, seed=1)
    c = make_splits(df, tv, te, seed=2)
    assert a["split"].tolist() == b["split"].tolist()
    assert a["split"].tolist() != c["split"].tolist()


def test_synthetic_patient_fractions():
    df, tv, te = _synthetic(n_patients=2000)
    out = make_splits(df, tv, te, seed=3)
    tv_out = out[out["split"] != "test_shift"]
    share = tv_out.groupby("split")["patient_id"].nunique() / tv_out["patient_id"].nunique()
    for name, frac in FRACTIONS.items():
        assert abs(share[name] - frac) < 0.01


def test_overlapping_official_lists_are_rejected():
    df, tv, te = _synthetic()
    bad_te = te | {next(iter(tv))}
    with pytest.raises(ValueError):
        make_splits(df, tv, bad_te)


@pytest.mark.skipif(not DATA.exists(), reason="NIH data not present")
def test_real_data_splits():
    df = load_metadata(DATA)
    tv = read_image_list(DATA / "train_val_list.txt")
    te = read_image_list(DATA / "test_list.txt")
    out = make_splits(df, tv, te, seed=42)
    _check_no_leakage(out)
    assert len(out) == len(df) == 112120
    # official lists are reproduced exactly
    assert set(out.loc[out["split"] == "test_shift", "image"]) == te
    assert set(out.loc[out["split"] != "test_shift", "image"]) == tv
    # every target finding has positives in every split
    for f in FINDINGS:
        assert (out.groupby("split")[f].sum() > 0).all()
