"""Patient-level splits.

Official NIH test list  -> "test_shift"  (different base rates / view mix than train_val)
Official train_val list -> train / val / cal / test_iid, split BY PATIENT.

Every image of a patient lands in exactly one split, so there is no patient leakage.
Patients are stratified on "has any Cardiomegaly image" because it is the rarest finding.
"""
import numpy as np
import pandas as pd

from .metadata import FINDINGS

FRACTIONS = {"train": 0.70, "val": 0.10, "cal": 0.10, "test_iid": 0.10}
SPLIT_ORDER = ["train", "val", "cal", "test_iid", "test_shift"]


def assign_patient_splits(patients: pd.DataFrame, fractions: dict, seed: int) -> dict:
    """patients: columns [patient_id, stratum]. Returns {patient_id: split_name}."""
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    names = list(fractions)
    cum = np.cumsum([fractions[n] for n in names])
    mapping = {}
    for _, group in patients.groupby("stratum", sort=True):
        ids = np.sort(group["patient_id"].to_numpy())  # sort first -> deterministic
        rng.shuffle(ids)
        bounds = np.round(cum * len(ids)).astype(int)
        bounds[-1] = len(ids)
        start = 0
        for name, stop in zip(names, bounds):
            for pid in ids[start:stop]:
                mapping[pid] = name
            start = stop
    return mapping


def make_splits(df: pd.DataFrame, train_val_images: set, test_images: set,
                seed: int = 42, fractions: dict = FRACTIONS) -> pd.DataFrame:
    """Return df (only listed images) with a 'split' column."""
    if train_val_images & test_images:
        raise ValueError("official lists share images")
    tv = df[df["image"].isin(train_val_images)]
    te = df[df["image"].isin(test_images)]
    if len(tv) + len(te) != len(df):
        raise ValueError("some images are in neither official list")
    shared = set(tv["patient_id"]) & set(te["patient_id"])
    if shared:
        raise ValueError(f"{len(shared)} patients appear in both official lists")

    patients = (tv.groupby("patient_id")["Cardiomegaly"].max()
                  .rename("stratum").reset_index())
    mapping = assign_patient_splits(patients, fractions, seed)
    out = pd.concat([
        tv.assign(split=tv["patient_id"].map(mapping)),
        te.assign(split="test_shift"),
    ], ignore_index=True)
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Images, patients, finding prevalence and AP share per split."""
    g = df.groupby("split")
    table = pd.DataFrame({
        "images": g.size(),
        "patients": g["patient_id"].nunique(),
        "AP_share": g["view"].apply(lambda v: (v == "AP").mean()),
    })
    for f in FINDINGS:
        table[f + "_pos"] = g[f].sum()
        table[f + "_prev"] = g[f].mean()
    return table.reindex(SPLIT_ORDER).round(3)
