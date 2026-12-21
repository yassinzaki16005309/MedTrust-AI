"""Controlled image corruptions, applied to the cached 256 px uint8 image BEFORE cropping.

These are controlled corruption experiments on one hospital's data. They are NOT evidence
about cross-hospital generalization. The severities below are FIXED in advance
(see docs/protocol.md); they were picked to be clearly visible but not destructive.
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

SEVERITIES = {
    "brightness": [25, 50, 75],      # additive shift on the 0-255 scale (brighter)
    "contrast":   [0.7, 0.5, 0.3],   # scale around the image mean (lower contrast)
    "noise":      [10, 20, 40],      # Gaussian noise sigma on the 0-255 scale
    "blur":       [1, 2, 3],         # Gaussian blur radius in pixels (at 256 px)
}
KINDS = list(SEVERITIES)
CONDITIONS = [("clean", 0)] + [(k, lvl) for k in KINDS for lvl in (1, 2, 3)]


def condition_name(kind, level):
    return "clean" if kind == "clean" else f"{kind}{level}"


def corrupt(img: np.ndarray, kind: str, level: int, seed: int) -> np.ndarray:
    """img: (H, W) uint8. level in {1,2,3}. Deterministic given (kind, level, seed)."""
    p = SEVERITIES[kind][level - 1]
    if kind == "blur":
        return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(p)))
    x = img.astype(np.float32)
    if kind == "brightness":
        x = x + p
    elif kind == "contrast":
        m = x.mean()
        x = m + p * (x - m)
    elif kind == "noise":
        x = x + np.random.default_rng([int(seed), int(level)]).normal(0.0, p, x.shape)
    else:
        raise ValueError(f"unknown corruption {kind}")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def make_corruption(kind: str, level: int):
    """Return fn(img, row_index) -> corrupted img, or None for 'clean'."""
    if kind == "clean":
        return None
    return lambda img, row: corrupt(img, kind, level, seed=row)


def patient_subset(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Random set of WHOLE patients totalling at least n images (keeps patient-level bootstrap valid)."""
    rng = np.random.default_rng(seed)
    patients = np.sort(df["patient_id"].unique())
    rng.shuffle(patients)
    counts = df.groupby("patient_id").size()
    chosen, total = [], 0
    for pid in patients:
        chosen.append(pid)
        total += counts[pid]
        if total >= n:
            break
    return df[df["patient_id"].isin(chosen)]
