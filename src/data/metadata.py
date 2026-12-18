"""Load NIH ChestX-ray14 metadata and the official image lists."""
from pathlib import Path

import pandas as pd

# NIH's name for pleural effusion is "Effusion". Labels are pipe-separated tokens,
# so we match whole tokens (never substrings).
FINDINGS = ["Effusion", "Atelectasis", "Cardiomegaly"]

COLUMNS = ["image", "labels", "followup", "patient_id", "age", "sex",
           "view", "w", "h", "px_x", "px_y"]


def load_metadata(data_dir="data/nih") -> pd.DataFrame:
    """One row per image, with a 0/1 column for each target finding.

    The raw header has commas inside bracketed names, which yields 11 columns;
    we keep the first 11 and rename them.
    """
    d = Path(data_dir)
    csv_path = next(d.glob("Data_Entry_2017*.csv"))
    df = pd.read_csv(csv_path).iloc[:, :11]
    df.columns = COLUMNS
    tokens = df["labels"].str.split("|")
    for f in FINDINGS:
        df[f] = tokens.apply(lambda t, f=f: int(f in t))
    return df


def read_image_list(path) -> set:
    return set(Path(path).read_text().split())
