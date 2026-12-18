"""Create the patient-level splits and write data/splits.csv + docs/splits_summary.txt.

Run from the repo root:  python scripts\\make_splits.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

import pandas as pd

from src.data.metadata import load_metadata, read_image_list
from src.data.splits import make_splits, summarize

SEED = 42
D = Path("data/nih")

df = load_metadata(D)
tv = read_image_list(D / "train_val_list.txt")
te = read_image_list(D / "test_list.txt")
out = make_splits(df, tv, te, seed=SEED)

Path("data").mkdir(exist_ok=True)
out[["image", "patient_id", "split"]].to_csv("data/splits.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
text = f"Split seed: {SEED}\n\n{summarize(out).to_string()}\n"
print(text)
Path("docs").mkdir(exist_ok=True)
Path("docs/splits_summary.txt").write_text(text)
