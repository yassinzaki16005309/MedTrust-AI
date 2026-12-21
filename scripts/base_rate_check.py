"""EXPLORATORY, post-hoc (protocol E1): does the model's average predicted probability track the
true base rate in each split and view? A large gap on test_shift points to a prior (base-rate)
shift, which temperature scaling cannot correct.

  python scripts/base_rate_check.py --seed 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.special import expit


def main(seed=0, out=None):
    exp = Path(f"experiments/exports/seed{seed}")
    T = pd.read_csv(f"reports/seed{seed}/cal_fits.csv").set_index("finding")["T"]
    rows = []
    for split in ("cal", "test_iid", "test_shift"):
        d = np.load(exp / f"{split}__clean.npz")
        findings = [str(f) for f in d["findings"]]
        for view in ("all", "AP", "PA"):
            m = np.ones(len(d["view"]), bool) if view == "all" else d["view"] == view
            for j, f in enumerate(findings):
                z, y = d["logits_det"][m, j].astype(float), d["labels"][m, j]
                rows.append({"split": split, "view": view, "finding": f, "n": int(m.sum()),
                             "prevalence": y.mean(), "mean_p_raw": expit(z).mean(),
                             "mean_p_T": expit(z / T[f]).mean()})
    df = pd.DataFrame(rows)
    df["gap_T"] = df.mean_p_T - df.prevalence
    out = Path(out or f"reports/seed{seed}/base_rate_check.csv")
    df.round(4).to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print("\ngap_T < 0: the model predicts the finding less often than it occurs (underestimates the base rate).")
    print("Wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
