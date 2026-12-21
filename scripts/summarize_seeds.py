"""Compare the analysis of several seeds (run scripts/analyze.py on each seed first).

  python scripts/summarize_seeds.py --reports reports/seed0 reports/seed1 reports/seed2 --out reports/seeds_summary

Seed 0 is the pre-registered primary model; the other seeds only show run-to-run spread (protocol C4).
"""
import argparse
from pathlib import Path

import pandas as pd

KEY = ["auroc", "ece_raw", "ece_T", "brier_raw", "brier_T", "ed_auroc_conf", "ed_auroc_mi",
       "ed_auroc_entropy", "aurc_conf", "aurc_mi", "aurc_entropy"]
TESTS = ["H1_ece", "H1_brier", "H2_mi_vs_conf", "H3_mi_vs_conf",
         "H2_entropy_vs_conf", "H3_entropy_vs_conf", "H2_var_vs_conf", "H3_var_vs_conf",
         "H2_margin_vs_conf", "H3_margin_vs_conf"]


def verdict(row):
    """Direction-aware: H1/H3 want diff < 0 (lower is better), H2 wants diff > 0."""
    if not row.ci_excludes_0:
        return "n.s."
    want_positive = row.test.startswith("H2")
    return "supports" if (row["diff"] > 0) == want_positive else "OPPOSITE"


def main(reports, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    m, t = [], []
    for r in reports:
        seed = Path(r).name
        a = pd.read_csv(Path(r) / "metrics_clean.csv"); a["seed"] = seed; m.append(a)
        b = pd.read_csv(Path(r) / "paired_tests.csv"); b["seed"] = seed; t.append(b)
    m = pd.concat(m); t = pd.concat(t)
    m = m[(m.view == "all") & m.metric.isin(KEY)]
    wide = m.pivot_table(index=["split", "finding", "metric"], columns="seed", values="value")
    wide["mean"] = wide.mean(axis=1); wide["sd"] = wide.drop(columns="mean").std(axis=1)
    wide.round(4).to_csv(out / "metrics_by_seed.csv")
    t = t[t.test.isin(TESTS)].copy()
    t["verdict"] = t.apply(verdict, axis=1)
    v = t.pivot_table(index=["split", "finding", "test"], columns="seed", values="verdict", aggfunc="first")
    v.to_csv(out / "verdicts_by_seed.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    for split in ("test_iid", "test_shift"):
        print(f"\n=== {split}: metrics per seed (mean, sd) ===")
        print(wide.loc[split].round(4).to_string())
        print(f"\n=== {split}: paired-test verdicts per seed ('OPPOSITE' = CI excludes 0 in the wrong direction) ===")
        print(v.loc[split].to_string())
    print("\nWrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.reports, a.out)
