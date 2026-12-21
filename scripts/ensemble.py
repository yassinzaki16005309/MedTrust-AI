"""Follow-up A: deep ensemble of seeds 0-2 (pre-registered in docs/protocol.md, Addendum A).

  python scripts/ensemble.py            # writes reports/ensemble/

Ensemble probability = mean of the members' probabilities; z = logit of that mean. The members'
logits serve as the "samples" for entropy / MI / variance, so the metric code is the same as for MC Dropout.
T, the F1 threshold and abstention thresholds are fitted on cal only. Runs on CPU (about 10 silent minutes).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import analyze  # noqa: E402  (scripts/analyze.py)
from src.analysis import metrics as M

ALIGN_KEYS = ("image", "patient_id", "labels", "view")


def load_members(export_root, seeds, split):
    ds = [analyze.load(Path(export_root) / f"seed{s}", f"{split}__clean") for s in seeds]
    for k in ALIGN_KEYS:
        for s, d in zip(seeds[1:], ds[1:]):
            if not np.array_equal(ds[0][k], d[k]):
                raise ValueError(f"{split}: '{k}' of seed {s} does not match seed {seeds[0]}; refusing to average")
    return ds


def ensemble_export(ds):
    z = np.stack([d["logits_det"].astype(np.float64) for d in ds])          # (M, N, 3)
    p = np.clip(expit(z).mean(0), 1e-7, 1 - 1e-7)
    out = {k: ds[0][k] for k in ALIGN_KEYS + ("findings",)}
    out["logits_det"], out["logits_mc"] = logit(p), z
    return out


def verdict(diff, lo, hi, want_positive):
    if not (lo > 0 or hi < 0):
        return "n.s."
    return "supports" if (diff > 0) == want_positive else "OPPOSITE"


def main(export_root="experiments/exports", seeds=(0, 1, 2), out="reports/ensemble", B=1000, seed=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds)
    ens, single = {}, {}
    for split in ("cal", "test_iid", "test_shift"):
        members = load_members(export_root, seeds, split)
        ens[split], single[split] = ensemble_export(members), members[0]
    findings = [str(f) for f in ens["cal"]["findings"]]
    fits_e = analyze.fit_on_cal(ens["cal"], findings)
    fits_s = analyze.fit_on_cal(single["cal"], findings)
    print("Ensemble fitted on cal (T, threshold):", {f: (round(v["T"], 3), round(v["thr"], 3)) for f, v in fits_e.items()}, flush=True)

    rows, tests = [], []
    for split in ("test_iid", "test_shift"):
        re_ = analyze.evaluate(ens[split], findings, fits_e, B, seed, {"model": "ensemble", "split": split}, rows)
        rs_ = analyze.evaluate(single[split], findings, fits_s, B, seed, {"model": f"seed{seeds[0]}", "split": split}, rows)
        for f in findings:
            (pe, be), (ps, bs) = re_[f], rs_[f]
            # A1: within the ensemble (same errors), MI vs confidence; var exploratory. (Entropy of the ensemble
            # mean is a monotone function of the ensemble confidence, so it ranks identically and is not tested.)
            for s in ("mi", "var"):
                for name, a, b, up in ((f"A1_ed_auroc_{s}_vs_conf", f"ed_auroc_{s}", "ed_auroc_conf", True),
                                       (f"A1_aurc_{s}_vs_conf", f"aurc_{s}", "aurc_conf", False)):
                    lo, hi = M.paired_diff_ci(be, be, a, b)
                    d = pe[a] - pe[b]
                    tests.append({"split": split, "finding": f, "test": name, "diff": d, "ci_lo": lo, "ci_hi": hi,
                                  "confirmatory": s == "mi", "verdict": verdict(d, lo, hi, up)})
            # A2: ensemble vs single model on the SAME resampled patients (identical patient_id arrays)
            for name, key, up, conf in (("A2_aurc_conf", "aurc_conf", False, True), ("A2_auroc", "auroc", True, False),
                                        ("A2_ece_T", "ece_T", False, False), ("A2_brier_T", "brier_T", False, False)):
                lo, hi = M.paired_diff_ci(be, bs, key)
                d = pe[key] - ps[key]
                tests.append({"split": split, "finding": f, "test": name, "diff": d, "ci_lo": lo, "ci_hi": hi,
                              "confirmatory": conf, "verdict": verdict(d, lo, hi, up)})
        print(f"{split} done", flush=True)

    m = pd.DataFrame(rows); t = pd.DataFrame(tests)
    m.to_csv(out / "ensemble_metrics.csv", index=False); t.to_csv(out / "addendum_tests.csv", index=False)
    pd.DataFrame([{"finding": f, "T": v["T"], "f1_threshold_logit": v["thr"]} for f, v in fits_e.items()]
                 ).to_csv(out / "ensemble_cal_fits.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== Pre-registered tests (Addendum A). diff = first - second; 'OPPOSITE' = significant, wrong direction ===")
    print(t.round(4).to_string(index=False))
    keys = ["auroc", "ece_T", "ed_auroc_conf", "ed_auroc_mi", "aurc_conf", "aurc_mi"]
    print("\n=== Descriptive: ensemble vs single model (seed-0 MI = MC Dropout; ensemble MI = member disagreement) ===")
    print(m[m.metric.isin(keys)].pivot_table(index=["split", "finding", "metric"], columns="model", values="value").round(4).to_string())
    print("\nWrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    main(B=a.B)
