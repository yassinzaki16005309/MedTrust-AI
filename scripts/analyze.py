"""Analysis of exported logits (CPU only). Implements docs/protocol.md.

  python scripts/analyze.py --export-dir experiments/exports/seed0 --out reports/seed0

Writes CSV tables and figures to --out. T, the F1 threshold and the abstention thresholds
are fitted on the CAL split only and applied unchanged everywhere else.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

from src.analysis import metrics as M
from src.robustness.corruptions import CONDITIONS, condition_name

PRIMARY = ["auroc", "ece_raw", "ece_T", "brier_raw", "brier_T", "error_rate"]


def load(export_dir, name):
    d = np.load(Path(export_dir) / f"{name}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def subset(d, mask):
    out = {}
    for k, v in d.items():
        out[k] = v[:, mask] if k == "logits_mc" else (v[mask] if getattr(v, "ndim", 0) >= 1 and len(v) == len(mask) else v)
    return out


def fit_on_cal(cal, findings):
    fits = {}
    for j, f in enumerate(findings):
        z, y = cal["logits_det"][:, j].astype(np.float64), cal["labels"][:, j].astype(float)
        thr = M.f1_threshold(z, y)
        sc = M.uncertainty_scores(z, cal["logits_mc"][:, :, j].astype(np.float64), thr)
        fits[f] = {"T": M.fit_temperature(z, y), "thr": thr, "cal_thr": M.abstention_thresholds(sc)}
    return fits


def finding_arrays(d, j):
    return (d["logits_det"][:, j].astype(np.float64), d["labels"][:, j].astype(float),
            d["logits_mc"][:, :, j].astype(np.float64))


def stats_with_ci(d, j, fit, B, seed):
    z, y, zmc = finding_arrays(d, j)
    fn = lambda i: M.finding_stats(z[i], y[i], zmc[:, i], fit["T"], fit["thr"], fit["cal_thr"])
    point = fn(np.arange(len(z)))
    reps = M.bootstrap_stats(fn, d["patient_id"], B, seed) if B > 0 else None
    return point, reps


def evaluate(d, findings, fits, B, seed, tag, rows, keep=None):
    """Append rows (tag, finding, metric, value, lo, hi). Returns replicate lists for paired tests."""
    all_reps = {}
    for j, f in enumerate(findings):
        point, reps = stats_with_ci(d, j, fits[f], B, seed)
        all_reps[f] = (point, reps)
        for k, v in point.items():
            if keep is not None and k not in keep:
                continue
            lo, hi = M.percentile_ci(reps, k) if reps else (np.nan, np.nan)
            rows.append({**tag, "finding": f, "metric": k, "value": v, "ci_lo": lo, "ci_hi": hi})
    return all_reps


def paired_tests(reps_by_finding, tag, rows):
    for f, (point, reps) in reps_by_finding.items():
        if not reps:
            continue
        tests = [("H1_ece", "ece_T", "ece_raw"), ("H1_brier", "brier_T", "brier_raw"),
                 ("H1_auroc_unchanged", "auroc", "auroc")]
        for s in ("entropy", "mi", "var", "margin"):
            tests.append((f"H2_{s}_vs_conf", f"ed_auroc_{s}", "ed_auroc_conf"))
            tests.append((f"H3_{s}_vs_conf", f"aurc_{s}", "aurc_conf"))
        for name, a, b in tests:
            lo, hi = M.paired_diff_ci(reps, reps, a, b)
            rows.append({**tag, "finding": f, "test": name, "diff": point[a] - point[b],
                         "ci_lo": lo, "ci_hi": hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})


def plot_reliability(d, findings, fits, path):
    fig, axes = plt.subplots(2, len(findings), figsize=(4.2 * len(findings), 7), squeeze=False)
    for j, f in enumerate(findings):
        z, y, _ = finding_arrays(d, j)
        for r, (name, p) in enumerate([("raw", expit(z)), (f"T={fits[f]['T']:.2f}", expit(z / fits[f]["T"]))]):
            b = M.reliability_bins(p, y)
            ax = axes[r, j]
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.plot(b[:, 0], b[:, 1], "o-")
            ax.set_title(f"{f} ({name}), ECE={M.ece(p, y):.3f}")
            ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed frequency")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_risk_coverage(d, findings, fits, path):
    fig, axes = plt.subplots(1, len(findings), figsize=(4.4 * len(findings), 3.8), squeeze=False)
    for j, f in enumerate(findings):
        z, y, zmc = finding_arrays(d, j)
        sc = M.uncertainty_scores(z, zmc, fits[f]["thr"])
        err = (z >= fits[f]["thr"]) != (y == 1)
        for s in ("conf", "entropy", "mi", "margin"):
            cov, risk = M.risk_coverage(sc[s], err)
            axes[0, j].plot(cov, risk, label=f"{s} (AURC {M.aurc(sc[s], err):.3f})")
        axes[0, j].set_title(f); axes[0, j].set_xlabel("coverage"); axes[0, j].set_ylabel("selective risk (error rate)")
        axes[0, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_corruptions(df, findings, path):
    kinds = ["brightness", "contrast", "noise", "blur"]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), squeeze=False)
    for r, (metric, label) in enumerate([("auroc", "AUROC"), ("ece_T", "ECE (after T from cal)"), ("mean_unc_mi", "mean MI")]):
        for c, kind in enumerate(kinds):
            ax = axes[r, c]
            for f in findings:
                sub = df[(df.finding == f) & (df.metric == metric)]
                xs, ys = [0], [sub[sub.condition == "clean"].value.iloc[0]]
                for lvl in (1, 2, 3):
                    row = sub[sub.condition == f"{kind}{lvl}"].iloc[0]
                    xs.append(lvl); ys.append(row.value)
                ax.plot(xs, ys, "o-", label=f)
            ax.set_title(f"{kind}: {label}"); ax.set_xlabel("severity (0 = clean)")
            if r == 0 and c == 0:
                ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(export_dir, out, B=1000, B_corr=200, seed=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cal = load(export_dir, "cal__clean")
    findings = [str(x) for x in cal["findings"]]
    fits = fit_on_cal(cal, findings)
    pd.DataFrame([{"finding": f, "T": v["T"], "f1_threshold_logit": v["thr"]} for f, v in fits.items()]
                 ).to_csv(out / "cal_fits.csv", index=False)
    print("Fitted on cal:", {f: (round(v["T"], 3), round(v["thr"], 3)) for f, v in fits.items()})

    rows, prows = [], []
    for split in ("test_iid", "test_shift"):
        d = load(export_dir, f"{split}__clean")
        for view in ("all", "AP", "PA"):
            sub = d if view == "all" else subset(d, d["view"] == view)
            tag = {"split": split, "view": view}
            reps = evaluate(sub, findings, fits, B, seed, tag, rows)
            if view == "all":
                paired_tests(reps, tag, prows)
        if split == "test_iid":
            plot_reliability(d, findings, fits, out / "reliability_test_iid.png")
            plot_risk_coverage(d, findings, fits, out / "risk_coverage_test_iid.png")
        else:
            plot_reliability(d, findings, fits, out / "reliability_test_shift.png")
            plot_risk_coverage(d, findings, fits, out / "risk_coverage_test_shift.png")
    pd.DataFrame(rows).to_csv(out / "metrics_clean.csv", index=False)
    pd.DataFrame(prows).to_csv(out / "paired_tests.csv", index=False)

    # corruptions: compare with the clean version of the SAME images
    crow = []
    has_corr = (Path(export_dir) / "test_iid__brightness1.npz").exists()
    if not has_corr:
        print("No corruption exports in this folder (expected for extra seeds): skipping corruption analysis.")
    corr_keep = PRIMARY + ["auroc_mcmean", "ed_auroc_conf", "ed_auroc_mi", "ed_auroc_entropy", "aurc_conf", "aurc_mi",
                           "mean_unc_conf", "mean_unc_mi", "mean_unc_entropy"]
    clean_full = load(export_dir, "test_iid__clean")
    for kind, level in (CONDITIONS if has_corr else []):
        name = condition_name(kind, level)
        d = load(export_dir, "test_iid__clean" if kind == "clean" else f"test_iid__{name}")
        if kind == "clean":                                    # restrict to the corruption subset
            ref = load(export_dir, "test_iid__brightness1")
            d = subset(clean_full, np.isin(clean_full["image"], ref["image"]))
        evaluate(d, findings, fits, B_corr, seed, {"condition": name}, crow, keep=corr_keep)
    cdf = pd.DataFrame(crow)
    cdf.to_csv(out / "metrics_corruptions.csv", index=False)
    if len(cdf):
        plot_corruptions(cdf, findings, out / "corruptions.png")

    m = pd.DataFrame(rows)
    print("\nKey results (test_iid, all views):")
    print(m[(m.split == "test_iid") & (m.view == "all") & m.metric.isin(PRIMARY + ["ed_auroc_conf", "ed_auroc_mi", "aurc_conf", "aurc_mi"])]
          .pivot(index="metric", columns="finding", values="value").round(4).to_string())
    print("\nWrote:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--B-corr", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.export_dir, a.out, a.B, a.B_corr, a.seed)
