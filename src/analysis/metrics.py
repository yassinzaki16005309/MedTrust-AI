"""Pure-numpy metrics for calibration, uncertainty and selective prediction (see docs/protocol.md).

Conventions: z = logit of the positive class from the deterministic pass; y in {0,1};
zmc = (K, N) Monte-Carlo-dropout logits; a HIGHER uncertainty score means LESS certain.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import rankdata

EPS = 1e-12
COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.5)
SCORE_NAMES = ("conf", "entropy", "mi", "var", "margin")  # margin = exploratory addition (see protocol)


def auroc(score, label):
    """Rank-based AUROC (ties averaged). NaN when only one class is present."""
    label = np.asarray(label).astype(bool)
    n_pos, n_neg = label.sum(), (~label).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(score)
    return (r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def bce_with_logits(z, y):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_temperature(z, y):
    """Single temperature T>0 minimising BCE of sigmoid(z/T) (optimising log T)."""
    res = minimize_scalar(lambda lt: bce_with_logits(z / np.exp(lt), y), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def f1_threshold(z, y):
    """Logit threshold maximising F1 (predict positive when z >= threshold)."""
    order = np.argsort(-z, kind="stable")
    zs, ys = z[order], y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(z) + 1)
    f1 = 2 * tp / (k + ys.sum())
    return float(zs[int(np.argmax(f1))])


def binary_entropy(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def ece(p, y, n_bins=15, scheme="width"):
    """Classwise ECE on the positive-class probability. scheme: 'width' or 'mass'."""
    n = len(p)
    if scheme == "width":
        b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    else:
        b = np.minimum((np.argsort(np.argsort(p, kind="stable"), kind="stable") * n_bins) // n, n_bins - 1)
    total = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            total += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability_bins(p, y, n_bins=15):
    """(mean predicted, observed frequency, count) per equal-width bin, for plotting."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = [(p[b == i].mean(), y[b == i].mean(), int((b == i).sum())) for i in range(n_bins) if (b == i).any()]
    return np.array(rows)


def uncertainty_scores(z, zmc, thr):
    p = expit(z)
    pk = expit(zmc)
    pm = pk.mean(0)
    h = binary_entropy(pm)
    return {
        "conf": 1.0 - np.maximum(p, 1 - p),                 # baseline: 1 - max(p, 1-p), deterministic pass
        "entropy": h,                                       # predictive entropy of the MC mean
        "mi": h - binary_entropy(pk).mean(0),               # mutual information (BALD)
        "var": pk.var(0),                                   # variance of MC probabilities
        "margin": -np.abs(z - thr),                         # exploratory: distance to the decision threshold
    }


def risk_coverage(score, err):
    """Return coverage, selective risk arrays (accept the most certain first)."""
    order = np.argsort(score, kind="stable")
    e = err[order].astype(float)
    n = len(e)
    return np.arange(1, n + 1) / n, np.cumsum(e) / np.arange(1, n + 1)


def aurc(score, err):
    cov, risk = risk_coverage(score, err)
    cov = np.r_[0.0, cov]
    risk = np.r_[risk[0], risk]
    return float(np.sum(np.diff(cov) * (risk[1:] + risk[:-1]) / 2))


def abstention_thresholds(cal_scores, coverages=COVERAGES):
    """Per score, the cal-set quantile that targets each coverage (accept score <= threshold)."""
    return {s: {c: float(np.quantile(v, c)) for c in coverages} for s, v in cal_scores.items()}


def finding_stats(z, y, zmc, T, thr, cal_thr):
    """Every metric for one finding on one (sub)set. y float 0/1."""
    y = y.astype(float)
    p, pT = expit(z), expit(z / T)
    pm = expit(zmc).mean(0)
    pred = z >= thr
    err = pred != (y == 1)
    tp = float(np.sum(pred & (y == 1)))
    prec = tp / max(pred.sum(), 1)
    rec = tp / max((y == 1).sum(), 1)
    out = {
        "auroc": auroc(z, y), "auroc_mcmean": auroc(pm, y),
        "f1": 2 * prec * rec / max(prec + rec, EPS), "precision": prec, "recall": rec,
        "prevalence": float(y.mean()), "error_rate": float(err.mean()),
        "brier_raw": float(np.mean((p - y) ** 2)), "brier_T": float(np.mean((pT - y) ** 2)),
        "brier_mcmean": float(np.mean((pm - y) ** 2)),
        "ece_raw": ece(p, y), "ece_T": ece(pT, y), "ece_mcmean": ece(pm, y),
        "ece_mass_raw": ece(p, y, scheme="mass"), "ece_mass_T": ece(pT, y, scheme="mass"),
    }
    sc = uncertainty_scores(z, zmc, thr)
    for s in SCORE_NAMES:
        out[f"ed_auroc_{s}"] = auroc(sc[s], err)
        out[f"aurc_{s}"] = aurc(sc[s], err)
        out[f"mean_unc_{s}"] = float(sc[s].mean())
        for c in COVERAGES:
            acc = sc[s] <= cal_thr[s][c]
            out[f"cov_{s}_{c}"] = float(acc.mean())
            out[f"risk_{s}_{c}"] = float(err[acc].mean()) if acc.any() else np.nan
    return out


def patient_bootstrap_indices(patient_ids, B, seed=0):
    """Yield B index arrays, each from resampling whole patients with replacement."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(patient_ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    n_pat = len(counts)
    for _ in range(B):
        pick = rng.integers(0, n_pat, n_pat)
        yield np.concatenate([order[starts[p]:starts[p] + counts[p]] for p in pick])


def bootstrap_stats(fn, patient_ids, B, seed=0):
    """fn(idx) -> dict of scalars. Returns list of dicts (one per replicate)."""
    return [fn(idx) for idx in patient_bootstrap_indices(patient_ids, B, seed)]


def percentile_ci(reps, key):
    v = np.array([r[key] for r in reps], float)
    if np.isnan(v).all():
        return np.nan, np.nan
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def paired_diff_ci(reps_a, reps_b, key_a, key_b=None):
    """CI of stat_a - stat_b over the SAME resamples (paired)."""
    key_b = key_b or key_a
    d = np.array([a[key_a] - b[key_b] for a, b in zip(reps_a, reps_b)], float)
    return tuple(np.nanpercentile(d, [2.5, 97.5]))
