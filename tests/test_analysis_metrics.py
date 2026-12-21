import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.analysis import metrics as M


def test_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=500), 1)
    y = (rng.random(500) < 0.3).astype(int)
    assert abs(M.auroc(s, y) - roc_auc_score(y, s)) < 1e-12
    assert np.isnan(M.auroc(s, np.zeros(500)))


def test_temperature_recovers_known_value_and_keeps_ranking():
    rng = np.random.default_rng(1)
    z_true = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < expit(z_true)).astype(float)
    z_over = 3.0 * z_true                       # overconfident by a factor 3
    T = M.fit_temperature(z_over, y)
    assert 2.7 < T < 3.3
    assert M.auroc(z_over / T, y) == M.auroc(z_over, y)
    assert M.ece(expit(z_over / T), y) < M.ece(expit(z_over), y)


def test_ece_known_values():
    y = np.array([1, 1, 0, 0] * 50, float)
    assert M.ece(np.full(200, 0.5), y) < 1e-12
    assert abs(M.ece(np.full(200, 0.9), y) - 0.4) < 1e-12
    assert abs(M.ece(np.full(200, 0.9), y, scheme="mass") - 0.4) < 1e-12


def test_f1_threshold_is_optimal():
    rng = np.random.default_rng(2)
    z = rng.normal(size=400)
    y = (z + rng.normal(0, 1, 400) > 1).astype(float)
    t = M.f1_threshold(z, y)
    def f1(th):
        p = z >= th
        tp = (p & (y == 1)).sum()
        return 2 * tp / (p.sum() + y.sum())
    assert f1(t) >= max(f1(c) for c in z) - 1e-12


def test_entropy_and_mutual_information():
    z = np.zeros(5)
    zmc_same = np.zeros((10, 5))
    sc = M.uncertainty_scores(z, zmc_same, 0.0)
    assert np.allclose(sc["mi"], 0, atol=1e-9) and np.allclose(sc["var"], 0)
    zmc_disagree = np.vstack([np.full((5, 5), 6.0), np.full((5, 5), -6.0)])   # samples disagree strongly
    sc = M.uncertainty_scores(z, zmc_disagree, 0.0)
    assert (sc["mi"] > 0.5).all() and (sc["entropy"] > 0.6).all() and (sc["var"] > 0.2).all()


def test_aurc_good_score_beats_random_and_perfect_is_zero():
    rng = np.random.default_rng(3)
    err = rng.random(2000) < 0.2
    perfect = err.astype(float) + rng.random(2000) * 0.01
    assert M.aurc(perfect, err) < M.aurc(rng.random(2000), err)
    assert abs(M.aurc(rng.random(2000), err) - err.mean()) < 0.02     # random: about the base error rate
    cov, risk = M.risk_coverage(perfect, err)
    assert risk[int(0.75 * 2000)] == 0.0 and cov[-1] == 1.0


def test_bootstrap_resamples_whole_patients_and_is_reproducible():
    pid = np.repeat(np.arange(30), 4)
    a = list(M.patient_bootstrap_indices(pid, 5, seed=1))
    b = list(M.patient_bootstrap_indices(pid, 5, seed=1))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    for idx in a:
        assert len(idx) == 120
        counts = np.bincount(pid[idx], minlength=30)
        assert set(counts) <= {0, 4, 8, 12, 16, 20, 24, 28, 32}        # multiples of a patient's 4 images


def test_finding_stats_runs_and_paired_ci_shapes():
    rng = np.random.default_rng(4)
    n = 600
    z = rng.normal(0, 2, n)
    y = (rng.random(n) < expit(z / 2)).astype(float)
    zmc = z + rng.normal(0, 1, (8, n))
    cal_scores = M.uncertainty_scores(z, zmc, 0.0)
    cal_thr = M.abstention_thresholds(cal_scores)
    st = M.finding_stats(z, y, zmc, 1.5, 0.0, cal_thr)
    assert 0 < st["auroc"] < 1 and 0 <= st["ece_raw"] <= 1
    assert abs(st["cov_conf_0.9"] - 0.9) < 0.02 and st["cov_conf_1.0"] == 1.0
    reps = M.bootstrap_stats(lambda i: M.finding_stats(z[i], y[i], zmc[:, i], 1.5, 0.0, cal_thr),
                             np.repeat(np.arange(150), 4), B=20)
    lo, hi = M.paired_diff_ci(reps, reps, "ece_T", "ece_raw")
    assert lo <= hi
