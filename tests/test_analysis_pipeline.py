import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.robustness.corruptions import CONDITIONS, condition_name

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).resolve().parent.parent / "scripts" / "analyze.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

F = ["Effusion", "Atelectasis", "Cardiomegaly"]


def fake(rng, n, name, images=None, shift=0.0, noise=1.0, K=6):
    pid = np.repeat(np.arange(n // 3 + 1), 3)[:n] + (100000 if "shift" in name else 0)
    z_true = rng.normal(-1, 2, (n, 3))
    y = (rng.random((n, 3)) < 1 / (1 + np.exp(-z_true))).astype(np.float32)
    z = (2.0 * z_true + shift + rng.normal(0, noise, (n, 3))).astype(np.float32)         # overconfident model
    mc = (z[None] + rng.normal(0, 1, (K, n, 3))).astype(np.float32)
    return dict(image=np.array(images if images is not None else [f"{name}_{i}.png" for i in range(n)]),
                patient_id=pid, view=np.where(rng.random(n) < 0.5, "AP", "PA"), labels=y,
                logits_det=z, logits_mc=mc, k=np.array(K), findings=np.array(F))


def test_end_to_end_on_fake_exports(tmp_path):
    rng = np.random.default_rng(0)
    exp = tmp_path / "exp"; exp.mkdir()
    np.savez(exp / "cal__clean.npz", **fake(rng, 900, "cal"))
    iid = fake(rng, 900, "test_iid")
    np.savez(exp / "test_iid__clean.npz", **iid)
    np.savez(exp / "test_shift__clean.npz", **fake(rng, 1200, "test_shift", shift=0.5))
    sub = np.arange(0, 300)                                    # corruption subset = first 300 images (whole patients)
    for kind, level in CONDITIONS[1:]:
        d = fake(rng, 300, "c", images=iid["image"][sub], noise=1.0 + 0.5 * level)
        d["patient_id"] = iid["patient_id"][sub]
        np.savez(exp / f"test_iid__{condition_name(kind, level)}.npz", **d)

    out = tmp_path / "out"
    analyze.main(exp, out, B=15, B_corr=8, seed=0)

    for f in ["cal_fits.csv", "metrics_clean.csv", "paired_tests.csv", "metrics_corruptions.csv",
              "reliability_test_iid.png", "risk_coverage_test_iid.png", "corruptions.png"]:
        assert (out / f).exists(), f
    fits = pd.read_csv(out / "cal_fits.csv")
    assert (fits["T"] > 1.2).all()                              # the fake model is overconfident, T must exceed 1
    m = pd.read_csv(out / "metrics_clean.csv")
    g = lambda met: m[(m.split == "test_iid") & (m.view == "all") & (m.metric == met)].set_index("finding").value
    assert (g("ece_T") < g("ece_raw")).all()                    # temperature scaling helped
    pt = pd.read_csv(out / "paired_tests.csv")
    au = pt[pt.test == "H1_auroc_unchanged"]
    assert (au["diff"].abs() < 1e-12).all()                     # T cannot change AUROC
    c = pd.read_csv(out / "metrics_corruptions.csv")
    assert set(c.condition) == {condition_name(k, l) for k, l in CONDITIONS}


def test_runs_without_corruption_exports(tmp_path):
    """Extra seeds are exported with --no-corruptions; analysis must still finish."""
    rng = np.random.default_rng(1)
    exp = tmp_path / "exp"; exp.mkdir()
    for name, n in [("cal", 600), ("test_iid", 600), ("test_shift", 600)]:
        np.savez(exp / f"{name}__clean.npz", **fake(rng, n, name))
    out = tmp_path / "out"
    analyze.main(exp, out, B=5, B_corr=5, seed=0)
    assert (out / "paired_tests.csv").exists() and (out / "metrics_clean.csv").exists()
    assert not (out / "corruptions.png").exists()
