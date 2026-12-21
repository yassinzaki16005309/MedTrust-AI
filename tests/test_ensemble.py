import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("ensemble", Path(__file__).resolve().parent.parent / "scripts" / "ensemble.py")
ensemble = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ensemble)

F = ["Effusion", "Atelectasis", "Cardiomegaly"]


def write_members(root, rng, n=1200, shuffle_seed2=False):
    for split in ("cal", "test_iid", "test_shift"):
        pid = np.repeat(np.arange(n // 3), 3)
        z_true = rng.normal(-1.5, 2, (n, 3))
        y = (rng.random((n, 3)) < 1 / (1 + np.exp(-z_true))).astype(np.float32)
        base = dict(image=np.array([f"{split}_{i}.png" for i in range(n)]), patient_id=pid,
                    view=np.where(rng.random(n) < 0.5, "AP", "PA"), labels=y, findings=np.array(F), k=np.array(20))
        for s in range(3):
            z = (z_true + rng.normal(0, 2.0, (n, 3))).astype(np.float32)        # each member has its own large noise
            d = dict(base, logits_det=z, logits_mc=(z[None] + rng.normal(0, 0.5, (4, n, 3))).astype(np.float32))
            if shuffle_seed2 and s == 2 and split == "test_iid":
                d["image"] = d["image"][::-1].copy()
            p = Path(root) / f"seed{s}"; p.mkdir(parents=True, exist_ok=True)
            np.savez(p / f"{split}__clean.npz", **d)


def test_ensemble_runs_and_beats_single_member(tmp_path):
    write_members(tmp_path / "exp", np.random.default_rng(0))
    ensemble.main(export_root=tmp_path / "exp", out=tmp_path / "out", B=20)
    t = pd.read_csv(tmp_path / "out" / "addendum_tests.csv")
    assert {"A1_ed_auroc_mi_vs_conf", "A2_aurc_conf", "A2_auroc"} <= set(t.test)
    au = t[t.test == "A2_auroc"]
    assert (au["diff"] > 0).all()                       # averaging independent member noise must raise AUROC
    m = pd.read_csv(tmp_path / "out" / "ensemble_metrics.csv")
    assert set(m.model) == {"ensemble", "seed0"}


def test_misaligned_member_is_refused(tmp_path):
    write_members(tmp_path / "exp", np.random.default_rng(1), shuffle_seed2=True)
    with pytest.raises(ValueError, match="refusing to average"):
        ensemble.main(export_root=tmp_path / "exp", out=tmp_path / "out", B=5)
