# MedTrust AI

**Do calibration and MC-Dropout uncertainty make a chest X-ray classifier more trustworthy?**
A pre-registered study on NIH ChestX-ray14 (Effusion, Atelectasis, Cardiomegaly).

> Research prototype. **Not a clinically validated diagnostic system.**

Full write-up: **[reports/REPORT.md](reports/REPORT.md)**

## Main findings

DenseNet121, 3 training seeds, patient-level splits. The evaluation protocol
([docs/protocol.md](docs/protocol.md)) was committed (`c7f504f`) before any test-set number was computed.

| | Effusion | Atelectasis | Cardiomegaly |
|---|---|---|---|
| Test AUROC (same distribution) | 0.876 | 0.814 | 0.913 |
| Test AUROC (natural shift) | 0.825 | 0.767 | 0.881 |
| Error detection: plain confidence | **0.885** | **0.887** | **0.936** |
| Error detection: MC-Dropout mutual information | 0.842 | 0.827 | 0.929 |

*Means over 3 seeds; error detection = AUROC for flagging the model's own mistakes.*

- **Temperature scaling** lowered calibration error only slightly; the drop was not significant in 8 of 9
  finding-by-seed comparisons, because the model was already close to calibrated (T = 0.92-1.16).
  Under distribution shift it sometimes made calibration worse.
- **MC-Dropout uncertainty (mutual information) was a worse error detector than plain confidence** in every
  seed, significantly so for Effusion and Atelectasis, and the gap grew under shift. Abstaining by MI gave
  higher error at equal coverage than abstaining by confidence.
- **Under controlled corruptions**, accuracy fell as expected (strong noise: Cardiomegaly AUROC 0.505), but
  MC-Dropout uncertainty usually did not rise to warn about it.
- **Grad-CAM** (exploratory) showed attention on anatomically plausible regions for confident predictions,
  with no sign of reliance on burned-in edge markers.

These are negative results for MC Dropout in this setting and are reported as such. See the report's
limitations: one hospital, NLP-mined labels, synthetic corruptions, untuned dropout rates.

## Repository layout

```
configs/      experiment_config.yaml (all hyperparameters)
data/         README with download and attribution (images are not in git)
docs/         protocol.md (pre-registration), decisions.md (D1-D9), interview_prep.md
scripts/      command-line entry points (see pipeline below)
src/
  data/       metadata, patient-level splits, image cache, PyTorch dataset
  models/     DenseNet121 with MC-Dropout switch
  training/   training loop (AMP, cosine schedule, best-by-val-AUROC)
  robustness/ the 4 x 3 corruptions
  analysis/   calibration, uncertainty, risk-coverage and bootstrap metrics (numpy only)
  explain/    Grad-CAM
tests/        unit and end-to-end tests (pytest)
reports/      REPORT.md, per-seed result tables and figures, seed summary, Grad-CAM
experiments/  training logs (checkpoints and exported logits are git-ignored)
```

## Pipeline

Setup (Windows PowerShell; on Linux use `source .venv/bin/activate`):

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # plus torch/torchvision for your platform
python -m pytest -q
```

GPU steps (an RTX A6000 was used; about 1.5 hours and about $1 in total):

```
python scripts/make_splits.py                       # patient-level splits -> data/splits.csv
python scripts/zips_to_cache.py                     # download 12 image zips, resize to 256 px uint8 cache
python scripts/train.py --seed 0                    # also seeds 1 and 2
python scripts/export_predictions.py --ckpt experiments/baseline/seed0/best.pt --out-dir experiments/exports/seed0 --k 20
#   seeds 1-2: same command with --no-corruptions
python scripts/make_gradcam_slice.py                # 600 images for CPU Grad-CAM
```

CPU steps (run on a laptop from the exported logits):

```
python scripts/analyze.py --export-dir experiments/exports/seed0 --out reports/seed0
python scripts/summarize_seeds.py --reports reports/seed0 reports/seed1 reports/seed2 --out reports/seeds_summary
python scripts/base_rate_check.py --seed 0          # exploratory E1
python scripts/gradcam_cases.py                     # exploratory E2
```

## Data

NIH ChestX-ray14, NIH Clinical Center (no registration required). Images were downloaded from the
Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset` because the official bucket returned HTTP 403.
See [data/README.md](data/README.md) for attribution and citation (Wang et al., CVPR 2017).
