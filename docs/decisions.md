# Decision Log

## D1 (2026-12-18) - Dataset: NIH ChestX-ray14 (replaces CheXpert)
- CheXpert registration required personal information I chose not to provide.
- NIH ChestX-ray14: no registration. Attribution required (NIH download link, CVPR 2017 paper, NIH Clinical Center).
- Files used: Data_Entry_2017_v2020.csv, train_val_list.txt, test_list.txt.

## D2 (2026-12-18) - Labels
- NIH labels are binary and NLP-mined from reports. There is no "uncertain" class, so no uncertain-label policy.
- Label noise is a stated limitation: "calibrated" means calibrated to the labeler, not to ground truth.
- Matching is on whole pipe-separated tokens. NIH's name for pleural effusion is "Effusion".

## D3 (2026-12-18) - Optional extra
- 5-seed DenseNet121 deep ensemble instead of a ResNet50 comparison (seed variance + strongest uncertainty baseline).

## D4 (2026-12-18) - Exploration findings (from docs/exploration_output.txt)
- 112,120 images, 30,805 patients, no missing values. Official lists share no images and no patients.
- Images per patient: median 1, max 184 -> patient-level splits and patient-level bootstrap are required.
- Official test differs from train_val: Effusion 18.2% vs 10.0%, Atelectasis 12.8% vs 9.6%,
  Cardiomegaly 4.2% vs 2.0%, AP share 57% vs 35%.
- AP vs PA prevalence differs (e.g. Effusion 15.0% vs 9.8%) -> shortcut risk; report results by view.

## D5 (2026-12-18) - Splits
- train_val_list split BY PATIENT (seed 42), stratified on "patient has any Cardiomegaly":
  train 70% / val 10% (early stopping) / cal 10% (temperature, abstention thresholds) / test_iid 10%.
- Official test_list kept whole as test_shift (natural distribution shift in base rates and view mix).
- Why: calibrating on train-like data and testing on the official test mixes model unreliability with
  base-rate change. test_iid gives a clean in-distribution comparison; test_shift gives a real shift.
- Cost: about 10% less training data than an 80/10/10 split.
- Final test sets (test_iid, test_shift) are evaluated once, after the protocol is frozen.

## Open
- Whether to use Google's 810-image radiologist-labeled test subset (requires a form).
- Optional external set: Indiana University / Open-i.

## D6 (2026-12-18) - Model and training design
- DenseNet121 (ImageNet init), dropout 0.1 inside dense layers + 0.3 before the linear head. Rates are an
  untuned prior; changing them later is an ablation, not a quiet tweak.
- Loss: plain BCE-with-logits. NO class weights / pos_weight: re-weighting distorts predicted probabilities,
  which is exactly what we study. Rare Cardiomegaly is handled by reporting AUPRC and per-finding metrics.
- Augmentation: random 224 crop of the cached 256 image only. NO horizontal flip (heart is on the left).
- Images are decoded once into a uint8 .npy cache (256 px), because PNG decoding would bottleneck the GPU.
- Checkpoint selection: best mean val AUROC. Test sets are never used for any choice.

## D7 (2026-12-21) - Compute session, data source and export-first workflow
- Brev A6000 48 GB (MassedCompute, $0.68/hr, no stop/start). Instance deleted after each session.
- NIH bucket returned HTTP 403, so images were fetched from the Hugging Face mirror
  alkzar90/NIH-Chest-X-ray-dataset (12 zips, 45 GB); its label/list files match ours in size.
  Mirror provenance goes in the report. All 112,120 images were found and cached at 256 px.
- Raw logits (deterministic + K MC-dropout passes) are exported on the GPU once, so all analysis
  (temperature scaling, ECE, uncertainty, risk-coverage, bootstrap) runs free on a laptop CPU.
- Corruption severities are frozen in docs/protocol.md before any result exists.
- Observation: some images carry burned-in markers (e.g. "AP PORTABLE"): shortcut risk for Grad-CAM/analysis.

## D8 (2026-12-21) - Seed 0 baseline and analysis plan
- Baseline seed 0, 4 epochs: best mean val AUROC 0.8707 (Effusion 0.892, Atelectasis 0.815, Cardiomegaly 0.905).
  Best epoch = 3 (epochs 2 and 3 are within 0.0002; the curve has flattened).
- Exports (cal, test_iid, test_shift + 12 corruptions on 4002 test_iid images, K = 20) copied to the PC;
  size verified byte-for-byte (47,118,008 bytes).
- Analysis code (src/analysis, scripts/analyze.py) was written and tested on synthetic logits only,
  after the protocol commit c7f504f. See protocol.md "Deviations and clarifications" C1-C4.

## D9 (2026-12-21) - Confirmatory results (3 seeds) and post-hoc follow-ups
- test_iid: H1 not supported (ECE drop n.s. in 8 of 9 finding-seed cells); H2 rejected (MI detects errors
  WORSE than confidence: 8 of 9 cells significant in the wrong direction, 1 n.s.); H3 rejected for
  Effusion and Atelectasis (3/3 seeds wrong direction), n.s. for Cardiomegaly.
- test_shift: MI worse than confidence in 9 of 9 cells, with larger gaps; T from cal worsens Brier for
  Atelectasis in 3/3 seeds.
- Corruptions (seed 0): AUROC falls with severity everywhere (noise worst: Cardiomegaly to ~0.50 at sigma 40);
  ECE changes inconsistent; mean MI rises only for Effusion under brightness and noise -> H4 partly supported.
- Entropy of the MC mean is about equal to confidence; the deficit is specific to MI (the epistemic part).
- Instance deleted after copying all results (session cost about $1).
- Post-hoc exploratory analyses E1 (base rates) and E2 (Grad-CAM) logged in protocol.md.
