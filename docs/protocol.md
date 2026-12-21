# Evaluation Protocol (frozen BEFORE any test-set metric is computed)

Written 2026-12-21. The git commit that contains this file is the pre-registration.
Any later change is a *deviation* and must be logged in the "Deviations" section at the bottom,
never made silently. Test sets (test_iid, test_shift) are evaluated ONCE, after this commit.

## 1. Data and splits (see decisions.md D1-D5)
- NIH ChestX-ray14, 3 binary findings: Effusion, Atelectasis, Cardiomegaly. Labels are NLP-mined
  from reports (noisy). "Calibrated" therefore means calibrated to the labeler, not to ground truth.
- Patient-level split, seed 42: train 70% / val 10% / cal 10% / test_iid 10% of train_val_list;
  official test_list kept whole as test_shift (different base rates and AP share).
- val: checkpoint selection only. cal: temperature and abstention thresholds only.
  test_iid, test_shift: final numbers only. No hyperparameter is tuned on any test set.

## 2. Model outputs
- Primary model: DenseNet121, seed 0, checkpoint with best mean val AUROC.
- Raw logits exported once (scripts/export_predictions.py): one deterministic eval pass ("det")
  and K = 20 Monte Carlo dropout passes. (K may be lowered to 10 only if compute-limited; the value
  used is recorded in the export's meta.json and in Deviations.)
- Logits come from fp16-autocast features with a float32 head.
- All predictions and "errors" are defined from the deterministic pass. Only the ranking
  (uncertainty) score varies between methods, so methods are compared on identical predictions.
  The MC-mean predictor is reported as a secondary result.

## 3. Definitions
Per finding, with p = sigmoid(z / T) the predicted probability of the positive class.
- Temperature scaling: one T per finding, fitted by minimising binary cross-entropy on cal logits
  (optimising log T, T > 0). A single shared T is a sensitivity analysis.
- Decision threshold per finding: the threshold maximising F1 on cal (in logit space; T-scaling does
  not change it). F1, precision, recall use this threshold. An "error" is a misclassification at it.
- Classification: AUROC, AUPRC (average precision), F1, precision, recall.
- Calibration: Brier score; classwise ECE on the positive-class probability with 15 equal-width bins
  (primary) and 15 equal-mass bins (secondary); reliability diagrams.
- Uncertainty scores (higher = less certain), computed per finding:
  (a) conf = 1 - max(p, 1-p) from the deterministic pass  [the baseline to beat];
  (b) H = predictive entropy of the MC mean probability;
  (c) MI = H - mean over MC samples of per-sample entropy (mutual information, BALD);
  (d) VAR = variance of the MC probabilities.
- Error-detection AUROC: AUROC of the score for predicting a misclassification.
- Selective prediction: sort by score ascending, accept the most certain. Coverage = fraction
  accepted; selective risk = error rate among accepted. AURC = area under the risk-coverage curve
  (trapezoid, coverage 0 -> 1). Also reported: risk at coverage 100/90/80/70/50%.
- Abstention thresholds: for each target coverage the threshold is the corresponding score quantile
  on cal, then applied unchanged to test. Achieved test coverage is reported next to the target.
- Intervals: patient-level bootstrap (resample patients with replacement), B = 1000, percentile 95%
  CIs. Method comparisons use the SAME resamples (paired), reporting the CI of the difference.

## 4. Hypotheses (confirmatory set; everything else is labelled exploratory)
- H1: temperature scaling lowers Brier and ECE on test_iid for each finding and leaves AUROC
  unchanged (it is invariant by construction). Supported per finding if the paired CI of the ECE
  difference excludes 0.
- H2: MI detects errors better than conf (higher error-detection AUROC). Supported if the paired CI
  of the difference excludes 0 for at least 2 of 3 findings.
- H3: MI-based abstention gives a lower AURC than conf-based abstention (same criterion as H2).
- H4: under corruption, AUROC falls, ECE rises and mean uncertainty rises with severity. Reported
  per corruption; we also report whether the increase in uncertainty is large enough to flag the
  newly wrong predictions (error-detection AUROC under corruption).
- Negative or mixed results are reported as such.

## 5. Corruption experiments (controlled corruptions, NOT cross-hospital evidence)
- Applied to the 256 px cached image before cropping, on a fixed random subset of test_iid
  (whole patients, about 4000 images, seed 0). Same subset used for the clean comparison.
- 4 kinds x 3 severities, fixed now: brightness +25/+50/+75 (additive, 0-255 scale);
  contrast x0.7/0.5/0.3 around the image mean; Gaussian noise sigma 10/20/40; Gaussian blur
  radius 1/2/3 px. Noise uses a fixed per-image seed.
- A picture of every level (reports/figures/corruption_strip.png) is inspected before running.

## 6. Natural shift
- test_shift vs test_iid is a natural shift in base rates (e.g. Effusion 18.2% vs 10.0%) and view mix
  (AP 57% vs 35%). Results are also stratified by AP vs PA view. Calibration differences are
  interpreted with the base-rate change in mind (a prior shift alone can raise ECE).

## Deviations and clarifications
Logged 2026-12-21 BEFORE any test-set metric was computed (the analysis code was only run on synthetic data):
- C1 (addition, exploratory): a fifth uncertainty score, `margin = -|z - thr|` (distance of the logit to the
  F1 decision threshold). Reason: with imbalanced classes the F1 threshold is far from 0.5, so
  1 - max(p, 1-p) can be a poor error detector by construction, which would make "MI beats conf"
  an unfair comparison. H2/H3 remain defined against `conf` as pre-registered; `margin` is reported as a
  stronger exploratory baseline, and MI is also compared to it.
- C2 (clarification): uncertainty scores (conf, entropy, MI, VAR) are computed from UN-scaled logits.
  T affects only the calibration metrics (Brier, ECE) and cannot change any ranking.
- C3 (clarification): per-view (AP/PA) results are exploratory. Corruption results use B = 200
  bootstrap replicates (instead of 1000) for speed; clean-data results use B = 1000.
- C4 (clarification): the clean reference for the corruption experiment is the clean version of the SAME
  ~4000 test_iid images. Extra seeds (1, 2) are exported on clean splits only, to measure seed-to-seed spread.

## Post-hoc exploratory analyses (added 2026-12-21 AFTER the confirmatory results were seen)
These are not hypothesis tests and are labelled exploratory wherever reported.
- E1 (base-rate check): mean predicted probability vs observed prevalence per split and view
  (scripts/base_rate_check.py). Motivation: on test_shift, temperature scaling made ECE worse for
  Atelectasis and Cardiomegaly; a prior shift is one candidate explanation.
- E2 (Grad-CAM): qualitative maps for the most confident TP / FP / FN cases per finding on a fixed
  600-image subset of the test_iid corruption subset (seed 0), plus the share of map mass in the outer
  20 px border as a crude screen for attention to burned-in text markers. No claim of localisation
  accuracy is made (NIH bounding boxes are not used).

## Addendum A: deep-ensemble follow-up (pre-registered 2026-12-21)
**Status, stated plainly:** written AFTER all per-seed test results (H1-H4, E1, E2) had been seen.
No ensemble-level metric had been computed. Committed and pushed to GitHub before running
`scripts/ensemble.py` (only a row-alignment check of the three seeds' files, which is metadata, was run before).

**Motivation.** MC Dropout lost to plain confidence. The usual stronger uncertainty baseline is a deep ensemble;
seeds 0-2 already exist on the clean splits, so this costs no GPU time.

**Definitions.**
- Members: seeds 0, 1, 2 (deterministic pass). Ensemble probability = mean of the members' probabilities;
  ensemble logit z = logit of that mean.
- T, the F1 decision threshold and abstention thresholds of the ensemble are fitted on cal only (as in section 3).
  Errors are defined from the ensemble's own predictions.
- Ensemble uncertainty scores: conf = 1 - max(p, 1-p) of the ensemble probability; MI = entropy of the ensemble
  probability minus the mean entropy of the members (member disagreement); VAR = variance of member probabilities.
  (Entropy of the ensemble probability ranks identically to conf, so it is not tested.)
- Splits: test_iid (primary) and test_shift, all views. Patient-level paired bootstrap, B = 1000, seed 0.

**Confirmatory hypotheses.**
- A1: within the ensemble, MI detects errors better than conf (higher error-detection AUROC) and gives a lower
  AURC. Supported if the paired CI excludes 0 in the predicted direction for at least 2 of 3 findings.
- A2: the ensemble gives lower AURC (abstaining by conf) than the single seed-0 model, compared on the same
  resampled patients. Same 2-of-3 criterion. Secondary, reported but not confirmatory: AUROC, ECE and Brier after T.

**Descriptive only.** Ensemble MI vs seed-0 MC-Dropout MI error detection (different predictors, so different
error sets; not a paired test).

**Caveats fixed in advance.**
- Low diversity: members share the ImageNet-pretrained start and the same data splits, so this ensemble is weaker
  than ensembles of independently initialised networks. A negative A1 only partly answers "you did not try ensembles".
- M = 3: member disagreement is estimated from 3 samples (MC Dropout used 20).
- No corruption evaluation: seeds 1-2 have no corruption exports, so the ensemble is not tested where ensembles are
  claimed to help most.
- Conclusions rest on consistency across findings and splits, not on single intervals.
