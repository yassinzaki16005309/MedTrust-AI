# MedTrust AI: Does Calibration and MC-Dropout Uncertainty Make a Chest X-ray Classifier More Trustworthy?

*Research report, 21 December 2026. All numbers come from committed result files in this repository
(`reports/seed*/`, `reports/seeds_summary/`, `reports/gradcam/`). The evaluation protocol
(`docs/protocol.md`) was committed (git `c7f504f`) before any test-set metric was computed; later
clarifications (C1-C4, git `098439b`) were also committed before any test metric existed.
Post-hoc analyses are labelled **exploratory**.*

---

## Summary

We trained a DenseNet121 on NIH ChestX-ray14 to detect Effusion, Atelectasis and Cardiomegaly
(3 seeds; mean test AUROC 0.876 / 0.814 / 0.913) and asked whether three standard "trust" tools
improve its reliability:

1. **Temperature scaling** lowered calibration error on average, but the improvement was mostly
   too small to distinguish from noise (significant in 1 of 9 finding-by-seed comparisons).
   Under a natural distribution shift it sometimes made calibration **worse**.
2. **Monte-Carlo Dropout uncertainty (mutual information, MI)** was a **worse** signal for detecting
   the model's own errors than plain predicted confidence, in every seed. The gap was significant
   for Effusion and Atelectasis in 3 of 3 seeds and grew under distribution shift.
3. **Selective prediction** (abstaining on the least certain cases) worked well with plain
   confidence; using MI instead gave a higher error at the same coverage.
4. Under **controlled image corruptions**, accuracy fell as expected (strong Gaussian noise reduced
   Cardiomegaly AUROC to chance, 0.505), but MC-Dropout uncertainty usually did **not** rise to warn
   about it, and it ranked errors worse than confidence under almost every corruption.

The headline is a **negative result**: in this setting, MC Dropout did not add useful uncertainty
information beyond the network's own confidence.

---

## 1. Research question and hypotheses

Can calibration, uncertainty estimation and selective prediction make a multi-label chest X-ray
classifier more reliable, on held-out data from the same source and under shift? The confirmatory
hypotheses (from `docs/protocol.md`, fixed in advance):

| | Hypothesis | Pre-registered criterion |
|---|---|---|
| H1 | Temperature scaling lowers ECE and Brier on test_iid; AUROC unchanged | paired 95% CI of the ECE difference excludes 0, per finding |
| H2 | MI detects errors better than confidence (error-detection AUROC) | paired CI excludes 0 in the predicted direction for at least 2 of 3 findings |
| H3 | MI-based abstention gives a lower AURC than confidence-based abstention | same as H2 |
| H4 | Under corruption, AUROC falls, ECE rises and uncertainty rises with severity | described per corruption |

---

## 2. Data

- **NIH ChestX-ray14**: 112,120 frontal radiographs of 30,805 patients from the NIH Clinical Center
  (counts from the released metadata file). It extends the 8-label ChestX-ray8 database described by
  Wang et al. (2017), which reported 108,948 images of 32,717 patients. Labels are mined from radiology reports by NLP, so they are **noisy**; "calibrated"
  here means calibrated to these labels, not to ground truth. The dataset needs no registration;
  CheXpert was rejected because its registration required personal information the author did not
  want to share (decision D1).
- Images were obtained from the Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset` because the
  official bucket returned HTTP 403; all 112,120 images listed in the official metadata were found.
- **Splits (patient-level, no patient in two splits, seed 42):** the official `train_val_list` was
  split by patient into train 60,489 / val 8,689 / cal 8,613 / test_iid 8,733 images. The official
  `test_list` was kept whole as **test_shift** (25,596 images).
- **test_shift is a natural shift within one hospital**, not a different hospital: findings are more
  common (Effusion 18.2% vs 9.0% in test_iid; Cardiomegaly 4.2% vs 2.1%) and more images are AP
  (portable) views (57% vs 36%).

| Split | Use | Images |
|---|---|---|
| train | fitting weights | 60,489 |
| val | choosing the epoch | 8,689 |
| cal | temperature, decision thresholds, abstention thresholds | 8,613 |
| test_iid | final numbers, same distribution | 8,733 |
| test_shift | final numbers, natural shift | 25,596 |

## 3. Methods

**Model.** DenseNet121, ImageNet-pretrained, dropout 0.1 inside dense layers and 0.3 before the
3-output head (untuned priors). Images cached at 256 px; training uses random 224 px crops, evaluation
a centre crop; no horizontal flip (the heart is on the left). Plain binary cross-entropy without class
weights (weights would distort the probabilities being studied). AdamW (lr 1e-4, weight decay 1e-4),
cosine schedule, mixed precision, batch 64, 4 epochs; the checkpoint with the best mean validation
AUROC was kept. Three seeds (0, 1, 2) on an NVIDIA RTX A6000; total GPU cost about $1.

**Outputs.** For every image, one deterministic forward pass and K = 20 MC-Dropout passes were
saved as logits; all analysis ran afterwards on a laptop CPU.

**Calibration.** One temperature T per finding, fitted by minimising cross-entropy on cal.
ECE uses 15 equal-width bins (equal-mass ECE also reported in the CSVs). Brier score.

**Errors and decision threshold.** Per finding, the logit threshold maximising F1 on cal. An "error"
is a misclassification at that threshold.

**Uncertainty scores** (higher = less certain): `conf` = 1 - max(p, 1-p) from the deterministic pass
(the baseline); `entropy` of the MC-mean probability; `MI` = mutual information between the prediction
and the dropout mask (BALD; Houlsby et al., 2011); `var` = variance of MC probabilities;
`margin` = -|logit - threshold| (exploratory addition C1).

**Selective prediction.** Accept the most certain cases first; selective risk = error rate among
accepted cases; AURC = area under the risk-coverage curve (lower is better).

**Statistics.** 95% percentile intervals from a patient-level bootstrap (B = 1000; B = 200 for
corruptions). Methods are compared on the same resamples (paired). Seed 0 is the primary model;
seeds 1-2 show training-run variability (all seeds share the same data splits).

**Corruptions (controlled, not cross-hospital).** On a fixed subset of 4,002 test_iid images
(whole patients): brightness +25/+50/+75, contrast x0.7/0.5/0.3, Gaussian noise sigma 10/20/40,
Gaussian blur radius 1/2/3 px (0-255 scale, 256 px image), fixed in the protocol before testing.

## 4. Results

### 4.1 Classification

| AUROC (mean ± sd over 3 seeds) | Effusion | Atelectasis | Cardiomegaly |
|---|---|---|---|
| validation (seed 0) | 0.892 | 0.815 | 0.905 |
| test_iid | 0.876 ± 0.004 | 0.814 ± <0.001 | 0.913 ± 0.007 |
| test_shift | 0.825 ± 0.004 | 0.767 ± 0.003 | 0.881 ± 0.001 |

Performance is in a plausible range for this dataset and drops by 0.03-0.05 on test_shift.

### 4.2 H1 - temperature scaling: not supported

Fitted temperatures (seed 0): Effusion 1.16, Atelectasis 1.09, Cardiomegaly 0.92 - all close to 1,
so the model was already nearly calibrated on cal.

| ECE, raw -> after T (mean over 3 seeds) | Effusion | Atelectasis | Cardiomegaly |
|---|---|---|---|
| test_iid | 0.025 -> 0.016 | 0.022 -> 0.019 | 0.008 -> 0.008 |
| test_shift | 0.040 -> 0.026 | 0.027 -> **0.032** | 0.012 -> 0.012 |

Seed 0, test_iid paired ECE differences: Effusion -0.0035 [-0.0091, 0.0018], Atelectasis -0.0020
[-0.0071, 0.0016], Cardiomegaly -0.0012 [-0.0034, 0.0006]. Across seeds, the ECE reduction was
significant in only 1 of 9 finding-by-seed cells (Effusion, seed 2). Brier score was essentially unchanged.
AUROC was identical before and after scaling, as it must be.

On test_shift, the temperature fitted on cal **worsened** the Brier score for Atelectasis in all 3 seeds.
See also exploratory analysis E1 (section 4.6).

Figures: `seed0/reliability_test_iid.png`, `seed0/reliability_test_shift.png`.

### 4.3 H2 - error detection: rejected (MI is worse than confidence)

| Error-detection AUROC (mean over 3 seeds) | Effusion | Atelectasis | Cardiomegaly |
|---|---|---|---|
| test_iid: conf | **0.885** | **0.887** | **0.936** |
| test_iid: entropy (MC mean) | 0.884 | 0.882 | 0.936 |
| test_iid: MI | 0.842 | 0.827 | 0.929 |
| test_shift: conf | **0.829** | **0.869** | 0.900 |
| test_shift: entropy (MC mean) | 0.828 | 0.861 | 0.901 |
| test_shift: MI | 0.755 | 0.782 | 0.889 |

Seed 0, test_iid paired difference MI - conf: Effusion -0.042 [-0.052, -0.034], Atelectasis -0.055
[-0.064, -0.045], Cardiomegaly -0.006 [-0.011, -0.001]. Across seeds on test_iid the MI-vs-conf CI excluded
0 **in the wrong direction** in 8 of 9 cells (the other was not significant); on test_shift in 9 of 9.
The gap (about 0.05) is roughly ten times the seed-to-seed standard deviation (about 0.004).

Entropy of the MC-mean prediction performs about the same as plain confidence; the deficit is specific
to **MI**, the part of the uncertainty that measures disagreement between dropout samples. In this model,
the useful error signal comes from how close a prediction is to the decision boundary, not from
model disagreement. Variance of the MC probabilities sits in between. The exploratory `margin` score
(added because we expected `conf` to be a weak baseline) was worse than `conf` everywhere - our
expectation was wrong.

### 4.4 H3 - selective prediction: rejected

| AURC, lower is better (mean over 3 seeds) | Effusion | Atelectasis | Cardiomegaly |
|---|---|---|---|
| test_iid: conf | **0.020** | **0.036** | 0.0026 |
| test_iid: MI | 0.025 | 0.048 | 0.0028 |
| test_shift: conf | **0.062** | **0.066** | **0.0076** |
| test_shift: MI | 0.080 | 0.092 | 0.0081 |

Abstaining by MI gave a significantly higher AURC than abstaining by confidence for Effusion and
Atelectasis in 3 of 3 seeds (test_iid and test_shift); for Cardiomegaly the difference was not significant
on test_iid and significant in the wrong direction on test_shift. Selective prediction itself is useful:
with confidence-based abstention, the error rate falls steeply as coverage is reduced
(`seed0/risk_coverage_test_iid.png`).

### 4.5 H4 - corruptions (seed 0): partly supported

4,002 test_iid images, each shown clean and under 12 corruptions; 95% patient-bootstrap intervals (B = 200).
Full table: `seed0/metrics_corruptions.csv`; figure: `seed0/corruptions.png`.

| AUROC | clean | brightness 3 | contrast 3 | noise 1 | noise 2 | noise 3 | blur 3 |
|---|---|---|---|---|---|---|---|
| Effusion | 0.873 | 0.824 | 0.860 | 0.818 | 0.741 | 0.583 | 0.842 |
| Atelectasis | 0.802 | 0.778 | 0.780 | 0.690 | 0.652 | 0.620 | 0.722 |
| Cardiomegaly | 0.919 | 0.894 | 0.904 | 0.849 | 0.650 | 0.505 [0.412, 0.584] | 0.862 |

- **AUROC falls with severity for every corruption and finding** (supported). Gaussian noise is by far the
  most damaging: at sigma = 40 Cardiomegaly is at chance. Blur mainly hurts Atelectasis; contrast
  reduction has small effects.
- **ECE does not rise consistently** (partly supported). It rises strongly for Effusion under brightness
  (0.021 -> 0.093) and noise (to 0.278), and under noise for the other findings, but is flat or lower than
  clean under contrast and blur.
- **Mean MI rises only in some conditions** (mostly not supported). It rises for Effusion under brightness
  (0.004 -> 0.008) and noise (to 0.017). For Atelectasis it first **drops** under noise (0.005 -> 0.001 at
  sigma = 10) while AUROC falls from 0.80 to 0.69; for Cardiomegaly it stays near 0.001-0.002 while AUROC
  falls to chance.
- **MI ranks errors worse than confidence under almost every corruption.** Example, Effusion under
  brightness 3: error-detection AUROC 0.908 with confidence vs 0.663 with MI - mean MI rose, but not on
  the cases that were wrong. The single exception is Cardiomegaly at the strongest noise
  (MI 0.579 vs confidence 0.505), where the confidence baseline has itself collapsed (see next point);
  these two intervals overlap and were not compared with a paired test.
- **Degenerate operating point under strong noise.** For Atelectasis (all noise levels) and Cardiomegaly
  (noise 3), the error-detection AUROC of confidence equals the classification AUROC exactly. This happens
  when the model assigns every image to the same side of the decision threshold, so that "errors" are simply
  the positive cases. A direct check confirms it: the share of images predicted positive is 0.000 for
  Atelectasis at every noise level and for Cardiomegaly at sigma = 40 (vs 0.137 and 0.023 under mild
  brightness). Under heavy noise the model in effect stops predicting these findings at all. Because
  probabilities are then pushed towards 0, the sigmoid saturates and MI (computed on probabilities) shrinks,
  which is a plausible mechanical reason why MI fell instead of rising.
- **Effusion fails in the opposite direction.** At sigma = 40 the model predicts Effusion for 63% of images
  (true rate about 9%; 2% at sigma = 20). This flip explains the very high ECE (0.278) and means the
  confidence-based error-detection score of 0.900 in that cell reflects an unusual operating point, not
  a reliable warning signal. Strong noise thus pushes different findings to opposite extremes.

### 4.6 Exploratory E1 - does the model track base rates? (post-hoc)

Motivation: temperature scaling worsened calibration on test_shift for some findings; we suspected the
model failed to follow the higher base rates.

| test_shift (seed 0) | true rate | mean predicted (raw) | mean predicted (after T) |
|---|---|---|---|
| Effusion | 18.2% | 18.3% | 19.8% |
| Atelectasis | 12.8% | 15.2% | 16.3% |
| Cardiomegaly | 4.2% | 4.6% | 4.2% |

The suspicion was **wrong**: the model's average prediction follows the large rise in prevalence
(e.g. Effusion 9% -> 18%), so the shifted images really do look more diseased. A more plausible (untested)
account for Atelectasis: the model over-predicts it in every split, and its fitted T > 1 softens
probabilities, which for a rare finding pushes small probabilities upward and increases the over-prediction.

### 4.7 Exploratory E2 - Grad-CAM (post-hoc, qualitative)

Grad-CAM (Selvaraju et al., 2017) maps for the 4 most confident true positives, false positives and false
negatives per finding (seed 0, from a fixed 600-image test_iid subset; CPU and exported GPU logits agree
to within 0.009).

- For confident predictions (true and false positives), only 11-18% of map mass lies in the outer 20 px
  border, versus 32.5% for a uniform map: no sign of reliance on burned-in edge markers such as
  "AP PORTABLE".
- **Cardiomegaly:** maps for true positives centre on the cardiac silhouette. False positives also centre on
  the heart; two of four are AP views, in which the heart appears magnified. A candidate (untested)
  explanation is that the model partly mistakes AP magnification for enlargement.
- For confident false negatives (p ~0.01-0.02) the maps are diffuse or sit at image edges; with almost no
  positive evidence, per-image normalisation amplifies noise, so these maps are not interpretable. Whether
  these cases are model errors or label errors cannot be decided without clinical review.

Grad-CAM is coarse (7x7) and qualitative; it shows where evidence was found, not that the model is right
for the right reasons. Figures: `gradcam/gradcam_*.png`.

## 5. Discussion

The network's own sigmoid confidence was already well calibrated (T close to 1) and was the best of the
tested signals for spotting its errors and for deciding when to abstain. MC Dropout's epistemic component
(MI) added noise rather than information, and did not grow reliably under corruptions - the situation
where an uncertainty estimate is meant to help most.

Possible reasons, **none tested here**: (i) the dropout rates (0.1 / 0.3) were untuned and may be too small
to produce meaningful posterior samples; (ii) many "errors" may be label noise from NLP mining, which no
model-uncertainty method can detect; (iii) MC Dropout is known to be a crude approximation to Bayesian
inference. Testing (i) requires new training runs with different dropout rates as a separately
pre-registered experiment, not as tuning on the present test sets.

## 6. Limitations

- One hospital; test_shift is a natural shift within the NIH data, and corruptions are synthetic. Neither is
  evidence about other hospitals or scanners.
- Labels are NLP-mined and noisy; all metrics measure agreement with these labels.
- Three seeds share the same splits, so the reported spread reflects training randomness only.
- Dropout rates, epochs and corruption severities were not tuned; results may differ with other choices.
- Many comparisons were made; we stress consistency across seeds and findings rather than individual p-values.
- Errors are defined at an F1-optimal threshold; other operating points could change the error-detection results.
- Seed 2's Cardiomegaly threshold differed markedly from the other seeds (-0.28 vs about -0.8 to -1.2 in logit),
  so error rates are not exactly comparable across seeds.
- Grad-CAM analysis covers 36 images and is qualitative.
- Percentile bootstrap intervals for ECE are biased upwards (resampling adds noise, and ECE is a positively
  biased estimator); in a few corruption cells the point estimate even lies below its interval. ECE intervals
  should be read as rough; the H1 conclusions rest on paired differences, where this bias partly cancels.
- Corruption results are from one seed and use unpaired intervals for the MI-vs-confidence comparison.

## 7. Reproducibility

Code, configuration, split lists and all result tables are in the repository. Key steps:
`scripts/make_splits.py` -> `scripts/zips_to_cache.py` -> `scripts/train.py --seed S` ->
`scripts/export_predictions.py` -> `scripts/analyze.py` -> `scripts/summarize_seeds.py`;
exploratory: `scripts/base_rate_check.py`, `scripts/gradcam_cases.py`. Decisions are logged in
`docs/decisions.md` (D1-D9) and protocol changes in `docs/protocol.md`.

## References

*All references checked against the published versions on 21 December 2026.*


- Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. ICML.
- Geifman, Y. and El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.
- Hendrycks, D. and Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR.
- Houlsby, N., Huszar, F., Ghahramani, Z. and Lengyel, M. (2011). Bayesian active learning for classification and preference learning. arXiv:1112.5745.
- Huang, G., Liu, Z., van der Maaten, L. and Weinberger, K. Q. (2017). Densely connected convolutional networks. CVPR.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV (extended version: IJCV, 2019).
- Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M. and Summers, R. M. (2017). ChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. CVPR.

*Data: NIH Clinical Center, ChestX-ray14 (https://nihcc.app.box.com/v/ChestXray-NIHCC).*
