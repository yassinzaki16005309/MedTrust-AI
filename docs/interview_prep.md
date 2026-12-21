# Interview preparation: MedTrust AI

Short answers grounded in this project's own results. Practise saying them aloud in under a minute each.

**1. Summarise the project in 30 seconds.**
DenseNet121 on NIH ChestX-ray14 for Effusion, Atelectasis and Cardiomegaly. I tested whether temperature
scaling, MC-Dropout uncertainty and selective prediction make it more trustworthy, with a protocol fixed in git
before any test result. Main result is negative: plain confidence was the best error signal; MC-Dropout's
mutual information was worse in all 3 seeds, especially under shift.

**2. Why split by patient and not by image?**
Patients have up to 184 images. Image-level splits put the same patient in train and test, so the model can
recognise the patient rather than the disease, inflating test scores. I verified zero patient overlap.

**3. Why can't temperature scaling change AUROC?**
Dividing every logit by the same T > 0 keeps their order, and AUROC depends only on ranking. It also cannot change
any ranking-based uncertainty score or the risk-coverage curve built from confidence. It only changes the
probability values, so only ECE and Brier can move.

**4. Your temperatures were 0.92-1.16. What does that tell you?**
The model was already nearly calibrated on cal, so there was little to fix. That is why the ECE improvement was
small and mostly not significant.

**5. What is the difference between entropy and mutual information?**
Entropy of the averaged prediction is total uncertainty. MI = total entropy minus the average entropy of each
dropout sample: the part due to disagreement between samples (model / epistemic uncertainty). In our results,
entropy matched plain confidence and MI was clearly worse, so the useful error signal came from closeness to the
decision boundary, not from model disagreement.

**6. Why might MC Dropout fail here?** (I did not test these; say so.)
Untuned and possibly too-small dropout rates; label noise from NLP mining, which no model-uncertainty measure can
see; MC Dropout is a crude Bayesian approximation. Under heavy noise the model's probabilities saturate near 0,
which mechanically shrinks MI.

**7. What is a patient-level bootstrap and why paired?**
Resample whole patients with replacement, recompute every metric, repeat 1,000 times, take the 2.5-97.5 percentiles.
Patients, not images, are the independent units. Paired = both methods evaluated on the same resample, so the CI is
for their difference and shared noise cancels.

**8. What did pre-registration protect you from?**
Choosing metrics, thresholds or hypotheses after seeing which ones make MC Dropout look good. When I added the
`margin` score I logged it as exploratory before seeing test data; it then lost, and I reported that.

**9. Is test_shift a test of generalisation to other hospitals?**
No. It is the official NIH test list: same hospital, but more disease and more AP images. Corruptions are
synthetic. Neither says anything about other hospitals or scanners.

**10. Under strong noise the model predicted no Atelectasis at all. Why does that matter?**
Every positive becomes an error, so "error detection" degenerates into ordinary classification and conf's
error-detection AUROC equals plain AUROC. Effusion did the opposite (63% predicted positive). It shows why you
must look at the operating point, not just a summary metric.

**11. Grad-CAM showed attention on the heart for Cardiomegaly. Does that prove the model is right for the right reasons?**
No. Grad-CAM is coarse (7x7) and qualitative, and we looked at 36 images. It shows where evidence was found. False
positives also centred on the heart; two of four were AP views, where the heart looks larger - a hypothesis, not a finding.

**12. What would you do next?**
Pre-register a new experiment varying dropout rate (and compare to deep ensembles), test on an external dataset,
and get radiologist review of the confident false negatives to separate model errors from label errors.
