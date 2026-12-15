# ANALYSIS_v1_heldout: analysis plan for the held-out runs under SELECT_v1

Frozen 2026-11-26, about 18:50 (+04), on the user's instruction, BEFORE any held-out result under SELECT_v1 was read
(held-out episodes of the CNN stage had started at 17:58; their output files were counted but not opened).
Applies to `manifests/SELECT_v1_cnn.json` (SHA-256 5c7aa3b715e16443bed899249556dae888d131873e9971723d2fe489678e71c4) and, unchanged,
to `manifests/SELECT_v1_resnet.json` once it is frozen. Post hoc study (the selection rule was defined after the unconstrained
held-out results of 25-26 November and the speed-data correlation result).

## 1. Data
- CNN: held-out seeds 9800-9819 (20 seeds). ResNet-18: held-out seeds 10200-10219 (20 seeds). Sealed runner aopt6_v5.
- Normal partition: regimes `ordinary_L0`, `ordinary`, `ordinary_L20` (load levels 0, 1, 2) for the CNN; `cifarp_ordinary` for ResNet-18.
  For the CNN the unit of analysis is the seed: each metric is first averaged over the three load levels (20 paired values).
  Per-load-level results are reported as secondary.
- Correlated partition (stress test): `ordinary_tierskew` (CNN), `cifarp_tierskew` (ResNet-18); 20 paired values.
- The two partitions are reported separately and never pooled.
- Missing runs: an arm is analysed only on seeds where both it and the baseline exist; the number of pairs is reported. No run is discarded.

## 2. Primary analysis: each selected arm against the measured estimator at 5% margin
Arms: for every family of SELECT_v1 the constrained choice (if one exists) and the unconstrained choice.
For each arm and partition, four metrics, each as the paired mean difference (arm minus baseline) with a 95% Student-t interval:
1. TAA (time-averaged accuracy, points);
2. final accuracy;
3. worst-class accuracy (the lowest per-class accuracy of the final model); the mean of the 3 worst classes, which is the metric of the
   selection rule in the normal partition, is reported beside it;
4. slow-tier class accuracy (mean accuracy on the two classes held mostly by the slowest device class). It exists only in the correlated
   partition. In the normal partition the column is "not applicable" and the mean of the 3 worst classes takes its place for the verdict below
   (this substitution is the analyst's choice, made before the readout, to mirror the selection rule).
Standard columns in every table: share of jobs given to the slowest tier and share of data on clients never selected (descriptive).

## 3. Verdicts (fixed wording)
- "protects the slow tier": only if the LOWER bound of the 95% interval of the slow-tier class difference is >= -2 points
  (correlated partition; in the normal partition the same test on the mean of the 3 worst classes, reported as "protects the worst classes").
  Otherwise: "protection not shown". A wide interval therefore gives "protection not shown", not "harms".
- "keeps the gain": only if the 95% interval of the TAA difference excludes 0 on the positive side. An interval that includes 0: "gain not shown".
  An interval entirely below 0: "loses TAA".
- The paper's 1.0-point rule ("helps" needs a mean difference of at least 1.0 points and an interval above zero) is reported beside "keeps the gain".
- A setting is called a "candidate rule" only if it keeps the gain in the normal partition and protects the slow tier in the correlated partition.

## 4. Multiplicity
Holm correction within each family and partition, over the TAA tests of that family's arms (constrained and unconstrained choice; two-sided paired t tests).
The intervals shown are unadjusted 95% intervals; the Holm-adjusted p-value is given beside each TAA difference, and "keeps the gain" additionally
requires the Holm-adjusted p < 0.05. Final accuracy and the class metrics are not tested for significance; their intervals serve the verdicts of Section 3.

## 5. Quota curve (secondary, except the primary arm)
Proportional participation quota at 0.25, 0.5 and 1.0 times the data share, on both bases (measured estimator with 50% margin; measured estimator
at 5% margin with duration penalty 4), in both partitions. The selected strength 0.5 is the primary arm on each base and is the only one that enters
Section 2-4. Strengths 0.25 and 1.0 are reported as a curve (same four metrics, paired differences with unadjusted 95% intervals), labelled
"not selected; descriptive". Strength 0.25 was not in the development grid (0.5, 0.75, 1.0); it is added at the user's request.

## 6. Fixed-margin estimator comparison (secondary, NO selection)
Reason: under SELECT_v1 every family is tested against the measured-5% baseline, so the nominal, benchmark, profiled and online estimators fail
the final-accuracy constraint at every margin by construction; a constrained comparison between estimators does not exist. It is replaced by:
- arms: nominal, benchmark-scaled, profiled (no observation), EWMA, profile + EWMA, running 75th percentile (the three online estimators with
  their development options a0.7, a0.7, q0.75) and measured; each at 5% and at 10% margin; no speed filter, penalty, floor or quota;
- regimes: load levels 0, 1, 2 of the normal partition; held-out seeds 9800-9819;
- contrasts: measured minus each of the six other estimators at the SAME margin, per load level, paired mean difference in TAA with 95% t interval;
  Holm over the six contrasts within each (margin, load level); final accuracy, worst-class accuracy and mean of the 3 worst classes as columns;
- label in every table and sentence: "fixed margin, no selection". 10% is the measured estimator's constrained margin; it is not tuned for the others.
- The earlier held-out comparison at each estimator's own unconstrained margin (EST_v1) stays in the paper labelled "unconstrained".

## 7. Other layers
Other-layer comparisons (greedy against CP-SAT, tuned NSGA-II/PSO/BO; Oort against the loss rule and the learned signal) at the constrained margin
(10%) and at the unconstrained margin (50%) keep the analysis frozen for them in pass 6 (paired differences, 95% t intervals, Holm within the group,
1.0-point rule), with final accuracy and worst-class accuracy as columns.

## 8. ResNet-18
Same analysis. Every table and sentence carries "lower confidence: settings selected on three development seeds".

## 9. Hardware run D (addendum D, frozen 661f4554...)
Unchanged. Primary test: learned signal minus Oort. Loss rule minus Oort has predicted power 0.05 and is reported as inconclusive if not significant.

## 10. Deviations
Any departure from this plan is listed in the pass-6 report with its reason.
