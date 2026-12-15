# ANALYSIS_v1_addendum_harm: secondary endpoints (harm reduction, quota dose-response, three-level wording)

Frozen 2026-11-26 (evening, +04) on the user's instruction. Addendum to `ANALYSIS_v1_heldout.md`
(SHA-256 dbc1083ab95124581fa87fe3bebd3cdc49cdcd17a0e25c188cba2bd35cfe4787), which stays unchanged: its verdicts are PRIMARY, are reported
first and are not re-labelled; the -2 bound, the selection and the frozen manifests (SELECT_v1_cnn, SELECT_v1_resnet, hardware addenda D and E)
are not changed. Everything below is SECONDARY and is labelled so in every table and sentence.

## State of knowledge when this was frozen (disclosure)
- Read: the CNN held-out results of the arms selected by SELECT_v1 (20 seeds, both partitions), including the two primary quota arms
  (strength 0.5 on the 50% margin and on duration penalty 4) and the 50% margin.
- Partly seen: the report script printed, from the unfinished fixed-margin stage, the six contrasts at 5% margin and load 0
  (all within +-0.15 points) and four isolated contrasts (measured minus nominal at 5%, loads 1 and 2; measured minus nominal, benchmark and
  profiled at 10%, load 0). No Holm family except "5%, load 0" was complete. These values were not reported and do not enter the endpoints below.
- Not read: quota strengths 0.25 and 1.0 (no file opened); the fixed-margin comparison at loads 1 and 2 beyond the lines named above;
  every ResNet-18 held-out result under SELECT_v1; the duration-penalty-4 base arm (not yet run with the sealed runner aopt6_v5); hardware run E.

## New runs needed (same seeds, same sealed runner aopt6_v5, no selection)
The base of "quota on duration penalty 4" (measured estimator, 5% margin, penalty exponent 4, no quota) is not among the selected arms.
It is run on the held-out seeds in every regime of both partitions: CNN 80 episodes, ResNet-18 40 episodes. It is "quota strength 0" on that base.
"Quota strength 0" on the other base is the measured estimator at 50% margin (already run).

## (a) Harm reduction (secondary)
For each quota arm: slow-tier class accuracy of the quota arm MINUS that of its own unconstrained base (quota on 50% margin minus 50% margin;
quota on penalty 4 minus penalty 4), paired over the held-out seeds, mean with 95% Student-t interval, per partition. In the normal partition,
where no slow-tier classes exist, the mean of the 3 worst classes is used and labelled as such (as in ANALYSIS_v1). TAA and final accuracy
differences against the base are reported beside it.
- Wording: "reduces the harm" only if the interval of the slow-tier difference (quota minus base) lies above 0; otherwise "harm reduction not shown".
- The share of the base's loss that is removed is reported as 1 - (quota minus measured-5%) / (base minus measured-5%), from the means, with a
  percentile bootstrap interval over seeds (10,000 resamples, seed 1); it is reported only where the base's loss interval lies below 0.
- Status: CNN, strength 0.5 on the 50% margin: EXPLORATORY (both sides were read before this addendum). CNN, strength 0.5 on penalty 4:
  the quota side was read, the base was not; labelled exploratory as well. CNN strengths 0.25 and 1.0 and all ResNet-18 contrasts: CONFIRMATORY.
- ResNet-18: the arms are those of SELECT_v1_resnet (quota 0.5 on the 50% margin; quota 1.0 on penalty 4); no curve was planned for ResNet-18
  and none is added. Lower confidence (three development seeds) is stated as before.

## (b) Quota dose-response (secondary; CNN)
Strengths 0, 0.25, 0.5, 1.0 on both bases, both partitions. For each strength: TAA, final accuracy and slow-tier class accuracy (3 worst
classes in the normal partition) as paired differences against measured-5% (unadjusted 95% t intervals) and against strength 0.
Trend test: for every seed the least-squares slope of the metric on the strength (four points) is computed; the test is a two-sided one-sample
t test of the 20 slopes against 0, reported as mean slope per unit of strength with its 95% interval. Four trend tests per base and partition
are not adjusted (secondary); a trend is called "shown" only if its interval excludes 0.

## (c) Three-level wording for class protection (secondary; every arm, each partition)
From the paired difference of slow-tier class accuracy against measured-5% (3 worst classes in the normal partition):
- "harm shown": upper bound of the 95% interval < 0;
- "protection shown": lower bound >= -2 points;
- "inconclusive": otherwise.
If both conditions hold (interval inside [-2, 0)), "protection shown" is reported with the note "small loss shown".
This wording is given in a separate column AFTER the primary ANALYSIS_v1 verdict ("protects the slow tier" / "protection not shown"), which
it does not replace. "Inconclusive" here refers to the width of an interval; it is kept apart from the hardware wording "inconclusive
(predicted power ...)" by always naming which of the two is meant.

## Withdrawn wording
ANALYSIS_v1 defined the term "candidate rule". No CNN setting met it. The term is not used for any result from now on.

## Deviations
Listed in the pass-6 report.
