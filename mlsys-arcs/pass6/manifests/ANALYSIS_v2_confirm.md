# ANALYSIS_v2_confirm: confirmation of the full-strength data-share quota on fresh seeds

Frozen 2026-11-26, about 23:15 (+04), before any episode on the confirmation seeds was run (one technical dry run of the baseline arm on
seed 29999, which is not in the confirmation set, checked that the runner accepts seeds in this range; its result was not looked at beyond
"file written").

## Why (decision rule fixed by the user before the readout)
Rule: "if the quota curve shows a strength whose correlated slow-tier point estimate is >= -2 with TAA gain > 0, preregister a confirmation on
new, never-used seeds: that one strength against measured 5%, the same -2 rule; run it if the machine time is under about 48 h."
Readout (20 held-out seeds 9800-9819, secondary analysis ANALYSIS_v1_addendum_harm, strength 1.0 confirmatory there): quota at 1.0 x data share,
correlated partition, against measured 5%: on the 50% margin slow-tier classes +1.9 [-5.2, 8.9], TAA +0.97 [0.48, 1.46]; on duration penalty 4
slow-tier classes -0.6 [-7.8, 6.6], TAA +1.04 [0.55, 1.54]. Strengths 0.25 and 0.5 do not qualify (-13.6/-14.4 and -7.6/-9.5).
The strength was therefore picked after seeing the curve (winner's curse is possible); this is the reason for fresh seeds.
The rule is applied as written; it was not changed after the readout. Primary ANALYSIS_v1 verdicts stay as they are.

## Design
- Strength: 1.0 x data share (the one qualifying strength). It qualifies on both bases, so both are run:
  PRIMARY arm: quota 1.0 on the measured estimator with 50% margin (`est:meas:50:pq1`), chosen as primary because it is the simpler rule
  (one margin, no penalty exponent); SECONDARY arm: quota 1.0 on duration penalty 4 (`est:meas:5:dp4:pq1`). Baseline: `est:meas:5`.
- Seeds: 30000-30239 (240 seeds), never used in any pass (development, held-out, hardware). CNN workload, sealed runner aopt6_v5, split "heldout".
- Number of seeds: from the held-out SD of the paired slow-tier difference (15.1 and 15.4 points), a 95% half-width of 2 points needs 221 and
  232 seeds; 240 are used for both arms.
- Partitions: correlated (`ordinary_tierskew`) and normal (`ordinary_L0`, `ordinary`, `ordinary_L20`, averaged per seed), reported separately.
- Episodes: 3 arms x 4 regimes x 240 seeds = 2,880; about 3-4 machine hours (3.9 s wall per episode observed with three processes).
- No interim look: results are read once, when all 2,880 files exist. Missing files are rerun before the readout; none is discarded.

## Analysis (same rules as ANALYSIS_v1; nothing new)
For each arm against measured 5%, per partition: paired mean difference and 95% Student-t interval of TAA, final accuracy, worst-class
accuracy, mean of the 3 worst classes, slow-tier class accuracy (correlated partition only).
- PRIMARY verdict (primary arm, correlated partition): "protects the slow tier" only if the LOWER bound of the 95% interval of the slow-tier
  class difference is >= -2 points; otherwise "protection not shown".
- "keeps the gain": only if the 95% interval of the TAA difference lies above 0 (reported for the correlated and the normal partition).
- The quota at full strength is called confirmed only if the primary arm protects the slow tier in the correlated partition AND keeps the
  gain in the normal partition. Anything else is reported as not confirmed, with the intervals.
- Secondary arm: same verdicts, labelled secondary; Holm over the two arms for the TAA tests within each partition.
- Three-level wording (harm shown / protection shown / inconclusive (interval)) is given as a second column, as in the addendum.
- Mean of the 3 worst classes in the normal partition, with the same -2 bound, is reported as "protects the worst classes" (secondary).
- Power note: with a half-width near 2 points, "protects" requires an observed slow-tier difference of about 0 or better; if the true
  difference is about -2, the verdict will most likely be "protection not shown". This is intended (the rule is protective).
- The 20-seed held-out estimate and this confirmation are not pooled.

## Deviations
Listed in the pass-6 report.
