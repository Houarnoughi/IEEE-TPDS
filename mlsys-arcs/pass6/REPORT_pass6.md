# ARCS-OPT pass 6 — revision for the TPDS reviewers (2026-11-24 16:10 to 2026-11-25)

Workspace `~/mlsys-arcs/pass6/`. Passes 1-5 are read-only and unchanged; every new number stands next to the frozen ones.
Manifests (SHA-256, frozen before the runs they cover): `ARCSOPT_PASS6_v1_partA.json` `902ed6f5d3dc11c0…`, `ARCSOPT_PASS6_v1_partB.json` `2c176816198c7829…`,
`PHYSICAL_v1.json` `f6fcc21a4c78e224…`. TAA = time-averaged accuracy (called AUC in passes 1-5). Intervals are paired 95% Student-t over 20 held-out
pairs (replay) or over episode seeds (physical); "helps" = at least 1.0 pp and interval above zero; Holm inside each family.

## 1. What changed in the claims
| Claim | Before | After pass 6 |
|---|---|---|
| Measured costs help | +2.74 pp (CNN, 24 clients), devices +2.55 pp | **stronger**: also +1.24 to +2.55 pp at 100-200 clients, +14.80 pp for ResNet-18; miss rate 21.3% → 4.2%; devices +1.09 pp in the controlled setup |
| Search, planning, RL, tuning add nothing | planning and RL on development seeds only | **stronger, and bounded**: held-out, none helps; CP-SAT worse at 200 clients; claim limited to our decoder, proxy and budgets |
| "The loss-seeking utility fails" | stated generally against an unguarded baseline | **weaker and reframed**: a *naive* loss-seeking utility fails *with defective clients*; Oort's safeguards recover 3.64 pp; quality checks add 1.64-2.47 pp beyond Oort |
| A learned signal adds about 1 pp over a rule | +0.83 pp pooled | unchanged; now also: costs 0.52 pp when its scoring time is charged; worse than the rule on FEMNIST + noise (−0.54 pp); about 1 pp at scale under mild noise; no clear effect on CIFAR-10 at 30% noise |
| Replay matches the devices in 12 of 13 contrasts | one unexplained disagreement | **stronger**: 19 of 20; the disagreement is explained by trajectory noise and did not reproduce |

## 2. Results by family (replay, held-out)
**A. Planning and RL on held-out pairs (9200-9219, Holm 16).** Arm minus greedy: planner H6 −0.68 [−1.01, −0.34] (no coupling), −0.21 [−0.66, 0.24],
−0.39 [−0.96, 0.18], −0.64 [−1.21, −0.08] (coupled A, B, C); oracle planner −0.14 [−0.40, 0.13], +0.38 [−0.19, 0.95], −0.43 [−0.98, 0.11], −0.29 [−0.99, 0.41];
CP-SAT −0.12 [−0.28, 0.05], −0.60 [−0.79, −0.42], −0.54 [−0.87, −0.20], −0.33 [−0.64, −0.01]; PPO +0.01 [−0.11, 0.13] and −0.09 [−0.24, 0.05] in its training
regime, −0.07 [−0.23, 0.09] and −0.06 [−0.18, 0.06] transferred. No "helps". Rerun-versus-frozen consistency of the pass-2 arms: mean −0.01 pp, SD 0.17.

**Headroom on all 20 pairs.** Pass-4 regimes: 4.21, 8.44, 10.91, 13.16, 6.12, 15.36, 11.70, 19.83, 9.74, 10.02 pp (10-pair values were 4.10 … 10.65).
Learned-signal share on 20 pairs: 26, 7, 70, 58, 43, 56, 71, 74, 49, 30%. Shares moved by at most 6 points in 14 of 17 regimes; exceptions: skew + pixel
permutation (55 → 30%), repeated images (7 → −1%), skew + repeated images (5 → 17%).

**B. Oort with its safeguards (pairs 9800-9819).** Selected on development seeds (cut-off 0.95, participation cap 10): +3.64 [2.95, 4.33] over the naive
utility pooled over ten regimes; public defaults +2.14 [1.23, 3.05]. Helps in 13 of 17 regimes, hurts in none (FEMNIST natural: +2.13 [1.56, 2.70]).
Beyond Oort: learned +2.47 [1.87, 3.07], loss rule +1.64 [1.10, 2.18], FLTrust score +1.80 [1.19, 2.41] (Holm p < 0.001 each). Oort closes 60% of the
naive-to-learned gap (35% with defaults). Ablations (six regimes, Holm 6; effect of removing): participation cap −1.32 [−1.92, −0.72]; duration penalty
and pacer −1.46 [−1.90, −1.03]; exploration −0.84 [−1.37, −0.31]; probabilistic sampling −0.28 [−0.56, −0.00] (not significant after Holm);
clipping −0.15 [−0.30, 0.00] (not significant); all removed −2.91 [−4.10, −1.71] = 92% of Oort's 3.17 pp there. Defective share of accepted updates
under 80% noise: naive 0.84, Oort 0.40, learned 0.05.

**F. Privacy-compatible signal (loss rule without coverage).** +3.54 [2.80, 4.27] pooled = 58% of the learned gain, 32% of the 20-pair headroom;
hurts with no defect (−1.44 [−2.27, −0.60]), under skew (−1.69 [−2.95, −0.42]) and under repeated images (−3.00 [−4.17, −1.83]).

**G. Scoring time charged inside the deadline (CPU worst case: 0.360 s learned, 0.167 s FLTrust).** Learned −0.52 [−0.79, −0.24] (gain over naive
+6.23 → +5.71 [4.91, 6.52]); FLTrust score −0.49 [−0.66, −0.33] (+5.53 → +5.04).

**C. Scale (pairs 10000-10019; recorded 4G/LTE dynamics).** Measured − nominal: +2.03 [1.69, 2.36], +1.24 [1.00, 1.47], +2.55 [2.28, 2.82], +1.75 [1.45, 2.05]
for (N, K) = (100, 10), (100, 20), (200, 10), (200, 20); miss rate 7.3/5.7/8.2/7.1% against 30.2/24.5/32.9/29.1%. CP-SAT − greedy: −0.17, −0.10, −0.47, −0.26
(naive signal) and −0.04, −0.01, −0.22, −1.00 (learned signal, 30% noise); decision 42-140 ms against 1.5-2.8 ms. Quality, class-dependent noise: learned
+7.28, +7.44, +4.29, +7.19; rule +5.86, +6.22, +2.86, +5.76; FLTrust +7.38, +7.41, +3.20, +6.45; Oort +8.25, +8.19, +3.58, +6.73 (all help). 30% noise: learned
+1.12, +1.20, +0.90, +1.36; rule +0.66, +0.83, +0.47, +0.70; FLTrust +1.23, +1.26, −0.03, +0.64; Oort +3.92, +3.17, +3.19, +2.74; sampled-pool headroom 5.22,
4.67, 3.40, 3.04 pp (lower bound).

**D. CIFAR-10, ImageNet-pretrained ResNet-18 (pairs 10200-10219).** Measured − nominal +14.80 [12.18, 17.41]; miss rate 5.3% against 59.9%; wasted bytes
2.6% against 14.5%. CP-SAT − greedy −0.50 [−1.35, 0.35] and −0.41 [−1.24, 0.42]. Naive − random +7.22 (no defect). 30% noise (sampled headroom 10.84):
learned −1.01 [−2.35, 0.33], rule +0.14, FLTrust +0.55, Oort −0.94 (no clear effect). 80% noise (headroom 12.97): learned +2.48 [1.21, 3.75],
rule +2.30 [0.98, 3.62], FLTrust +3.25 [1.86, 4.64] help; Oort +0.69 [−1.41, 2.79]. Feasible slots (available and on time with the smallest profile):
Pi 3B+ 5%, Pi 4B 60%, Pi 5 83% (FP32: 0%, 2.5%, 62%): not degenerate, Pi 3B+ marginal.

**Systems metrics** (Table 7 of the paper; `out/RESULTS_familyA.txt`, `out/RESULTS_pass6.txt`): nominal → measured costs: miss rate 21.3 → 4.2%, wasted
0.28 → 0.10 MB, median round 4.01 → 3.37 s, time to 70% 20 → 16 s. Planner decision 197 ms (p95 916 ms) = 5.5% of a round. Scoring: learned 46 ms GPU /
360 ms CPU at K = 6 (1.6% / 12% of a round), 158 ms / 1.2 s at K = 20, 0.53 s / 9.2 s for ResNet-18; FLTrust score 79-123 ms GPU, 167 ms CPU (1.4 s ResNet-18).

## 3. Physical results (pass 6; not pooled with earlier passes)
| Contrast | n | Devices | Replay | Agree |
|---|---|---|---|---|
| Costs, controlled (all Pis shaped, governor fixed, clients pinned) | 12 | +1.09 [0.56, 1.62], 12/12 | +0.61 [0.10, 1.13] | yes |
| Costs, contended (unpinned, 4 background jobs) | 8 | +2.00 [1.17, 2.84] | +2.26 | yes |
| Costs, without the Pi 4B | 8 | +2.94 [1.51, 4.38] | +2.60 | yes |
| Learned − naive, 80% noise | 12 | +8.16 [5.23, 11.09], 12/12 | +7.54 | yes |
| Loss rule − naive, 80% noise | 12 | +5.06 [2.30, 7.82], 12/12 | +4.79 | yes |
| Learned − loss rule, 80% noise | 12 | +3.10 [0.97, 5.23] | +2.74 | yes |
| Pass-3 signal − naive, label skew (rerun of the disagreement) | 16 | −1.39 [−3.94, 1.16] | −2.27 [−4.47, −0.06] | yes |
| Costs, ResNet-18 | 2 of 4 | +4.33 [−7.14, 15.80] | +0.07 (4 seeds) | inconclusive |
- Contention: server-host clients 0.25 → 0.67 s and 0.08 → 0.63 s; server aggregation + scoring 9 → 178 ms; Pi completions +1 to +6%; contrast difference
  +0.67 [0.01, 1.34]. Without the Pi 4B: difference +1.62 [0.57, 2.67].
- Observed / predicted completion (controlled): Pi 5 0.99-1.00, Pi 4B 0.96-0.98, Pi 3B+ 0.98-1.02; ResNet-18: 1.11, 1.06, 1.00.
- Governor (post hoc): CNN job 0.396 → 0.400 s (Pi 5, +1.0%) and 1.209 → 1.225 s (Pi 4B, +1.3%) under `ondemand`; ResNet-18 −7% (2 jobs) and +0.6%.
  Pi 3B+ not measured. No pooling with passes 3-5.
- Label-skew disagreement (post hoc): logs show no timing cause; eight replicate replays of the 16 pass-4 episodes with redrawn mini-batches give
  −2.73 to +0.28 pp (mean −1.80, SD 0.94); the device value −2.24 is inside; the frozen replay run (−0.15) was at the optimistic end. Cause: trajectory noise.
- Replay interference: QUIET_BLOCK
- Network: every pass used Wi-Fi on all boards and the server (wired counters zero since boot); pass-6 link 5520 MHz, −43 to −49 dBm, 433 Mbit/s, no loss
  in 160 pings per condition, RTT deviation 2-45 ms, 1 Mbit/s shaper delivers 0.93-0.96 Mbit/s; server downlink unshaped.

## 4. Deviations from the preregistration and from the plan
1. **Freeze in two parts.** Part A (planning/RL, 20-pair headroom, privacy rule, systems reruns) was frozen and run first; part B (Oort, scale, CIFAR-10,
   scoring charge) was frozen after its development runs and after the family-A result was known. The families are independent.
2. **Code changed after the part-A freeze**: `world6.py`, `controllers6.py`, `nets6.py` gained the scoring-charge option (default off) and the pretrained
   ResNet-18. Check: the pass-6 naive arm differs from the frozen pass-5 one by −0.05 pp [−0.14, 0.03] pooled.
3. **Larger model.** The plan was a ResNet-18 trained from scratch. On a development seed it reached 16% in 33 rounds and needs 31 / 98 / 169 s for 10 local
   steps on the Pi 5 / 4B / 3B+. Replaced before the freeze by an ImageNet-pretrained ResNet-18 fine-tuned at 64×64 with frozen BatchNorm and 5 local steps
   (learning rate chosen between 0.01 and 0.03 on one development seed).
4. **Held-out pairs reused.** Families A, B, F and G ran new arms on the pairs of passes 2 and 5 to pair them with frozen arms; those arms had never been run
   on those pairs. Scale and CIFAR-10 used fresh pairs.
5. **Hindsight reference at scale and for ResNet-18** uses a sampled candidate pool (3K or 12 clients) and fewer selection images: a lower bound. At scale
   it ran only in the 30%-noise regimes.
6. **Three physical episodes lost.** The Pi 3B+ (1 GB) stopped answering at about 03:58 during the fifth ResNet-18 episode: 129 of 132 episodes completed;
   the ResNet-18 cost contrast has 2 of 4 pairs. The retry logic may have started a second client process on the board while the first was still alive.
7. **Runner changed during the queue.** `phys6.py` gained measurement-only timing of the server's aggregation call (from the 14th episode on) and
   `board.py` gained an `ondemand` command; neither changes scheduling, shaping or scoring.
8. **Replay ran during the physical queue**, confined to cores 0,1,4,5 and the second GPU, as written in the physical manifest. A quiet rerun of the affected
   episodes on all five devices was not possible after the Pi 3B+ failed (see the replay-interference check).
9. **Post hoc work (not preregistered):** governor check; replicate study of the pass-4 skew episodes; replay-interference check on four devices;
   feasibility audit; ResNet-18 scoring benchmark. The six `ondemand` cost episodes of the governor check could not run (Pi 3B+ down).
10. **Three CIFAR-10 oracle jobs crashed on GPU memory** and were rerun with the same commands (runners skip finished outputs). The `dev1` and `heldA`
    stages were stopped and restarted once to confine them to cores; no output was affected.
11. **Oort port.** Statistical utility from the reported root-mean-square loss; a late client's duration is recorded as 1.5 × deadline; Oort proposes 1.3 K
    clients and the common decoder assigns profiles. The "selected" setting was chosen on development seeds; the public defaults are reported next to it.
12. **Testbed assumption corrected.** The brief said the Pi 5 and Pi 3B+ were wired; the machines show Wi-Fi for all, in every pass.
13. **Development sanity runs at scale** used 5 seeds (one regime: 4) and tuned nothing.
14. **Paper.** The method diagram and the per-regime learned-vs-rule panel were removed for space; the hyperparameter appendix is supplementary material.
    The TPDS-specific page limit could not be read from the official page; the IEEE Computer Society guide gives 100-200 words for the abstract and
    overlength charges beyond 12 pages. The paper has 16 pages.
15. **A count I reported during the work was wrong**: shares moved by at most 6 points in 14 of 17 regimes, not 16.
16. **No citation-policy file and no `~/papers/arcs-tpds/related/` folder exist on the machine**; the policy was applied as stated in the request.

## 5. Count audit (from logs and manifests)
| Pass | Replay clients | Regimes | Held-out pairs | Physical preregistered / completed | Smoke |
|---|---|---|---|---|---|
| 1 | 24 | 2 | 12 (+12 RL) | 450 timing runs | – |
| 2 | 24 | 2 (+3 coupled, development) | 20 (9200-9219) | 216 + 432 timing runs | – |
| 3 | 24 | 4 | 20 (9300-9319) | 20 / 20 FL episodes | 1 |
| 4 | 24 | 10 | 20 (9600-9619) | 132 / 132 | 1 |
| 5 | 24 | 17 | 20 (9800-9819) | 48 / 48 | 1 |
| 6 | 24, 100, 200 | 32 (+3 coupled) | 20 (10000-10019, 10200-10219; 9200s and 9800s reused) | 132 / 129 | 4 (+2 post hoc) |
Passes 3-5: **200** preregistered and completed physical FL episodes (the paper's old "180" counted passes 4-5 only; pass 3's episodes were preregistered).
Pass-6 runs: development 920; family A 640; other held-out 4,920 (including 120 hindsight runs); 20-pair headroom 170; replicate study 384;
physical 129 + 132 replay predictions.

## 6. Boards
BOARDS_BLOCK

## 7. References
Added, each confirmed from the publisher's Crossref deposit and DOI: Deng et al., AUCTION, IEEE TPDS 33(8) 2022 (Q1); Morafah et al., ClipFL, ACM TOMPECS 10(2)
2025; Pan et al., IEEE TMC 23(6) 2024 (Q1); Xu et al., IEEE TMC 23(5) 2024 (Q1); Luo et al., IEEE TMC 23(10) 2024 (Q1); Rodio et al., IEEE/ACM ToN 32(2) 2024
(Q1); Yang et al., IEEE TPDS 36(8) 2025 (Q1); Gui et al. (Sophon), IEEE TDSC 22(6) 2025 (Q1); van der Hooft et al., IEEE Commun. Lett. 20(11) 2016 (trace
dataset); He et al., CVPR 2016 (CORE A*). arXiv entries cited: Fashion-MNIST, LEAF (datasets without an archival version) and PPO (arXiv only); the
Dirichlet-partition arXiv citation was dropped. One technical report (CIFAR-10). We read these papers' records and abstracts, not their full texts.

## 8. Paths and commands
- Code `aopt6/`: `world6.py`, `controllers6.py` (Oort port), `nets6.py`, `run6.py`, `run6a.py` (pass-2 environment), `run6h.py`, `phys6.py`, `phys_client6.py`,
  `profile6.py`, `board.py`, `restore_verify.py`, `posthoc_phys.py`, `diag_skew.py`, `feas6.py`, `bench_scoring.py`, `analyze6.py`, `analyzeA.py`, `analyzeE.py`.
- Results: `out/RESULTS_pass6.txt`, `out/RESULTS_familyA.txt`, `out/RESULTS_physical.txt`, `out/summary6.json`, `out/familyA.json`, `out/summaryE.json`,
  `out/diag_skew.json`, `out/cost_table6.json`, `out/feas_*.json`, `out/bench_scoring_*.json`; raw runs in `out/runs/`, `out/phys/`.
- Boards: `board_state_orig/`, `board_changes.log`.
- Re-run (resumable): `./run_stage.sh <tag> <n> logs/<tag>.cmds [cpus] [gpus]`; `./run_phys.sh`; `python aopt6/analyze6.py`; `python aopt6/analyzeA.py`;
  `python aopt6/analyzeE.py`; paper: `cd ~/papers/arcs-tpds && python3 -I data/extract.py && python3 -I data/extract6.py && python3 assemble.py && ./build.sh`.
