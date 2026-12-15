# ARCS-OPT pass 5 — consolidated report (2026-11-24, 05:40 to 13:20, 7 h 40 min wall)

## Main result
The rival explanation is mostly right, and the paper's claim has to move from "a learned value signal" to "quality-aware selection".
- **A simple rule explains 86 % of the gain.** Excluding clients whose recent local loss is far above the median, then applying the
  class-coverage step, gains +5.28 pp over the proxy pooled over the ten pass-4 regimes; `lcval+div` gains +6.11 pp. Difference +0.83 pp (0.25 to 1.42).
- **A prior-work score does as well as the rule.** FLTrust's trust score, used as a selection signal through the same decoder, gains
  +5.45 pp; `lcval+div` is +0.67 pp better (0.28 to 1.05).
- **What `lcval+div` still adds:** it wins clearly without label skew (+1.8 to +3.1 pp in four defect regimes), on a consistent
  label-remapping defect (+14.4 pp), and it does not hurt where the rule does (ordinary −1.07 pp, repeated-image defect −1.83 pp).
- **Neither method handles a defect that lowers local loss** (clients training on 16 repeated images): `lcval+div` −0.04 and +1.29 pp, both unclear.
- **Generalization across defect types holds** for label noise, class-dependent noise and feature corruption (95–99 % of the in-family gain retained) and partly for label remapping (68 %).
- **Validation-set provenance does not matter** (clean set minus test-file set: −0.07 pp, −0.25 to +0.10).
- **FEMNIST digits (natural writer heterogeneity):** almost no selection headroom; every signal hurts slightly (−0.9 to −1.4 pp). With added
  label defects the signals help, and the rule matches `lcval+div`. Measured costs help (+1.94 pp); CP-SAT equals Greedy.
- **Physical FEMNIST episodes (48, none failed) agree with replay** on every contrast.

## 1. Rival explanation (held-out, 20 fresh pairs; AUC pp over the proxy; Holm over 14 regimes)
| Regime | `lcval+div` | Rule | `lcval+div` − rule | Holm p | Rule explains | Pass-4 held-out |
|---|---|---|---|---|---|---|
| Ordinary | +0.84 (0.04 to 1.65) | −1.07 (−1.79 to −0.35) | +1.92 | 0.012 | n/a | +1.10 |
| Skew | +0.91 (−0.35 to 2.17) | +1.26 (−0.10 to 2.63) | −0.35 | 1.000 | n/a | +0.59 |
| Label noise 80 % | +7.39 | +5.25 | +2.14 | 0.001 | 71 % | +7.64 |
| Skew + noise 80 % | +7.36 | +7.43 | −0.07 | 1.000 | 101 % | +7.61 |
| Label noise 30 % | +2.35 | +0.55 (unclear) | +1.79 | 0.002 | 23 % | +2.66 |
| Skew + noise 30 % | +6.94 | +8.11 | −1.17 | 0.533 | 117 % | +8.55 |
| Class-dependent 40 % | +9.00 | +5.88 | +3.13 | 0.001 | 65 % | +8.32 |
| Skew + class-dependent | +14.85 | +17.11 | −2.26 | 0.012 | 115 % | +14.69 |
| Feature corruption | +4.67 | +1.71 | +2.96 | <0.001 | 37 % | +4.82 |
| Skew + feature corruption | +6.81 | +6.59 | +0.23 | 1.000 | 97 % | +3.02 |
| Repeated images (low loss) | −0.04 (−0.74 to 0.67) | −1.83 (−2.69 to −0.97) | +1.80 | 0.012 | n/a | new |
| Skew + repeated images | +1.29 (−0.30 to 2.89) | +1.03 (−0.28 to 2.34) | +0.26 | 1.000 | n/a | new |
| Label remap | +23.15 | +8.71 | +14.44 | <0.001 | 38 % | new |
| Skew + label remap | +7.53 | +5.72 | +1.81 | 0.761 | 76 % | new |
- **Rule:** value = size × staleness, ×0.05 if the client's last local loss is more than 2 robust z-scores above the median of seen
  clients; then the coverage step. Best of four development settings (+4.66 pp against +6.08 pp for `lcval+div` on development seeds).
- **Against pass 4:** `lcval+div` replicates (pooled +6.11 against +5.90). By the frozen verdict rule the ordinary regime is now "no clear
  effect" (+0.84, below the 1.0 pp threshold) where pass 4 had "helps" (+1.10); skew stays "no clear effect".
- **Pattern:** under label skew the rule is as good or better; without skew `lcval+div` is better. The rule hurts in two regimes with no high-loss defect.
- **Repeated-image defect:** defective clients have lower local loss than clean ones. Headroom 5.0 and 7.0 pp; neither method recovers it.
- **Label remap** turned out to raise local loss (so the rule sees it); headroom 28–29 pp.

## 2. Leave-one-defect-family-out (frozen protocol; in-family reference = fit on all 14 regimes)
| Left-out family | Left-out fit − proxy | In-family fit − proxy | Retained |
|---|---|---|---|
| Uniform label noise (4 regimes) | +5.84 (4.77 to 6.91) | +5.92 | 99 % |
| Class-dependent noise (2) | +11.41 (10.01 to 12.81) | +12.06 | 95 % |
| Feature corruption (2) | +5.79 (4.43 to 7.16) | +5.91 | 98 % |
| Repeated images (2) | +1.28 (0.71 to 1.85) | +0.89 | nothing to retain; 21 % against 15 % of headroom |
| Label remap (2) | +13.62 (11.41 to 15.82) | +19.90 | 68 % (48 % against 70 % of headroom) |
- Left-out fits help in 11 of 12 regimes (Holm p ≤ 0.001); the exception is the non-skew repeated-image regime.
- The largest loss is skew + label remap: −9.42 pp against the in-family fit.
- Fitting on all 14 regimes changes the ten pass-4 regimes by at most 0.64 pp against the frozen pass-4 model.

## 3. Validation-set provenance and sensitivity
- **Clean set** (200 training-file images never given to clients) against the pass-4 set (test-file positions 4800–4999), same pairs:
  pooled −0.07 pp (−0.25 to +0.10), equivalent within the frozen ±1.0 pp margin; largest single regime −0.66 pp. All pass-5 results use the clean set.
- **25 % of the server labels wrong:** −0.41 pp (−0.64 to −0.18) pooled over five regimes; gain over the proxy +3.69 against +4.10.
- **Server set with classes 0–4 only:** −0.63 pp (−1.17 to −0.10); gain +3.47. Worst case −1.4 to −1.5 pp (class-dependent noise).

## 4. Prior work (same decoder, budget and clean validation set; my adaptations, not the authors' code)
| Method | Pooled gain over proxy (ten regimes) | `lcval+div` minus it | Helps / unclear / hurts (12 regimes) |
|---|---|---|---|
| FLTrust score as selection signal | +5.45 (4.80 to 6.09) | +0.67 (0.28 to 1.05) | 8 / 4 / 0 |
| FLTrust aggregation, proxy selection | −2.80 (−3.19 to −2.40) | +8.91 | 0 / 6 / 6 |
| ClipFL-style ranking and pruning | +1.01 (0.63 to 1.39) | +5.10 | 5 / 5 / 2 |
- **Overlap, stated plainly:** scoring client updates against a small clean server set is FLTrust (trust score) and Zeno/ClipFL
  (validation loss or accuracy); inferring label distributions from output-layer updates and selecting for class balance is
  HiCS-FL, Fed-CBS and "class imbalance reduction". None of these components is new here.
- **What differs here:** the scores are used for selection under deadline, byte and device constraints, not for aggregation; and
  FLTrust's own aggregation rule hurts in this setting (6 clients per round, non-IID data, 200-image root set), worst under skew + noise (−12.6 pp).
- `lcval+div` beats the FLTrust-score signal after Holm correction in three regimes only (noise 80 % with and without skew, noise 30 %).
- Literature was checked through search summaries, not full reads; Zeno was reviewed but not implemented (ClipFL covers validation scoring).

## 5. FEMNIST digits, writers as clients
600 client writers (about 115 digit images each), 24 new writers per seed; development and test pools from disjoint writers. Digits
only, so the 10-class CNN and the measured cost table apply unchanged.
| Regime | Headroom | `lcval+div` (Fashion-MNIST model) | FEMNIST-fitted model | Rule | CP-SAT − Greedy |
|---|---|---|---|---|---|
| Natural | 1.38 | −1.40 (hurts) | −0.91 (hurts) | −0.94 (hurts) | +0.07 (−0.16 to 0.30) |
| + 30 % label noise | 8.27 | +4.76 (59 %) | +5.02 (61 %) | +5.31 (62 %) | +0.07 (−0.22 to 0.36) |
| + class-dependent 40 % | 16.32 | +12.11 (78 %) | +12.48 (80 %) | +11.69 (74 %) | −0.05 (−0.23 to 0.14) |
- **Cost contrast (natural):** measured minus nominal estimates +1.94 pp (1.57 to 2.32).
- **Signals:** with natural heterogeneity only there is nothing to select on, and all three hurt. With defects the rule equals or beats
  `lcval+div` (noise 30 %: −0.54 pp, −1.04 to −0.05). The frozen Fashion-MNIST model transfers to FEMNIST almost as well as a refit.
- **Search:** CP-SAT takes 11 ms against 2.7 ms and gains nothing. The coverage step adds nothing on FEMNIST (labels are near-uniform per writer).
**Physical confirmation** (preregistered; 8 paired seeds per experiment; Pi 4 unshaped):
| Contrast | Physical | Replay of the same episodes |
|---|---|---|
| Measured − nominal costs, natural | +1.07 (0.07 to 2.08) | +0.95 (−0.24 to 2.14) |
| `lcval+div` − proxy, 30 % noise | +3.75 (2.55 to 4.96) | +3.33 (1.77 to 4.89) |
| FEMNIST-fitted model − proxy | +4.04 (2.59 to 5.49) | +3.82 (1.94 to 5.71) |
| Rule − proxy | +4.51 (2.70 to 6.32) | +4.60 (2.81 to 6.39) |
| `lcval+div` − rule | −0.76 (−2.22 to 0.71) | −1.27 (−2.53 to −0.01) |
- Replay is slightly optimistic in level for the cost arms (physical minus replay −0.78 and −0.91 pp, intervals below zero): Pi
  completions ran 4–8 % slower than predicted, giving about 5 more deadline failures per episode. Contrasts are unaffected.

## 6. Multiplicity
Holm correction is applied inside each frozen family (14, 12, 36 and 9 tests). Pooled contrasts are single preregistered tests. Verdicts
against the proxy use the pass-4 rule on unadjusted intervals; "A beats B" statements above also require Holm p < 0.05. Families are
not corrected against each other; they answer different questions.

## 7. Failed designs and deviations
| Item | Handling |
|---|---|
| Label remap was meant as a defect that does not raise local loss; on fitting seeds it does | Kept as an extra unseen family; repeated-image defect used for that test |
| FLTrust aggregation hurts in this setting | Reported as is; it is an adaptation with a 200-image root set |
| FEMNIST restricted to digits, one writer per client | Chosen so the profiled CNN and cost table stay valid; stated as a limit |
| First physical smoke episode differed from replay by 3 pp | Single smoke seed; the 48 preregistered episodes agree |

## 8. Strongest remaining rival explanation and narrowest claim
- **Rival:** the benefit is "do not select clients whose updates look bad by any cheap server-side check", and the learned model is one
  of several interchangeable checks. Evidence: the loss rule gets 86 %, FLTrust's score 89 %, and on FEMNIST the rule matches the model.
  The model's residual edge (+0.8 pp pooled) is real on these pairs but small, and comes with a validation set and a fitting step.
  All defects are synthetic and affect a third of clients; with natural heterogeneity alone there is no gain and a small loss.
- **Narrowest claim:** in calibrated replay of two profiled 10-class CNN workloads, confirmed in 180 physical episodes across passes 4–5,
  (i) the standard loss-seeking proxy picks defective clients and is worse than random when a third of clients have label or feature
  defects that raise local loss; (ii) any of three cheap quality-aware signals routed through the same feasibility decoder recovers
  about half to three quarters of the hindsight headroom there; (iii) the learned signal adds about 1 pp over a two-parameter loss rule,
  mainly without label skew, and avoids the rule's small losses in clean regimes; (iv) none of them helps with a defect that lowers local
  loss, or with natural writer heterogeneity; (v) measured cost estimates help on both workloads, and exact search adds nothing.

## 9. Reproduction
- **Workspace:** `~/mlsys-arcs/pass5/` (untracked). Passes 1–4 imported read-only; other projects untouched. Boards: `~/arcsopt_pass5/`; shapers confirmed cleared.
- **Data:** public FEMNIST parquet (Hugging Face `flwrlabs/femnist`, download only) in `data/femnist_raw/`; derived `data/femnist_digits.npz` (`70f87fce8f0a…`).
- **Manifests:** `ARCSOPT_PASS5_v1.json` (`382b1a72d555…`, frozen before any held-out run or physical episode; frozen code and models unchanged),
  `PHYSICAL_v1.json` (`80091090056a…`), `REGIMES_v1.json` (`c2e05e4621d7…`). `analyze5.py` was written after the freeze. 4,654 artifact hashes: `MANIFEST_SHA256SUMS.txt`.
- **Results:** `out/RESULTS_pass5.txt` (`d470d308c51b…`), `out/heldout_summary.json`, `out/DEV_TABLE.txt`; raw runs in `out/runs/dev/`, `out/runs/heldout/`, `out/phys/`.
- **Commands** (from the workspace, `P=~/research/arcs-opt/.venv/bin/python`; runners skip existing outputs):
  `$P -I aopt5/get_femnist.py`; `$P -I aopt5/prep_femnist.py`; `./run_stage.sh devA 6 logs/devA.cmds`; `$P aopt5/fit5.py <name> <regimes>`;
  `./run_stage.sh heldout 6 logs/heldout.cmds`; `$P aopt5/phys5.py ship`, `calibrate`, `physical|replay <experiment> <arm> <episode>` (or `./run_phys.sh`);
  `$P aopt5/devtable5.py`; `$P aopt5/analyze5.py`; `$P -m pytest -q tests/test_core5.py` (5 pass).
- **Compute:** 7 h 40 min wall. Held-out 3,070 runs; development 1,450 runs plus 42 fitting episodes; physical 48 episodes plus one smoke
  episode (about 2.5 h of board time) and 48 replay predictions. No installs, paid compute or uploads; one public dataset download (192 MB).
