# ARCS-OPT pass 4 — consolidated report (2026-11-23 11:56 to 2026-11-24 00:56, 13 h wall)

## Main result
The value-signal result survives subtler defects and larger physical samples; the skew failure is bounded, not fixed.
- **Selected signal `lcval+div`** (frozen on development seeds): the pass-3 history features plus a label distribution inferred from each
  update, scores on a 200-image server validation set, and a class-coverage step in the decode.
- **Held-out, 20 fresh pairs per regime:** it HELPS in 8 of 10 regimes, has no clear effect in 2 (plain skew, skew + feature
  corruption) and hurts in none. It beats the pass-3 signal in all 10 (+1.3 to +4.8 pp, every interval above zero).
- **Skew (frozen rule): BOUNDED, not fixed.** Plain skew +0.59 pp (−0.70 to +1.88); ordinary +1.10 pp (0.47 to 1.74). The pass-3 signal
  hurts on the same pairs: −4.12 pp under skew, −0.75 pp ordinary.
- **Physical (52 paired episode seeds, 132 episodes, none failed):** all four primary contrasts agree with replay in sign and size.
- **Cost of the result:** two assumptions beyond standard FL (server-held labelled data; inspecting individual updates). 81 % of the
  held-out gain remains without the validation set, but that version hurts in the ordinary regime.

## 1. Skew failure (development, then held-out)
- Pass-3 features refitted on pass-4 episodes still hurt under skew (dev −2.46 pp; with coverage −1.65), so the failure is in the
  features, not the training data. High local loss and low agreement mark both "bad" and "unusual" clients.
- What changes the sign under skew on development seeds is the coverage step (proxy + coverage +1.48; label + coverage +1.86).
- No design recovered much of the skew headroom (held-out 8.1 pp; best arm, coverage on the proxy, +1.42 pp = 20 %).

## 2–3. Held-out per regime (AUC pp over the proxy; verdict by the frozen rule; share = of the oracle headroom on 10 pairs)
| Regime | Headroom | `lcval+div` | Verdict | Share | Pass-3 signal | Verdict |
|---|---|---|---|---|---|---|
| Ordinary | 4.10 | +1.10 (0.47 to 1.74) | helps | 31 % | −0.75 (−1.14 to −0.36) | hurts |
| Skew | 8.07 | +0.59 (−0.70 to 1.88) | no clear effect | 6 % | −4.12 (−5.73 to −2.52) | hurts |
| Label noise 80 % | 10.29 | +7.64 (6.18 to 9.10) | helps | 74 % | +6.16 (4.74 to 7.58) | helps |
| Skew + noise 80 % | 13.46 | +7.61 (5.75 to 9.46) | helps | 58 % | +3.63 (1.33 to 5.93) | helps |
| Label noise 30 % | 5.78 | +2.66 (1.56 to 3.76) | helps | 47 % | +1.41 (0.30 to 2.52) | helps |
| Skew + noise 30 % | 16.13 | +8.55 (6.10 to 11.01) | helps | 62 % | +4.00 (1.24 to 6.75) | helps |
| Class-dependent noise 40 % | 11.30 | +8.32 (6.86 to 9.78) | helps | 72 % | +6.04 (4.35 to 7.73) | helps |
| Skew + class-dependent | 20.38 | +14.69 (12.79 to 16.60) | helps | 71 % | +11.10 (8.98 to 13.21) | helps |
| Feature corruption | 9.58 | +4.82 (3.48 to 6.16) | helps | 51 % | +2.38 (1.42 to 3.33) | helps |
| Skew + feature corruption | 10.65 | +3.02 (−2.05 to 8.08) | no clear effect | 55 % | −1.76 (−6.65 to 3.13) | no clear effect |
- Defective clients are one third of clients in every defect regime. Minimum-headroom gate (dev, ≥ 5 pp): all regimes but ordinary.
- Skew + feature corruption has a paired SD near 11 pp; a few pairs dominate, so its verdict is weak in both directions.
- Other frozen arms: label + coverage without validation (`lc+div`) helps in 6, no clear effect in 3, HURTS in ordinary
  (−0.99, −1.74 to −0.24). Coverage on the proxy alone helps in skew (+1.42), skew + noise 30 % (+1.03) and skew + feature corruption (+1.50).
- The proxy is worse than random selection in five defect regimes (−1.7 to −7.3 pp).

## 4. Physical versus replay (same seeds, schedules and cost table)
| Contrast | Episodes | Physical | Replay |
|---|---|---|---|
| `lcval+div` − proxy, noise 80 % | 12 | +10.08 (7.78 to 12.38), 12/12 | +9.69 (7.01 to 12.38) |
| pass-3 signal − proxy, noise 80 % | 12 | +7.97 (4.78 to 11.16), 11/12 | +8.13 (4.51 to 11.75) |
| `lcval+div` − proxy, noise 30 % | 12 | +1.60 (0.62 to 2.58), 11/12 | +1.56 (0.41 to 2.70) |
| `lcval+div` − proxy, plain skew | 16 | +2.11 (0.43 to 3.78), 13/16 | +3.42 (1.87 to 4.97) |
| pass-3 signal − proxy, plain skew | 16 | −2.24 (−3.84 to −0.63), 5/16 | −0.15 (−2.13 to 1.84) |
| measured − nominal costs, ordinary | 12 | +2.55 (1.39 to 3.70), 12/12 | +2.50 (1.40 to 3.61) |
- **One disagreement:** replay did not predict the pass-3 signal's physical harm under skew (physical minus replay for that arm
  −1.94 pp, −3.75 to −0.14). All other physical-minus-replay differences have intervals that include zero (|mean| ≤ 1.2 pp).
- Observed over predicted completion: Pi 5 0.98–1.00, Pi 4 1.02–1.05, Pi 3 0.99–1.03; workstation processes 0.8–1.9× on sub-0.3 s jobs.
- Setup: 20 logical clients, one per device per round, 3 s deadline, Pi 5 and Pi 3 shaped per round, **Pi 4 unshaped**. Partition and
  defective set now change with every episode seed. Episodes of the faster arms often end at the 60-round cap before 100 s (same in replay).
- The physical setting (20 clients, one per device) is not the held-out replay setting (24 clients), so sizes are not comparable across the two tables.

## 5. Post hoc additions (requested after the freeze; development seeds only)
**Component ablation** (gain over the proxy, mean of ten regimes; plain = ordinary and skew):
| Arm | Mean | Ordinary | Skew | Eight defect regimes |
|---|---|---|---|---|
| Pass-3 features refitted | +3.23 | −1.16 | −2.46 | +4.49 |
| Coverage alone (proxy signal) | +0.70 | +0.46 | +1.48 | +0.64 |
| Label distribution alone | +4.16 | −0.87 | +0.22 | +5.28 |
| Validation scoring alone | +4.23 | +0.77 | −2.23 | +5.48 |
| Label distribution + coverage | +5.32 | −0.51 | +1.86 | +6.48 |
| Validation + coverage (run post hoc) | +5.33 | +0.93 | −0.30 | +6.58 |
| Label distribution + validation | +5.05 | +1.26 | −1.12 | +6.29 |
| All three (selected) | +6.07 | +1.52 | +0.42 | +7.34 |
- The validation set adds 0.75 pp on development (88 % of the gain without it) and 1.13 pp on held-out (4.77 of 5.90 = 81 %).
  Its visible role is the ordinary regime, where both arms without it are negative.
**Validation-set size** (subsets of the 200 images): 200: +6.07; 100: +5.90 (frozen model) / +5.93 (refitted); 50: +5.81 (frozen
model) / +4.98 (refitted, skew −1.56); 0 (`lc+div`): +5.32. One fit per size, so the 50-image refit drop may be fit noise.
**Development versus held-out** (mean of ten regimes): `lcval+div` +6.07 → +5.90 (−0.17). Arms not picked by a maximum drift
similarly: `lc+div` −0.55, pass-3 signal −0.18, coverage on proxy −0.05. Selection inflation is small relative to the effect.

## 6. Validation-set provenance and added assumptions
- **Provenance:** development: 200 images from the 10,000 training-file images never given to clients (index sets verified disjoint).
  Held-out and physical: positions 4800–4999 of the official test file. They are never scored (scoring uses 5000–9999; the oracle
  uses 0–4799) and are disjoint from client data, but they are test-distribution images. A shifted or noisy server set was not tested.
- **Assumptions beyond standard FL:**
  1. The server holds clean labelled data from the target distribution (200 images here).
  2. The server reads individual client updates: output-layer bias and rows (label-distribution inference), plus the agreement
     features already used in pass 3. This is incompatible with secure aggregation and is a privacy leak by design.
  3. The value model is fitted offline on simulated episodes of the same task, with a hindsight oracle that needs 4,800 labelled
     images, and on the same defect families it is later tested on.
  4. Extra server work per round: about 2K + 2 forward passes over the validation set (not charged to round time).

## 7. Failed designs and deviations
| Item | Handling |
|---|---|
| Additive feature noise made local training diverge on some fitting seeds | Replaced before the freeze by a fixed pixel permutation (`REGIMES_v2`); v1 outputs kept |
| Second fitting round on episodes chosen by the new signal | Not better (+5.34 vs +6.07); not carried forward |
| First physical calibration ran under development load | Discarded; recalibrated under the final load before any episode |
| Episodes are not bitwise reproducible on GPU (about 0.5 pp between identical runs) | Disclosed in the manifest; all contrasts are paired means |
| Stage runner first put all jobs of one kind on the slower GPU | Performance only; rerun balanced |
| Oracle run on 10 of 20 held-out pairs | Frozen in the manifest for cost; shares use those 10 pairs |

## 8. Strongest rival explanation and narrowest claim
- **Rival:** the gain is mostly "avoid clients with high local loss, then spread picks over classes". In every defect regime a single
  feature, last local loss, separates defective from clean clients almost perfectly once seen, including at 30 % noise; the new
  features mainly stop that rule from misfiring on clean, unusual clients. The value model was also fitted on the same defect
  families it was tested on (new seeds, not new defect types), with defects that are synthetic and affect one third of clients.
  A defect that does not raise local loss, or a leave-one-defect-out test, could change the picture.
- **Narrowest claim:** on a profiled Fashion-MNIST CNN workload in calibrated replay, with the main contrasts confirmed in 132
  physical episodes on five devices, a value signal fitted on development episodes that uses a 200-image server validation set and
  per-update label-distribution inference (i) recovers 47–74 % of the participant-selection headroom under 30–80 % label noise,
  class-dependent noise and pixel-permutation corruption affecting a third of clients, (ii) does not hurt under plain label skew or
  in the ordinary regime, where the pass-3 signal does, and (iii) recovers almost none of the skew headroom itself.

## 9. Reproduction
- **Workspace:** `~/mlsys-arcs/pass4/` (untracked). Passes 1–3 imported read-only; other projects untouched. Boards: `~/arcsopt_pass4/`
  (client, codec, base images); shapers confirmed cleared.
- **Manifests:** `ARCSOPT_PASS4_v1.json` (`2787ff8acfc3…`, frozen before any held-out run or physical episode; frozen code and
  models unchanged), `PHYSICAL_v1.json` (`7d7e93646366…`), `REGIMES_v2.json` (`7d7b2d2052f0…`; v1 `fce39613bf4f…` superseded).
  Written after the freeze: `heldout4.py`, `analyze4.py`, `posthoc4.py`, `posthoc_tables.py`. 1,859 artifact hashes: `MANIFEST_SHA256SUMS.txt`.
- **Results:** `out/RESULTS_pass4.txt` (`7b0340a026be…`), `out/POSTHOC_pass4.txt` (`1c598c30ccae…`), `out/DEV_TABLE.txt`,
  `out/heldout_summary.json`, `out/value_fit.json`, `out/value_model_lcval.pt` (`d171e9f193b5…`); raw runs in `out/dev/`,
  `out/heldout/`, `out/phys/`, `out/posthoc/`; failed designs in `out/dev_failed_featnoise/`, `out/records_failed_featnoise/`, `out/phys_precal/`.
- **Commands** (from the workspace, `P=~/research/arcs-opt/.venv/bin/python`; all runners skip existing outputs):
  `$P aopt4/dev4.py collect|headroom|arms <regime> <gpu> [arms]`; `$P aopt4/fit4.py`; `$P aopt4/table4.py`; `./run_heldout.sh`;
  `$P aopt4/phys4.py ship`, `calibrate`, `physical|replay <experiment> <arm> <episode>` (or `./run_phys.sh`); `./run_posthoc.sh`;
  `$P aopt4/analyze4.py`; `$P aopt4/posthoc_tables.py`; `$P -m pytest -q tests/test_core4.py` (4 pass).
- **Compute:** 13 h wall. Held-out 1,300 runs; development about 1,700 runs plus 160 fitting episodes; post hoc 500 runs plus 120
  fitting episodes; physical 132 episodes plus one smoke episode (about 7 h of board time) and 132 replay predictions. No installs,
  paid compute or uploads.
