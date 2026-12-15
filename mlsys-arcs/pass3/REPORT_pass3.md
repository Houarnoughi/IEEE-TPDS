# ARCS-OPT pass 3 — consolidated report (2026-11-23, 05:35 to 11:10, 5 h 35 min)

## Main result
The utility ceiling is real, and the only thing that moved it was a better value signal, in one kind of regime.
- **There is headroom.** A one-round hindsight selector beats Greedy by 4.7 pp even in the ordinary regime and by 8.5–13.0 pp
  where participants differ (held-out). The pass-2 proxy is barely better than random selection, and with noisy-label clients it is
  4.3 pp *worse* than random because it chases high-loss clients.
- **A learned value signal recovers about half of the headroom where client quality differs** (+6.21 pp, 5.15 to 7.28, 20 of 20
  held-out pairs; 53 %), a quarter when quality and label skew combine, and nothing or less under plain skew or in the ordinary regime.
- **Search, planning and RL still gain nothing once the signal improves.** CP-SAT minus Greedy with the learned signal is
  −0.03 pp in the quality regime; the planning/RL gate failed again, so neither was run on held-out data.
- **Noise-aware offline search does not beat the untuned anchor.** qLogNEHVI again searches more efficiently, and no method's
  finalist beat the anchor on held-out traces (0 of 32 optimizer runs).
- **Physical episodes agree with replay**, in sign and size, for both contrasts tested.

## 1–2. Headroom per regime
The oracle is a **counterfactual, not a controller**: each round it trains every client that would truly meet the deadline, builds a
forward-selection path on evaluation half A using realised loss, and keeps the best prefix of at least three clients. Same K, byte
budget and deadline as Greedy; scored on half B. It is a one-round hindsight reference, not a bound over whole trajectories.
| Regime | Dev headroom (10 seeds) | Held-out headroom (20 pairs) | Greedy proxy − random-feasible (held-out) |
|---|---|---|---|
| Ordinary (Dirichlet 0.3) | +4.81 pp (3.45 to 6.17) | +4.69 pp (4.24 to 5.13) | +1.84 pp (1.14 to 2.55) |
| Skew (2 label shards per client) | +7.59 pp (5.55 to 9.64) | +8.53 pp (7.58 to 9.48) | +2.17 pp (0.90 to 3.43) |
| Quality (one third of clients with 80 % random labels) | +12.21 pp (10.20 to 14.23) | +11.76 pp (10.60 to 12.93) | −4.30 pp (−5.39 to −3.20) |
| Skew + quality | +11.76 pp (9.54 to 13.98) | +13.03 pp (11.89 to 14.17) | −1.14 pp (−2.48 to +0.20) |
- **Minimum-headroom gate (frozen before held-out):** ≥ 5 pp with an interval above 3 pp on development seeds. Skew, quality and
  skew + quality pass; the ordinary regime (4.81) does not and is kept as the reference.

## 3. Value signals (Greedy, held-out, gain over the pass-2 proxy and share of headroom)
| Regime | Oort-style | Agreement-aware | Learned model |
|---|---|---|---|
| Ordinary | −0.23 pp (−5 %) | −0.90 pp (−19 %) | −0.37 pp (−0.94 to +0.20; −8 %) |
| Skew | +0.05 pp (1 %) | −5.37 pp (−63 %) | −1.88 pp (−3.36 to −0.40; −22 %) |
| Quality (primary) | +0.21 pp (2 %) | +4.74 pp (3.44 to 6.04; 40 %) | **+6.21 pp (5.15 to 7.28; 53 %)** |
| Skew + quality | −0.15 pp (−1 %) | −2.87 pp (−22 %) | +3.17 pp (1.93 to 4.42; 24 %) |
- **Signals:** Oort-style = size × last loss + staleness bonus; agreement = how well a client's past updates agreed with the rest of
  their rounds; learned = a small regression on nine server-side history features, fitted on development episodes only (seeds
  300–303) to predict leave-one-out loss reduction.
- In the quality regime the learned signal cuts the share of noisy-label clients among accepted updates from 0.82 to 0.04.
- The Oort-style signal is indistinguishable from the proxy everywhere: both reward high loss.
- Agreement and the learned model **hurt under plain label skew**: honest clients with unusual labels look like bad ones.
- **Search with the same signal (CP-SAT − Greedy):** learned: −0.71 (ordinary), +0.15 (skew), −0.03 (quality), −0.19 pp (skew +
  quality); proxy: −0.10, −0.70, −0.73, −1.40 pp. No gain in any regime; all solves optimal.
- **Planning/RL gate with the learned signal** (duty-cycle + cooldown + quality regime, 10 dev seeds): planner H6 +0.69 pp
  (−0.61 to +1.98); oracle planner +0.98 pp (−0.97 to +2.94). Criterion (≥ 0.5 pp with an interval above zero) **not met**, so
  planning and RL were not evaluated on held-out data and no new RL action space was built.

## 4. Offline search with noise-aware selection
Same setting and scheduler family as pass 2. Budget per optimizer run, equal for all methods: 36 evaluations on 3 runs, then up to
10 candidates re-evaluated on 9 more development pairs (177–187 FL runs in total); finalists chosen on 12-run means; 8 seeds.
| Method | Dev hypervolume at 36 (SD) | vs random (×0.01) | Noise-aware F1: held-out AUC − anchor | Pass-2 rule F1 − anchor | F2: bytes − anchor / AUC − anchor |
|---|---|---|---|---|---|
| Random | 0.6697 (0.0085) | — | −0.15 pp (−0.24 to −0.06) | −0.23 pp | −0.34 MB / −0.12 pp |
| qLogNEHVI | **0.6823** (0.0027) | +1.25 (0.59 to 1.91), 7/8 | −0.18 pp (−0.21 to −0.15) | −0.17 pp | −0.49 MB / −0.19 pp |
| NSGA-II (pymoo) | 0.6737 (0.0091) | +0.40 (−0.54 to +1.34) | −0.15 pp (−0.21 to −0.10) | −0.23 pp | −0.41 MB / −0.17 pp |
| Multi-objective PSO | 0.6672 (0.0097) | −0.25 (−1.40 to +0.90) | −0.18 pp (−0.27 to −0.10) | −0.31 pp | −0.33 MB / −0.12 pp |
- Anchor on held-out: 75.51 % at 11.81 MB. **No F1 finalist beat it (0 of 8 for every method); no F2 finalist kept its accuracy.**
- Re-evaluation shrinks the winner's curse a little for three methods (for example PSO −0.31 → −0.18 pp) but does not reverse it.
- qLogNEHVI − random on held-out: F1 AUC −0.03 pp (−0.12 to +0.06); F2 bytes −0.14 MB (−0.33 to +0.05).
- Reading: for this weight family the untuned anchor already sits on the frontier at its byte level; what tuning buys is a 3–4 %
  byte saving for 0.1–0.2 pp of accuracy.

## 5. Physical confirmation
Real end-to-end FL on the workstation (GPU and CPU processes), Pi 5, Pi 4 and Pi 3: 20 logical clients, 4 per device, one per device
per round; real local training and real encoded uploads; the server rejects frames not complete within 3 s on its own clock.
Per-round token-bucket shaping on the Pi 5 and Pi 3 from a preregistered schedule; **the Pi 4 is unshaped**. Episode count and
metric were preregistered (`PHYSICAL_v2.json`); every preregistered episode completed.
| Contrast | Physical | Calibrated replay of the same episodes |
|---|---|---|
| Measured − nominal costs, AUC (6 paired episodes) | **+0.82 pp (0.10 to 1.54), 6/6** | +0.90 pp (−0.19 to +1.99), 5/6 |
| Same, deadline failures per episode | 12.0 vs 22.2 (−10.2) | 5.3 vs 16.0 (−10.7) |
| Learned − proxy signal, quality data, AUC (4 paired episodes) | **+8.56 pp (3.87 to 13.24), 4/4** | +8.98 pp (3.91 to 14.04), 4/4 |
- Physical minus replay AUC per controller: +0.18, +0.26, −0.21, +0.21 pp; all intervals include zero.
- Per-attempt completion, observed over predicted: Pi 5 1.01, Pi 4 1.02–1.04, Pi 3 1.05; workstation processes 1.2–2.5× on
  sub-0.3 s jobs (far from the deadline, and the workstation was loaded by the search jobs).
- Replay under-predicts failures by about 6–7 per episode, mostly Pi 3 attempts that land just past the deadline.
- **Design note:** the first setup (4 s deadline) was replaced before any physical episode because replay on the smoke seed predicted
  no contrast; the 3 s version was chosen with replay on the smoke seed only. Both manifests are kept.

## 6. Failed designs and responses
| Problem | Response |
|---|---|
| Loss-greedy oracle stopped selecting after a few rounds (worse than Greedy) | Forward-selection path with a minimum set size |
| Label noise leaked between overlapping shards | Per-client label arrays; test added |
| Value model fitted on solo gains ranked noisy clients too well | Refitted on leave-one-out gains within the round |
| Hard exclusion of non-positive signal values starved training under skew (AUC about 30 %) | Signals used as rankings that fill the slots; fixed before the gates were frozen |
| Physical setup with no predicted contrast | Tightened before any physical episode (see above) |
| A patch script failed half-way, so data was first shipped under the wrong names | Re-applied and re-shipped before calibration was used |

## 7. Strongest remaining rival explanation and narrowest claim
- **Rival:** the learned signal works because the "quality" regime has a simple, strong defect (random labels) that leaves a clear
  trace in update agreement. Its failure under plain skew suggests it has learned "disagreement = bad", not learning value. On a
  workload with subtler quality differences, or with a server-side validation set, the ranking of signals could change. And the
  oracle is one-round hindsight, so the true headroom over trajectories is unknown in both directions.
- **Narrowest claim:** in calibrated replay of a profiled CNN workload, confirmed in 20 physical episodes on five devices, (i) a
  hindsight participant selector beats Greedy by 4.7–13.0 pp at matched resources; (ii) a value model fitted on development episodes
  recovers 53 % of that gap when a third of clients have corrupted labels, and none under label skew alone; (iii) exact search,
  planning and Bayesian tuning of the scheduler's weights add nothing measurable on top of either signal; (iv) measured cost
  estimates give a small physical gain (+0.8 pp) that replay predicts.

## 8. Reproduction
- **Workspace:** `~/mlsys-arcs/pass3/` (untracked; passes 1–2 read-only and imported). PDP, Branch E, H2/H3 and `~/research/arcs-opt`
  untouched. Boards: `~/arcsopt_pass3/` (client script, codec, data shards); shapers cleared after every episode.
- **Manifests:** `ARCSOPT_PASS3_v1.json` (`26914ad2cf3c6ab5…`, frozen before any held-out replay run; frozen code unchanged),
  `GATES_v1.json` (`39ffed1a…`), `REGIMES_v1.json` (`1bf7918b…`), `TRACKB_v1.json` (`ddf09e51…`), `PHYSICAL_v2.json`
  (`9da3cccb…`; v1 `9a803546…` superseded). `analyze3.py`, `tracka3.py` and `trackb3_heldout.py` were written after the freeze.
  Hashes of 753 artifacts: `MANIFEST_SHA256SUMS.txt`.
- **Code (`aopt3/`):** `world3.py` (`885be3c8…`), `controllers3.py` (`2ccfcba1…`), `headroom.py`, `fit_value.py`, `signals_dev.py`,
  `gate3.py`, `tracka3.py`, `trackb3.py`, `trackb3_heldout.py`, `phys_client.py`, `phys_run.py` (`e31d2b71…`), `analyze3.py`.
- **Results:** `out/RESULTS_pass3.txt` (`016f9319…`); `out/headroom_*.json`, `out/signals_dev_*.json`, `out/gate3.json`,
  `out/value_model.pt` (`08c5a033…`) and `value_model_info.json`, `out/tracka/`, `out/trackb/`, `out/phys/`, `out/phys_calibration.json`.
  Superseded development outputs are kept in `out/signals_dev_v1_hard_exclusion/`, `out/value_records_solo_only/`, `out/phys_v1_smoke/`.
- **Commands** (from the workspace; `P=~/research/arcs-opt/.venv/bin/python`, BoTorch/pymoo via `~/mlsys-arcs/pass2/.venv/bin/python`):
  `$P aopt3/headroom.py <regime> <gpu> 10`; `$P aopt3/fit_value.py collect <regime> <gpu>` then `fit`; `$P aopt3/signals_dev.py <regime> <gpu>`;
  `$P aopt3/gate3.py cuda:0`; `$P aopt3/tracka3.py <regime> <gpu>`; `./run_trackb3.sh`; `pass2/.venv/bin/python aopt3/trackb3_heldout.py 5`;
  `$P aopt3/phys_run.py ship <regime>`, `calibrate`, `physical|replay <cost|signal> <controller> <episode>` (or `./run_phys.sh`);
  `$P aopt3/analyze3.py`. Runners skip existing outputs, so re-running resumes.
- **Compute:** 5 h 35 min wall. About 640 Track A held-out runs (80 of them oracle runs), 5,800 FL runs for search and re-evaluation,
  1,180 for held-out finalists, about 600 development runs (headroom, signals, value-model episodes, gate). Physical: 20 preregistered
  episodes plus one smoke episode, about 60 minutes of board time, plus calibration. No installs, paid compute or uploads.
