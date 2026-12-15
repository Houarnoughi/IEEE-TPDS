# ARCS-OPT pass 2 — consolidated report (2026-11-22 23:43 to 2026-11-23 04:05, 4 h 22 min)

## Main result
Pass 2 removes pass 1's confounds and the picture gets simpler, not richer.
- **Measured cost estimates still help**, on both workloads: +2.74 pp of time-averaged accuracy on the new CNN (2.18 to 3.30; 20 of 20
  held-out pairs) and +2.32 pp on the MLP (1.68 to 2.96).
- **Search no longer hurts and does not help.** With one budget-aware objective for Greedy and CP-SAT, the solver minus Greedy is
  −0.14 pp (−0.30 to +0.02) on the CNN and −0.19 pp (−0.33 to −0.05) on the MLP. Pass 1's −1.73 pp was the objective, not the search.
- **No regime rewarded lookahead.** Three duty-cycle/cooldown regimes meet the coupling criterion, but even a planner given the
  true future does not beat the one-round solver. By the frozen gate, planning and RL were not evaluated on held-out data.
- **RL, tested fairly, stays at its warm start**: zero repairs, 2.4 ms decisions, +0.00 pp (−0.09 to +0.10) on development seeds.
- **MOBO's search-efficiency advantage reproduces with BoTorch qLogNEHVI** (+1.0 to +1.4 hypervolume points over random, 7–8 of 8
  seeds), **but its selected policies do not beat random search's on held-out traces**; no method's finalist beat the untuned anchor.

## Each contrast against pass 1
| Contrast | Pass 1 (12 held-out pairs) | Pass 2 (20 held-out pairs) | Reading |
|---|---|---|---|
| Measured − nominal estimates | +2.89 pp (1.92 to 3.87), MLP | CNN +2.74 (2.18 to 3.30); MLP +2.32 (1.68 to 2.96) | Robust across workloads and seeds |
| CP-SAT − Greedy | −1.73 pp (−2.84 to −0.63) | CNN −0.14 (−0.30 to +0.02); MLP −0.19 (−0.33 to −0.05) | Pass-1 deficit was the unpriced byte cap |
| Planner − one-round | +0.16 pp; token regime −0.53 | Development gate only: +0.28 / −0.82 / −0.44 pp; oracle planner −0.01 / −0.82 / −0.84 pp | No regime found where lookahead pays |
| RL − strongest non-RL | −2.69 pp sampled (argmax collapsed), hundreds of repairs | Development only: +0.00 pp (−0.09 to +0.10), 0 repairs | Fair decoder fixes validity, not value |
| MOBO − random, search efficiency | +1.17 ×0.01 at 60 evaluations (from-scratch GP) | +1.43 / +1.24 / +1.00 ×0.01 at 24 / 36 / 48 (qLogNEHVI) | Reproduces with a standard implementation |
| MOBO − random, held-out finalists | −0.33 ×0.01 hypervolume (−4.15 to +3.49) | AUC at fixed bytes −0.12 pp (−0.24 to −0.01); bytes at fixed AUC −0.07 MB (−0.25 to +0.11) | No held-out advantage, now with a tight interval |

## 1. Workloads and physical validation
- **CNN workload:** 2 conv + 2 fc layers, 105,866 parameters, 30 local steps. Frames: FP32 423,875 B, INT8 106,456 B, INT4 53,517 B.
| Endpoint | CNN train (s) | MLP train (s) | Compute share of completion, CNN at 1 / 2 / 4 Mbps | Same, MLP |
|---|---|---|---|---|
| Workstation GPU / CPU | 0.085 / 0.120 | 0.102 / 0.033 | not shaped | not shaped |
| Pi 5 | 0.42 | 0.14 | 31 % / 45 % / 60 % | 7 % / 13 % / 22 % |
| Pi 4 | 1.24 | 0.43 | not shaped (no passwordless sudo) | — |
| Pi 3 | 2.41 | 0.76 | 65 % / 77 % / 86 % | 26 % / 40 % / 53 % |
- **Shaped links:** token-bucket egress shaping on the Pi 5 (tc) and Pi 3 (existing fl-shape) at 1, 2 and 4 Mbps. Link model fitted on
  216 calibration runs: ratio 1.044–1.047 of payload time, matching the old 1.044 probe figure.
- **Held-out validation:** 432 shaped runs in later sessions. Observed/predicted completion: mean 0.996, SD 0.014, max 1.086.
| Deadline relative to prediction | No margin: false feasible | Frozen 5 % margin |
|---|---|---|
| 0.95× | 0 predicted feasible; 1 of 432 finished anyway (false infeasible) | same |
| 1.00× | 134 of 432 late | 0 false feasible; 298 of 432 false infeasible |
| 1.02× | 22 of 432 late | 0 false feasible; 410 of 432 false infeasible |
| 1.05× | 3 of 432 late | 3 of 432 late |
| 1.10× and 1.20× | 0 | 0 |
  At the frozen regime deadlines (CNN 4 s, MLP 2 s) there were no false-feasible runs; the margin cost 12 of 216 CNN runs that would have finished.
- **Margin:** 5 %, the smallest grid value leaving at most 5 % of shaped calibration runs late; frozen before any controller run.
- **Execution precision:** bfloat16 autocast does run the CNN with bf16 activations on all three Pis, but 2× (Pi 3), 25× (Pi 4) and 34×
  (Pi 5) slower than FP32. No execution-precision profile was added. (Measured after the freeze; the manifest says "not tested".)
- **Invalid data kept:** the first Pi 3 shaped session did not apply the shaper (wrong invocation). It is stored under `out/INVALID_*`
  and was re-run. A coupling-gate pass run on the provisional table is kept in `out/gate_provisional_table/`.

## 2. Search contrast (calibrated replay; held-out)
- **Shared objective:** the same value table and constraints for Greedy, CP-SAT and the planner, including a paced per-round byte
  budget (remaining cap ÷ rounds expected to remain). No controller needed any repair.
- On development states Greedy reaches 94.2 % (CNN) and 99.1 % (MLP) of the optimal immediate objective; the optimal set differs from
  Greedy's in 62 of 115 and 17 of 118 rounds. So CP-SAT does search better, and it does not matter for learning.
| Controller | CNN AUC % (SD) | CNN failures | MLP AUC % (SD) | MLP failures | Decision ms, mean / max (CNN) |
|---|---|---|---|---|---|
| Static tier-aware | 70.77 (2.02) | 26.9 | 71.02 (2.05) | 46.2 | 0.03 / 0.2 |
| Feasible random | 71.36 (1.92) | 23.9 | 72.11 (1.80) | 39.6 | 0.10 / 0.5 |
| Greedy, nominal estimates | 72.15 (2.19) | 40.5 | 74.08 (1.84) | 49.8 | 0.42 / 2.0 |
| Greedy, measured estimates | 74.89 (1.94) | 9.0 | 76.41 (1.23) | 5.3 | 4.2 / 16 |
| One-round CP-SAT | 74.75 (1.93) | 9.7 | 76.22 (1.22) | 5.3 | 10.8 / 410 |
  All 1,562 CP-SAT solves were optimal, zero gap, no fallbacks.

## 3. Lookahead regime (development gate, frozen before the formal runs)
- **Design:** declared duty-cycle calendars plus a cooldown after each attempt, in three variants (3 slots / cooldown 4; 2 / 2; 2 / 8 with
  short windows). Criteria: coupling in ≥ 50 % of matched counterfactual pairs; and a lookahead reference ≥ +0.5 pp over the one-round
  solver with an interval above zero.
| Regime | Counterfactual pairs changed | Planner H6 − one-round | Oracle planner H6 − one-round | Qualifies |
|---|---|---|---|---|
| A | 55 % (29 pairs) | +0.28 pp (−0.77 to +1.33) | −0.01 pp (−1.05 to +1.04) | No |
| B | 50 % (30 pairs) | −0.82 pp (−1.42 to −0.21) | −0.82 pp (−1.64 to −0.00) | No |
| C | 68 % (28 pairs) | −0.44 pp (−1.26 to +0.38) | −0.84 pp (−1.54 to −0.14) | No |
- The oracle planner knows true future availability and completion (zero failures) and still does not gain.
- Two informal pilots preceded the gate and are disclosed in its manifest. Pass 1's token regime changed 3 of 14 pairs.

## 4. RL (development only, by the gate)
- SB3 PPO; the action shifts five weights of the common decoder, so every proposal is feasible: **0 repairs** in 60,000 training steps
  and in evaluation. Deployment frozen as deterministic. Regime A.
| Policy | Training | Training-seed AUC, first → last 50 episodes | Dev AUC (10 seeds) | vs warm start | Decision |
|---|---|---|---|---|---|
| PPO γ = 0.99 | 30,000 steps, 592 episodes, 31 min | 73.19 → 72.76 | 72.86 | +0.00 pp (−0.09 to +0.10) | 2.4 ms |
| PPO γ = 0 | 30,000 steps, 592 episodes, 29 min | 73.12 → 72.70 | 72.89 | +0.03 pp (−0.15 to +0.22) | 2.4 ms |
| Greedy default (warm start) | — | — | 72.86 | — | 1.1 ms |

## 5. Offline search (CNN; 8 optimizer seeds; 48 evaluations; 20 held-out pairs)
| Method | Dev hypervolume at 24 / 36 / 48 (SD at 48) | vs random at 48 (×0.01) | Overhead |
|---|---|---|---|
| Random | 0.6608 / 0.6697 / 0.6747 (0.0072) | — | 0 s |
| NSGA-II (pymoo) | 0.6594 / 0.6685 / 0.6752 (0.0072) | +0.06 (−0.57 to +0.68) | 1 s |
| Multi-objective PSO (pass-1 code) | 0.6605 / 0.6674 / 0.6714 (0.0107) | −0.33 (−1.61 to +0.96) | 0 s |
| qLogNEHVI (BoTorch) | 0.6751 / 0.6821 / **0.6847** (0.0024) | +1.00 (0.49 to 1.51), 7/8 | 47 s |
| Cross-checks (3 seeds): GP ParEGO from scratch / NSGA-II from scratch | 0.6835 / 0.6561 at 48 | qLogNEHVI − ParEGO +0.10 (−0.63 to +0.82) | 8 s / 0 s |
- qLogNEHVI at 24 evaluations already exceeds random at 48. The from-scratch GP method from pass 1 matches it; pymoo's NSGA-II is
  better than my pass-1 NSGA-II (+1.59 ×0.01, 3 of 3 seeds) and equal to random.
- **Held-out finalists** (anchor: 74.94 % at 11.57 MB). Rule: best development AUC within the anchor's bytes (F1); fewest bytes at the anchor's AUC (F2).
| Method | F1 held-out AUC − anchor | F2 held-out bytes − anchor | F2 keeps anchor accuracy on held-out |
|---|---|---|---|
| Random | −0.21 pp (−0.23 to −0.19) | −0.46 MB (−0.58 to −0.33) | 0 of 8 |
| NSGA-II (pymoo) | −0.24 pp (−0.40 to −0.09) | −0.50 MB (−0.67 to −0.33) | 0 of 8 |
| PSO | −0.17 pp (−0.25 to −0.08) | −0.61 MB (−0.91 to −0.31) | 0 of 8 |
| qLogNEHVI | −0.33 pp (−0.44 to −0.22) | −0.52 MB (−0.67 to −0.38) | 0 of 8 |
- **Primary:** qLogNEHVI − random on F1 held-out AUC −0.12 pp (−0.24 to −0.01); on F2 bytes −0.07 MB (−0.25 to +0.11).
- Every finalist stayed within the byte budget on held-out, and none kept the anchor's accuracy: the selection picks points that look
  marginally better than the anchor on three development runs and are marginally worse on twenty held-out ones.

## 6. Status of every method
| Method | Implementation | Dev | Held-out |
|---|---|---|---|
| Static, random, Greedy (nominal / measured), CP-SAT | pass-2 controllers, shared objective | Yes | Yes, 2 workloads × 20 pairs |
| Planner (H = 4, 6) and oracle planner | CP-SAT with calendar and cooldown | Yes (gate) | Not run: gate not met |
| RL | SB3 PPO, γ = 0.99 and 0, common decoder | Yes | Not run: gate not met |
| GA | pymoo NSGA-II; pass-1 version as cross-check | Yes | Finalists |
| PSO | pass-1 multi-objective PSO (pymoo has none) | Yes | Finalists |
| MOBO | BoTorch qLogNEHVI; pass-1 GP ParEGO as cross-check | Yes | Finalists |

## 7. Failed designs and responses
| Problem | Response |
|---|---|
| Pi 3 shaper silently not applied (first session) | Detected from a link ratio of 0.02; invocation fixed; session re-run; invalid files kept |
| Table built while Pi 3 data were invalid (margin 0.08) | Rebuilt after the re-run (margin 0.05); gate re-run on the final table |
| Duty regime with spare slots: nothing to sequence | Two further variants with contention and long cooldowns; all fail the outcome criterion |
| bf16 execution path is far slower | Not added as a profile |
| Track B finalists cluster next to the anchor | Reported as is; the rule was frozen and is better than the knee, but three development runs cannot separate 0.2 pp |

## 8. Strongest rival explanation and narrowest claim
- **Rival:** the hand-written utility (shard size × last loss × success probability) is a weak proxy for learning value. The oracle
  planner maximises it perfectly, with zero failures, and loses to Greedy. Search, planning and RL all inherit that ceiling here: they
  optimise or reweight the same proxy. A regime with a better value model, or a workload where which clients participate matters much
  more than how many, could rank the techniques differently.
- **Narrowest claim:** in calibrated replay of two profiled FL workloads, with completion costs validated on shaped links to within
  about 1.4 % SD, measured cost estimates give a 2.3–2.7 pp gain in time-averaged accuracy; exact one-round search changes it by
  less than 0.35 pp either way once the objective is budget-aware; no tested cross-round coupling rewarded lookahead; and
  Bayesian optimisation finds better development trade-off fronts with fewer evaluations without yielding better held-out policies.

## 9. Reproduction
- **Workspace:** `~/mlsys-arcs/pass2/` (untracked; nothing committed; pass 1 read-only and imported for data loading, traces and
  cross-check optimizers). PDP, Branch E, H2/H3 and `~/research/arcs-opt` untouched. Boards: new directory `~/arcsopt_pass2/`; shapers cleared.
- **Environment:** `pass2/.venv` (user-level; layered on the existing torch environment through a `.pth` file) with BoTorch 0.18.1,
  pymoo 0.6.2, stable-baselines3 2.9.2. No system-wide change.
- **Manifests:** `manifests/ARCSOPT_PASS2_v1.json` (`b45d904a6a8169b7…`, frozen before held-out; frozen code hashes still match),
  `manifests/COUPLING_GATE_v1.json` (`6d5ab43001cf8ee1…`). Analysis scripts (`analyze2.py`, `trackb_heldout2.py`, `rl_dev_eval.py`,
  `exec_precision_probe.py`) were written after the freeze. All 278 artifact hashes: `MANIFEST_SHA256SUMS.txt`.
- **Code:** `aopt2/` — `prof2.py`, `profile_hw2.py`, `build_table2.py`, `deadline_validation2.py`, `world2.py` (`72c6b351…`),
  `controllers2.py` (`53059b88…`), `coupling_gate.py`, `rl2.py` (`8733a2a6…`), `search2.py` (`06457490…`), `tracka2.py`.
- **Results:** `out/RESULTS_pass2.txt` (`59a3cc4a…`), `out/deadline_validation2.txt`, `out/margin.json`, `out/cost_table2.json`
  (`8c7dbbea…`), `out/coupling_gate_duty_{A,B,C}.json`, `out/rl/dev_eval.txt`, `out/exec_precision_probe.txt`; raw
  `out/prof2_{cal,val}_*.json`, `out/tracka/`, `out/trackb/`, `out/rl/`.
- **Commands** (from the workspace; base interpreter `~/research/arcs-opt/.venv/bin/python`, `.venv/bin/python` for BoTorch/pymoo/SB3):
  `python aopt2/profile_hw2.py <endpoint> <lo> <hi> <out> <rates>`; `python aopt2/build_table2.py`; `python aopt2/deadline_validation2.py`;
  `python aopt2/coupling_gate.py duty_A cuda:0`; `python aopt2/tracka2.py <regime> <controller> <gpu>`; `./run_trackb.sh`; `./run_rl.sh`;
  `.venv/bin/python aopt2/trackb_heldout2.py 5`; `.venv/bin/python aopt2/rl_dev_eval.py`; `python aopt2/analyze2.py`. Runners skip existing outputs.
- **Compute:** 4 h 22 min wall on the workstation (CPU-bound; two GPUs lightly used). About 5,400 FL runs for search, 1,140 for held-out
  finalists, 200 Track A held-out runs, about 1,200 RL episodes, about 400 gate and pilot runs. Boards: about 75 minutes of profiling
  including the Pi 3 re-run. One pip install into the workspace virtualenv. No paid compute.
