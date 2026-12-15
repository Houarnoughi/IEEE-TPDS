# ARCS-OPT first pass — consolidated report (2026-11-22, 21:24–23:35, 2 h 10 min of the 8 h budget)

## Main result
On this workload, what helped was **better cost estimates and better policy settings, not better search or planning**.
- **Profiling (A):** the same Greedy scheduler with the measured cost table and telemetry beats nominal estimates by
  +2.89 pp of time-averaged accuracy (1.92 to 3.87; 12 of 12 held-out pairs) and cuts deadline failures from 52 to 8 per run.
- **One-round search (B):** solving the same immediate objective exactly with CP-SAT is *worse* than Greedy
  (−1.73 pp, −2.84 to −0.63), because the objective does not price the episode byte cap and Greedy's per-byte ranking does.
- **Planning (C):** a 4-round receding-horizon planner adds nothing over the one-round solver (+0.16 pp, −1.37 to +1.70;
  token regime −0.53 pp, −1.20 to +0.14).
- **Learning a policy:** PPO did not beat Greedy in any form. The frozen argmax deployment collapsed (about 39 % against 77 %);
  a sampled deployment on fresh pairs was still 2.69 pp lower (1.69 to 3.69).
- **Offline search (D):** the GP-based MOBO found better accuracy–bytes fronts per evaluation than random search, NSGA-II
  and multi-objective PSO on development data, but the selected finalists were not distinguishable on held-out data.
Why it matters: on an upload-dominated edge workload the first gain to chase is measurement, and a transparent rule
is hard to beat. Everything below the profiling layer is calibrated replay, not physical FL.

## Status
| Method | Implemented | Smoke test | Development | Held-out |
|---|---|---|---|---|
| Static tier-aware, feasible random | Yes | Pass | Yes | Yes (12 pairs, 2 regimes) |
| Greedy (nominal and measured estimates) | Yes | Pass | Yes | Yes (+ no-cap regime, + 12 fresh pairs) |
| One-round CP-SAT | Yes (OR-Tools) | Pass; equals exhaustive enumeration on 40 instances | Yes | Yes (3 regimes) |
| Short-horizon planner (H = 4) | Yes (CP-SAT, forecasts only) | Pass | Yes | Yes (3 regimes) |
| RL (PPO, γ = 0.99 and γ = 0) | Yes, from scratch (no SB3 installed); 4th design | Pass | Training seeds only | Yes: frozen argmax, then sampled on fresh pairs |
| GA (NSGA-II) | Yes, from scratch | Pass | 5 optimizer runs × 60 evaluations | Finalists |
| PSO (multi-objective, archive) | Yes, from scratch | Pass | 5 × 60 | Finalists |
| MOBO | Yes: GP ParEGO-type, from scratch. **Not** qLogNEHVI (BoTorch not installed) | Pass | 5 × 60 | Finalists |
| Random search, untuned anchor | Yes | Pass | 5 × 60 | Finalists, anchor |
13 automated checks pass (codec equals the real decode, feasibility repair, concurrent-time and failed-byte accounting,
no-contributor rounds, deterministic replay, identical traces across controllers, identical aggregation, solver vs
enumeration, optimizer budgets).

## Measured feasibility and deadline validation (physical)
- Five endpoints ran the real local workload (MLP 784-256-128-10, 50 SGD steps, FP32 arithmetic) and real serialization;
  completion was timed on the workstation clock from request to complete frame, then decoded and checksummed.
| Endpoint | Train (ms) | End-to-end FP32 / INT8 / INT4 on LAN (ms) | Peak RSS (MB) | Min bandwidth for a 2 s deadline, FP32 / INT8 / INT4 (Mbps) |
|---|---|---|---|---|
| Workstation GPU | 112 | 126 / 130 / 120 | 1,103 (+72 GPU) | 4.20 / 1.05 / 0.53 |
| Workstation CPU | 36 | 46 / 38 / 43 | 664 | 4.02 / 1.01 / 0.50 |
| Pi 5 | 140 | 213 / 169 / 162 | 330 | 4.27 / 1.07 / 0.54 |
| Pi 4 | 437 | 565 / 501 / 480 | 329 | 5.16 / 1.30 / 0.65 |
| Pi 3 | 745 | 893 / 814 / 806 | 315 | 6.57 / 1.65 / 0.83 |
- Frame bytes (actual): FP32 940,978; INT8 235,674; INT4 118,097. Figure: `out/fig_feasibility.png`.
- **Held-out deadline validation** (30 later repetitions per endpoint and profile, 450 per deadline): predictions are
  within 3 % on the three Pis. With the deadline set at the predicted time, 154 of 450 runs were late (false feasible);
  at 1.05× 53; at 1.10× 39; at 1.25× 15. At 0.95× the model called all infeasible and 125 of 450 finished (false infeasible).
  The workstation endpoints are noisy (48–160 ms on the GPU) and account for most errors at wider margins.
- **Limits:** this is the unshaped LAN, so it validates compute + encode + fixed overhead, not constrained links. The
  replay's link term uses the 1.044 ratio from the earlier shaped-link probe study. Energy was not measured (no telemetry).

## Track A — online scheduling (calibrated replay; 12 held-out seed/trace pairs; test split)
Setting: 24 clients, K = 6, 2 s deadline, 60 s time budget, 25 MB byte cap, 3 MB per round. Endpoint: time-averaged accuracy (AUC).
| Controller | AUC % (SD) | Failures | Bytes (MB) | Decision time, mean / max (ms) |
|---|---|---|---|---|
| Static tier-aware | 70.89 (3.35) | 22.8 | 25.0 | 0.05 / 3 |
| Feasible random | 70.30 (1.76) | 41.8 | 24.9 | 0.10 / 3 |
| Greedy, nominal estimates | 73.90 (1.85) | 52.1 | 19.0 | 0.63 / 18 |
| Greedy, measured estimates | **76.79 (1.39)** | 8.1 | 24.9 | 0.75 / 7 |
| One-round CP-SAT | 75.06 (1.96) | 6.9 | 24.9 | 10.2 / 481 |
| Planner, H = 4 | 75.22 (2.18) | 7.3 | 24.9 | 48.2 / 746 |
| PPO γ = 0.99, argmax (frozen) | 38.70 (5.65) | 22.2 | 9.6 | 12.5 / 41 |
| PPO γ = 0, argmax (frozen) | 66.68 (8.39) | 18.2 | 19.5 | 1.9 / 10 |
All CP-SAT and planner solves were optimal (257 and 259 solves, zero gap, no timeouts, no fallbacks). No controller needed
repair except PPO (about 140–425 repaired proposals per run). All reached the 75 % target.
| Contrast (paired, pp of AUC) | Ordinary regime | Token regime |
|---|---|---|
| 1. Measured − nominal estimates (Greedy) | +2.89 (1.92 to 3.87), 12/12 | +0.95 (0.54 to 1.35), 12/12 |
| 2. CP-SAT − Greedy, same objective | −1.73 (−2.84 to −0.63), 0/12 | −0.28 (−0.74 to +0.19) |
| 3. Planner H4 − CP-SAT | +0.16 (−1.37 to +1.70) | −0.53 (−1.20 to +0.14) |
| 4. PPO long − Greedy (frozen argmax) | −38.09 (−42.00 to −34.17) | −34.96 (−42.34 to −27.57) |
| 4. PPO long − Greedy (sampled, fresh pairs 9100–9111) | −2.69 (−3.69 to −1.69), 0/12 | −1.73 (−2.68 to −0.78) |
| PPO long − PPO myopic (sampled, fresh pairs) | −1.44 (−2.49 to −0.38) | −1.61 (−2.59 to −0.63) |
| PPO myopic − Greedy (sampled, fresh pairs) | −1.26 (−1.87 to −0.65) | −0.12 (−0.63 to +0.39) |
- **Why Greedy beat the solver, and the test of that explanation:** predicted before held-out: without the byte cap the
  gap should close. Observed in the no-cap regime: −0.36 pp (−0.59 to −0.14). The gap shrank by about four fifths but did
  not vanish, so the byte cap explains most of it, not all; CP-SAT also spent 43.8 MB against Greedy's 27.3 MB there.
- **Action-dependent regime:** tokens (2 per client, +1 every 5 rounds). The matched counterfactual on development seeds
  shows the dependency exists but is weak: using a client now lowers its tokens next round (1.43 vs 2.00) yet changes its
  feasible rounds in the next five in only 3 of 14 pairs. A tighter development-only regime (1 token per 8 rounds) also
  showed no planning gain (−0.39 pp). This coupling exists only in the replay.
- **RL cost:** each policy used 756 FL episodes (36 imitation episodes from Greedy plus 60 PPO iterations) and about
  18 minutes; training-seed AUC went from 76.3 to 74.3 (long) — PPO did not improve on its warm start. Three earlier
  designs failed to learn and are preserved. Deployed inference is 2 ms per decision.

## Track B — offline policy search (Greedy family, 6 parameters; accuracy vs transmitted bytes, no byte cap)
Development objectives do trade off: over 1,200 evaluations AUC 0.623–0.797, bytes 2.3–70.5 MB, correlation +0.85.
One expensive evaluation = one setting on a 3-run bundle; 12 shared initial points + 48; 5 optimizer seeds per method.
| Method | Hypervolume at 24 / 36 / 60 evaluations (SD) | vs random at 60 (×0.01, paired) | Search wall | Optimizer overhead |
|---|---|---|---|---|
| Random search | 0.7386 / 0.7469 / 0.7525 (0.0035) | — | 3.6 min | 0 s |
| GA (NSGA-II) | 0.7298 / 0.7330 / 0.7396 (0.0080) | −1.29 (−2.38 to −0.21), 0/5 | 3.4 min | 0.1 s |
| PSO (multi-objective) | 0.7390 / 0.7423 / 0.7480 (0.0082) | −0.45 (−1.11 to +0.21) | 3.6 min | 0 s |
| MOBO (GP ParEGO-type) | 0.7473 / 0.7572 / **0.7642** (0.0020) | +1.17 (0.68 to 1.66), 5/5 | 4.2 min | 19 s |
- MOBO reaches at 24 evaluations what random search reaches at about 36. GA used 57.4 unique evaluations (2.6 duplicates).
- **Held-out finalists** (12 pairs; untuned anchor 76.88 % at 27.3 MB):
| Method | Max-AUC finalist | Min-bytes finalist at anchor quality | Held-out hypervolume of the 3 finalists (SD) |
|---|---|---|---|
| Random | 78.73 % at 40.0 MB | 75.78 % at 22.6 MB | 0.6628 (0.0157) |
| GA | 78.25 % at 42.2 MB | 76.35 % at 25.7 MB | 0.6429 (0.0262) |
| PSO | 78.42 % at 44.1 MB | 76.16 % at 24.6 MB | 0.6580 (0.0130) |
| MOBO | 78.92 % at 41.9 MB | 76.09 % at 23.5 MB | 0.6595 (0.0218) |
  Differences from random on held-out hypervolume: GA −1.99 (−6.57 to +2.58), PSO −0.48, MOBO −0.33 (−4.15 to +3.49), ×0.01.
- Tuning does move the trade-off: every method's max-AUC finalist gains 1.4–2.0 pp over the anchor for about 50 % more
  bytes, and the min-bytes finalist saves 6–17 % of bytes for 0.5–1.1 pp. No finalist dominated the anchor on both
  objectives in any run. The pre-set "knee" rule picked low-accuracy points (about 72 % at 11 MB) and was a poor rule.

## Failed designs and responses
| What failed | Response |
|---|---|
| 5 s deadline: no failures, cost estimates irrelevant | Deadline set to 2 s on development data before the freeze |
| Byte cap reached early, then idle rounds | Episode ends when the cap cannot fit the smallest frame |
| Weak token coupling (counterfactual) | Reported as weak; tighter regime tried on development; no further regime invented |
| PPO attempts 1–3 flat (hyperparameters; pre-repair log-probabilities; no accuracy in the state) | Fourth design: accuracy in the observation, imitation warm start; artifacts of all attempts kept |
| Frozen argmax deployment of PPO collapsed | Frozen result kept; sampled deployment confirmed on fresh pairs (choice of rule is post hoc) |
| No BoTorch / pymoo / SB3 in any environment, installs not authorised | Methods written from scratch and named for what they are |

## Prior work checked
FedCG (cost = compute + compressed size ÷ bandwidth, joint selection and compression, no solver/RL comparison), Oort
(measured duration, no profile assignment), FedScale (formula-based durations from device/network traces, no joint
selection–compression study, no scheduler-optimizer comparison, no deadline validation against devices; partly from a
summary). RFCSC (Neurocomputing 2025, RL for selection + compression): **record only, not read**. No novelty is claimed.

## Strongest rival explanation and narrowest claim
- **Rival:** the ranking reflects this objective and regime, not the techniques. The shared immediate objective was
  hand-written and untuned; a solver optimising a better-specified objective (with a byte shadow price) could beat
  Greedy, and RL might win where consequences genuinely span rounds, which this replay barely provides.
- **Narrowest claim:** for a transfer-dominated FL workload with FP32/INT8/INT4 uploads on five profiled device tiers,
  in calibrated replay, replacing nominal cost estimates by measured ones gave a 2.9 pp gain in time-averaged accuracy;
  exact one-round search, 4-round planning and PPO gave none over a per-byte greedy rule; and a GP-based MOBO searched
  the scheduler's settings more efficiently than random, NSGA-II or PSO on development data without a detectable
  held-out advantage.

## Reproduction
- **Workspace:** `~/mlsys-arcs/pass1/` (untracked directory in the `mlsys-arcs` repository, branch `main` untouched; nothing committed).
  PDP, Branch E, H2/H3 and `~/research/arcs-opt` code are unchanged; its virtualenv and Fashion-MNIST files were used read-only.
  Boards: new directory `~/arcsopt_pass1/` with two scripts on each Pi.
- **Manifests:** `manifests/ARCSOPT_PASS1_v1.json` (`30b9e9b9e051ec80…`, frozen before held-out) and addenda A (`24514540…`,
  pre-held-out), B (`da440fe9…`, pre-held-out), C (`25db036f…`, post-held-out). Note: `aopt/world.py` and `aopt/ppo.py`
  changed after the main freeze as recorded in addenda A–B; all artifact hashes are in `MANIFEST_SHA256SUMS.txt` (469 files).
- **Code:** `aopt/` — `codec.py`, `prof.py`, `profile_hw.py`, `build_table.py`, `deadline_validation.py`, `world.py`,
  `controllers.py`, `ppo.py`, `search.py`, `tracka.py`, `trackb_heldout.py`, `counterfactual.py`, `analyze.py`, `figure_feasibility.py`.
- **Results:** `out/RESULTS_pass1.txt`, `out/RESULTS_heldout2_ppo_sampled.txt`, `out/deadline_validation.txt`,
  `out/counterfactual_tokens.txt`, `out/cost_table.json`, `out/fig_feasibility.png`; raw runs `out/tracka/<stage>_<regime>_<controller>_s<seed>.json`,
  `out/trackb/search_<method>_o<seed>.json`, `out/trackb/heldout_finalists.json`, `out/ppo/*.pt`, `out/ppo_attempt{1,2,3}/`, `out/prof_{cal,val}_*.json`.
- **Commands** (interpreter `~/research/arcs-opt/.venv/bin/python`, from the workspace):
  `python -m pytest -q tests/`; `python aopt/profile_hw.py <endpoint> <rep_lo> <rep_hi> <out>`; `python aopt/build_table.py`;
  `python aopt/deadline_validation.py`; `./run_trackb.sh`; `./run_ppo.sh`; `python aopt/tracka.py <dev|heldout|heldout2> <regime> <controller> <gpu>`;
  `python aopt/trackb_heldout.py 4`; `python aopt/analyze.py all`. All runners skip existing outputs, so re-running resumes.
- **Compute:** 2 h 10 min wall on the workstation (two GPUs lightly used, 8 CPU threads saturated). About 3,560 FL runs for
  Track B search, 732 for held-out finalists, 3,024 PPO training episodes (plus about 900 in abandoned attempts), 420 Track A
  runs. Board time: about 8 minutes of profiling. No paid services, installs or system changes.
