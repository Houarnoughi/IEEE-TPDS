# ARCS: code and evidence for "Margins, Load, or Cost? Tracing the Gains in Hardware-Aware Federated Learning Scheduling"

> **Status: release candidate 4 (2026-12-14), not yet published.** No license has been chosen, and some files still need author
> clearance before a public push. See [`AUTHOR_DECISIONS.md`](AUTHOR_DECISIONS.md). Repository URL: `<REPO_URL>` (to be filled in,
> together with the `[PH: URL]` placeholder in the manuscript's Code and Data Availability section).

ARCS is the fixed synchronous FL scheduler of the study. Its parts (cost estimator, round-time control, client value signal,
feasibility decoder) are varied one at a time in a **calibrated replay** (real FedAvg training on a server, completion times drawn from
cost tables measured on devices) and checked against **preregistered hardware runs** on three Raspberry Pi boards and two server
processes. This repository holds the experiment code of the six passes, the frozen manifests and analysis plans, cost tables and
result summaries, the device-episode records, and the scripts that regenerate every number and table of the manuscript.

## Layout

| Path | What |
|---|---|
| `mlsys-arcs/pass1` … `pass6` | experiment code per pass (`aopt*/`), tests, launch scripts (`run_*.sh`, `chain*.sh`), command lists (`logs/*.cmds`), internal pass reports (`REPORT_passN.md`), result summaries (`out/*.json`), cost tables, device-episode records (`out/phys/`) |
| `mlsys-arcs/pass6/aopt6_v2` … `aopt6_v6` | sealed code snapshots used by the preregistered stages (`VERSION` = SHA-256 over the snapshot's `*.py`; see PROVENANCE.md) |
| `mlsys-arcs/pass6/manifests/` | frozen manifests and analysis plans (`ANALYSIS_v1_*`, `ANALYSIS_v2_confirm`, `EST_v1_cnn`, …) with their `.sha256` files |
| `mlsys-arcs/passN/MANIFEST_SHA256SUMS.txt` | per-pass hash lists (passes 1–5) |
| `evidence/` | the regeneration path for the manuscript's numbers: `generator/` (scripts and summaries), `inputs/` (records they read), `release_inputs/` (recorded constants), `frozen_reference/` (expected outputs, incl. `numbers.tex`), `tools/`, `regenerate.sh` |
| `env/` | `pip freeze` lists of the two Python 3.12 environments (main: PyTorch replay and device runs; solver: CP-SAT, NSGA-II/PSO/BO, RL) |
| `meta/` | hashes of withheld files; the path substitution record and its restore tool |
| `smoke_test.sh` | integrity and consistency check |
| `FILES.sha256` | SHA-256 of every file |
| `PROVENANCE.md`, `EXCLUSIONS.md`, `REDISTRIBUTION_AUDIT.md`, `AUTHOR_DECISIONS.md`, `RELEASE_NOTES.md` | what pins the results; what is left out and why; redistribution audit; open decisions; changes in this candidate |

## Quick start: three levels, which are not interchangeable

**1. Integrity check** (seconds; bash, `sha256sum`, Python 3 standard library):

    ./smoke_test.sh

Checks file hashes, that all Python files compile and all JSON files parse, that the frozen plans and manifests match their recorded
SHA-256, the pass 1–5 hash lists, the recorded redraw coverage, and that no machine-specific path or cache clutter is present.
It runs no experiment; passing it says nothing about whether results reproduce.

**2. Regenerate the manuscript's numbers and tables from the frozen evidence** (about a minute; Python 3 standard library only):

    ./evidence/regenerate.sh /tmp/arcs_regen      # the output directory must not exist

Runs `extract.py`, `extract6.py` and `make_numbers.py` under a guard that records every file opened, then compares all 65 outputs
(`numbers.tex`, 27 tables, 37 figure-data files) byte for byte with `evidence/frozen_reference/`. This recomputes the macros from stored
**summaries and device-episode records**; it does not recompute the summaries from individual runs (not included) and runs no
experiment. Details: `evidence/README.md`.

**3. Rerun the experiments** (days of GPU time; hardware runs need the testbed). Not possible from this repository alone:

- *Layout.* The code addresses itself relative to the home directory. Place or link the repository's `mlsys-arcs/` at `~/mlsys-arcs`,
  the main virtual environment at `~/research/arcs-opt/.venv`, the solver environment at `~/mlsys-arcs/pass2/.venv`, and the datasets
  under `~/research/arcs-opt/data/`, `~/mlsys-arcs/pass5/data/` and `~/mlsys-arcs/pass6/external/`. The boards run a client
  environment at `~/fl-client/.venv` and are reached as `pi5@pi5`, `pi4@pi4`, `pi3@pi3` over SSH.
- *Environments.* `python3.12 -m venv ~/research/arcs-opt/.venv && ~/research/arcs-opt/.venv/bin/pip install -r env/requirements-main-venv.freeze.txt`
  (and the solver list into `~/mlsys-arcs/pass2/.venv`). The lists were taken after the experiments, not at run time. A GPU with at
  least 16 GB is needed for the ResNet-18 stages.
- *Withheld code.* `pass6/aopt6*/controllers6.py` (an Oort port) is withheld pending the upstream license check; pass 6 cannot run
  without it.
- *Data and weights* (not included; obtain from their sources): Fashion-MNIST, CIFAR-10, FEMNIST (LEAF), CIFAR-10N labels, the Ghent
  4G/LTE throughput logs (40 logs), torchvision ImageNet weights for ResNet-18 (`resnet18-f37072fd.pth`).
- *Intermediate artifacts* (not included): binary cost tables, fitted quality-signal models, RL policies, device data partitions; produced
  by each pass's fit and profiling scripts in the order given in `REPORT_passN.md` and the command lists.
- *Launch.* Each pass has `run_*.sh` scripts; pass 6 uses `run_stage.sh <tag> <processes> <command list> <cores> <gpus>` with the lists
  in `pass6/logs/*.cmds`. Preregistered stages name their sealed snapshot (`aopt6_v2` … `aopt6_v6`).
- *Hardware* (passes 3–6): RPi 5, RPi 4B, RPi 3B+ and a server on one Wi-Fi network, with rights (`sudo`) to set `tc` traffic shaping
  and the CPU governor. These runs cannot be repeated elsewhere; their records are in `out/phys/`.

## Replay vs hardware: important notes
- **Replay** results (all of L3, the matched-margin L2 contrasts, all ResNet-18 results) are not hardware results.
- Replay is not bit-reproducible (GPU training): repeated executions of the same episode differed by up to 1.0 point of TAA, and arm
  means over 20 seeds by up to 0.10. A rerun will not match stored values digit for digit.
- The two analysis plans are separate cohorts and are never pooled: **ANALYSIS_v1** (20 held-out seeds) and **ANALYSIS_v2** (the
  240-seed confirmation).
- **Hardware run E** was closed as incomplete under its preregistered failure rule (3 of 24 episodes, 1 of 8 seeds); no effect is inferred from it.
- **Redraw coverage:** 4,319 of 4,320 held-out redraw runs exist; the missing run (redraw 2, label-skew regime, Oort arm, seed 9808)
  stops with a numerical error in the Oort port's sampling step at every attempt and was not replaced
  (`evidence/generator/data/src6/redraw_manifest.json`).
- Several analyses are post hoc; the frozen plans in `mlsys-arcs/pass6/manifests/` say which were fixed before which readout.

## Machine-specific paths
Absolute paths of the original machine were replaced by home-relative ones in 89 files (2026-12-14). The substitution is fixed and
reversible; `meta/path_substitution_original.sha256` records the original files' SHA-256, and
`python3 meta/path_substitution.py --restore <original home> <dir>` rebuilds them byte for byte (needed, for example, to recompute the
sealed snapshots' `VERSION` hashes). `python3 meta/path_substitution.py --check` verifies that none is left.

## Citation
Manuscript under review at IEEE Transactions on Parallel and Distributed Systems; citation details to be added on acceptance.

## License
None chosen yet (see `AUTHOR_DECISIONS.md`, item 1). Until a license file is added, no rights to use, copy or modify are granted.
# IEEE-TPDS
