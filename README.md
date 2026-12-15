# ARCS: Code and Evidence for *"Margins, Load, or Cost? Tracing the Gains in Hardware-Aware Federated Learning Scheduling"*

**ARCS** is the fixed synchronous federated learning (FL) scheduler evaluated in this study. Its individual components—cost estimator, round-time control, client value signal, and feasibility decoder—are varied one at a time in a **calibrated replay** (real FedAvg training on a server with completion times drawn from measured device cost tables and traces) and cross-checked against **preregistered hardware runs** on Raspberry Pi boards and server-host processes[cite: 74, 75, 92].

This repository contains the six-pass experiment code, frozen manifests and analysis plans, measured cost tables and result summaries, device-episode records, and scripts used to regenerate the manuscript's numbers, tables, and figures.

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `mlsys-arcs/pass1` … `pass6` | Per-pass experiment code (`aopt*/`), tests, launch scripts (`run_*.sh`, `chain*.sh`), command lists (`logs/*.cmds`), pass reports (`REPORT_passN.md`), summary outputs (`out/*.json`), cost tables, and hardware episode logs (`out/phys/`) |
| `mlsys-arcs/pass6/aopt6_v2` … `aopt6_v6` | Sealed code snapshots for preregistered stages (`VERSION` records the SHA-256 hash over snapshot `*.py` files; see `PROVENANCE.md`) |
| `mlsys-arcs/pass6/manifests/` | Frozen experimental manifests and analysis plans (`ANALYSIS_v1_*`, `ANALYSIS_v2_confirm`, `EST_v1_cnn`, etc.) paired with `.sha256` checksums |
| `mlsys-arcs/passN/MANIFEST_SHA256SUMS.txt` | Per-pass manifest checksum lists for passes 1–5 |
| `evidence/` | Reproducible regeneration pipeline for manuscript numbers: `generator/`, `inputs/`, `release_inputs/`, `frozen_reference/` (including `numbers.tex`), `tools/`, and `regenerate.sh` |
| `env/` | `pip freeze` snapshots for the two Python 3.12 environments (main PyTorch replay/device environment; solver/optimization/RL environment) |
| `meta/` | Checksums of withheld files plus the reversible path-substitution record and helper (`path_substitution.py`) |
| `smoke_test.sh` | Automated integrity, hash, syntax, and consistency check |
| `FILES.sha256` | SHA-256 manifest covering repository files |
| Governance & provenance docs | `PROVENANCE.md`, `EXCLUSIONS.md`, `REDISTRIBUTION_AUDIT.md`, `AUTHOR_DECISIONS.md`, and `RELEASE_NOTES.md` |

---

## Quick Start: Three Non-Interchangeable Levels

### 1. Integrity Check (Seconds; Bash, `sha256sum`, Python 3 Stdlib)
```bash
./smoke_test.sh
