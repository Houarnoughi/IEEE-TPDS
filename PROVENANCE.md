# Provenance: what is pinned, and what is not

## The chain from the manuscript to the code
| Link | Pinned by | Verified on 2026-11-30 |
|---|---|---|
| Manuscript numbers | `numbers.tex` in the paper repository, branch `writing`, commit `3917e92` ("sync numbers from experiments@a9600d7") | `numbers.tex` is byte-identical at `experiments@a9600d7`, `writing@3917e92` and the `writing` head `50b8290` |
| Evidence behind the numbers | `experiments@a9600d7`: `data/` (generator scripts, result summaries `src/` and `src6/`, frozen plans `prereg/`, generated tables and figure data) | RC1 included it as `paper-evidence/`; RC4 instead ships RC3's regeneration path in `evidence/`, whose 65 outputs are byte-identical to `experiments@a9600d7` (see `evidence/README.md`) |
| Experiment code and run outputs | NOT under version control (see below) | file hashes only |

What `writing@3917e92` pins: the macro file `numbers.tex` and `data/numbers_index.csv` (the only two files that commit changed).
What it does not pin: the evidence summaries (the `writing` branch carries 121 files under `data/`, `experiments` 203), the experiment
code, the run outputs, the Python environment.

## The experiment code has no source commit
The code tree `~/mlsys-arcs/` is a git repository whose only commits (`fedd30f`, `4836ebf`, `4bedc90`) hold an early scaffold
(`src/`, `configs/`, `tests/`) that no reported result uses; it is not part of this archive. The six pass directories that produced every
reported result (`pass1` ... `pass6`) were never committed. There is therefore NO commit hash for the code that produced the numbers.
The code is pinned only as follows:

| Pass | What pins the code | Strength |
|---|---|---|
| 1, 2, 3 | nothing recorded at run time. `MANIFEST_SHA256SUMS.txt` lists only outputs (469 / 278 / 753 files; all match today). The code files carry modification dates of 22-23 Nov 2026, the dates of the passes. | weak: the staged code is the code present now; it cannot be proven identical to the code that ran |
| 4, 5 | `MANIFEST_SHA256SUMS.txt` lists the code (12 and 10 files), the manifests and the outputs (1,859 / 4,654 entries); every entry matches today | strong for the state at the end of each pass |
| 6, runs before 26 Nov 01:40 (`aopt6/`, the "live" folder) | per-manifest `code_sha256` fields. The live folder was edited between freezes: of 11 pass-6 manifests with code hashes, only `SKEW_v1`, addendum D and addendum E match the present files completely; the others match in part (for example `EST_v1_cnn`: 0 of 4 files) | partial: for those manifests the exact code state at freeze time is NOT preserved; the present `aopt6/` is a later state of the same files. Run outputs from this folder record no runner version |
| 6, runs from sealed snapshots | `aopt6_v2` `264e82e623cb86ba`, `aopt6_v3` `2c17827e52e9a955`, `aopt6_v4` `f79601a978dbeefb`, `aopt6_v5` `19b7bcc1d4d0472b` (replay), `aopt6_v6` `e6ca32aed42891d7` (devices): SHA-256 over the sorted `*.py` files, stored in `VERSION`; recomputed today and equal. Every output of these runs stores `runner_version` | strong |

Which reported results rest on which code state (pass 6):
- sealed `aopt6_v5`: selection-rule held-out runs (`heldout_v5`, `heldout_v5b`), other layers at margins 10/50, the 240-seed
  confirmation (`confirm_v2`), second development stage; sealed `aopt6_v3`: first development stage, PPO evaluation commands;
  sealed `aopt6_v6`: hardware runs D and E.
- live `aopt6/` (no version recorded in the outputs): everything else in pass 6, including the estimator study EST_v1/EST_v2, the
  speed-data correlation study, factorial, dose-response, late-update policies, redraws, hardware checks before addendum D.
- passes 1-5: their own `aoptN/` folders; later passes import earlier ones (`world6` imports `world5`, and so on down to pass 1).

In this archive the files containing the Oort port (`controllers6.py`, six copies) are withheld (see REDISTRIBUTION_AUDIT.md), so the
`VERSION` hashes of the sealed snapshots cannot be recomputed from the archive alone; `meta/withheld_third_party_derived.sha256` gives
the hashes of the withheld files.

RC4 (2026-12-14) also replaced absolute home paths in 4 `*.py` files of each `aopt6*` folder (README, "Machine-specific paths").
To recompute a sealed snapshot's `VERSION`, first rebuild the original files with `python3 meta/path_substitution.py --restore
<original home> <dir>` (verified against `meta/path_substitution_original.sha256`), then restore the withheld files.

## Environment
`env/requirements-*.freeze.txt` are `pip freeze` listings of the two virtual environments that ran the experiments (main: PyTorch
replay and device runs; solver: CP-SAT, NSGA-II/PSO/BO and RL arms), taken on 2026-11-30, i.e. AFTER the experiments; no
environment listing was saved at run time. Python 3.12.3. One line per file (a local editable install of a directory named `arcs-opt`)
was replaced by a comment; whether any pass imports that package was checked by text search (no `import arcsopt` in the staged code),
not by running the code without it.
