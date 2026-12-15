# Manifest of exclusions (what the original trees contain and this archive does not)

| Excluded | Where | Why |
|---|---|---|
| Per-run outputs (`out/runs/`, most of `out/phys/`, `out/rl/`, other `out/` subfolders), about 1.2 GB | every pass | size. They are listed with SHA-256 in each pass's `MANIFEST_SHA256SUMS.txt` (passes 1-5). Pass 6 has no such list. Kept: top-level `out/*.json` summaries and the 387 files the macro generator reads or counts (device-episode records of passes 3-6, two pass-5 records, one pass-6 log) |
| Logs (`logs/`, except the command lists `logs/*.cmds` and `pass6/logs/postphys.log`) | every pass | scratch output; machine paths |
| Datasets and dataset-derived arrays: `pass5/data/` (FEMNIST), `out/phys_data*.npz`, `out/phys_base*.npz`, `pass6/external/cifar10n/`, `pass6/external/traces/` (Ghent 4G/LTE logs) | passes 3-6 | third-party data; rights not resolved here (REDISTRIBUTION_AUDIT.md) |
| Model weights: `pass6/external/weights/resnet18-f37072fd.pth`, `resnet18p_init.npz` (six copies), `*.pt` and `*.npz` fitted models in `out/`, RL policies (`*.zip`) | passes 3-6 | third-party or derived weights; own trained models are an author decision |
| `controllers6.py` (six copies) | `pass6/aopt6*/` | contains a port of the public Oort selector; upstream license not verified, no notice present. Hashes in `meta/withheld_third_party_derived.sha256` |
| Downloaded third-party source used for the port | `pass6/external/oort/` | third-party code |
| Board state and change log (`board_state_orig/`, `board_changes.log`), `workstation_netinfo.txt` | pass 6 | network identifiers of the lab machines |
| Manuscript material: `paper_backup_before_pass6/`, `paper_new/`, `paper_parts_*.tex`, `external/refs/`, `external/guide/` | pass 6 | unpublished manuscript text; unrelated to the code |
| From the paper repository: everything except `data/` and `numbers.tex` (manuscript sources, `text_fixes.md`, `response_to_reviewers.md`, figures) | paper repository | unpublished manuscript and review correspondence |
| The scaffold at the top of `~/mlsys-arcs/` (`src/`, `configs/`, `tests/`, `docs/`, `paper/`, `pyproject.toml`, `requirements-*.txt`, `README.md`) | code tree | not used by any reported result (precursor scaffold) |
| Virtual environments (`.venv/`), `__pycache__/`, `.pytest_cache/` | everywhere | build products |
| Scratch run folders (`dryrun_*`, `detcheck_*`), status reports and memory notes outside the two trees | — | scratch |

| RC4: `paper-evidence/` of RC1 (full `data/` of `experiments@a9600d7`, including eight manuscript notes) | release root | replaced by RC3's regeneration path in `evidence/`, which ships only the files the generator needs |
| RC4: RC1's `reproduce_tables.sh`, `RELEASE_CANDIDATE_NOT_PUBLISHED.txt` | release root | replaced by `evidence/regenerate.sh` and the README status note |

RC4: machine-specific absolute paths were replaced, not excluded (README, "Machine-specific paths"). RC1 note for the record:
Not excluded although machine-specific (left unchanged because editing them would change code or frozen configuration): see
AUTHOR_DECISIONS.md, item 3.
