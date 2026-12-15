# Redistribution audit of the staged copy (2026-11-30)

> RC4 re-scan (2026-12-14) of the whole release: credentials, private keys and tokens 0; e-mail addresses 0; private IPv4 0 (two
> hits are a package version); MAC addresses 0; Windows/macOS user paths 0; AI-session or co-author lines 0; author names 0;
> absolute home paths of the original machine 0 (replaced, see README); board aliases `pi5@pi5`, `pi4@pi4`, `pi3@pi3` and
> board-side paths `/home/pi4`, `/home/pi5` remain (no addresses or keys); `sudo` only for `tc` and the CPU governor.
> The rows below are RC1's audit, kept for the record.

Method: pattern scans over every text file of the staged copy; locations and counts only.

| Check | Result |
|---|---|
| Credentials (private keys, cloud or API tokens, `password=`, `secret=`, `token=`) | none found |
| E-mail addresses | none (three pattern hits are file names containing `@` in a hash list) |
| AI-session links or attribution lines | none |
| MAC addresses | none |
| Private IPv4 addresses | none (two pattern hits are a package version number in the environment lists) |
| Absolute paths with a user name (`/home/<user>/...`) | 93 files before the device records were added: command lists `pass6/logs/*.cmds` (48), `pass4/logs` (7), `pass5/logs` (3); four scripts in each `pass6/aopt6*` folder (`est_pipeline.py`, `est_pipeline2.py`, `skew_pipeline.py`, `tight_cal.py`); five scripts in `pass6/`; three frozen files in `paper-evidence/data/prereg/`. The user name is an author's first name. NOT changed |
| Paths relative to the home directory (`~/mlsys-arcs/passN`, `~/research/arcs-opt/data/...`) | throughout the code; they fix the layout needed to run (README) |
| Host names of the lab boards (`pi5@pi5` ...) and `sudo` calls for `tc` and the CPU governor | 11 and 10 files (device runners and scripts); no addresses or keys |
| Host information in result files | load average, per-core utilization, governor per board, device tier names; no host name, address or user |
| Existing license or copyright notices | NONE anywhere in the code or evidence. No license was added |
| Third-party code | `pass6/aopt6*/controllers6.py` states that its `Oort` class is "a faithful port of the public Oort training selector (SymbioticLab/Oort, oort/oort.py ...)". No license text for Oort is stored locally; WITHHELD. Other baselines (FLTrust score, FedProx-style partial work, CP-SAT/NSGA-II/PSO/BO arms) are written against libraries or papers; no copied code was found by a search for "adapted from", "ported from" or repository links, which is a text search, not a proof |
| Raw data | none staged. Needed to rerun: Fashion-MNIST, CIFAR-10, FEMNIST (LEAF), CIFAR-10N labels (the local copy carries a CC BY-NC 4.0 license file), Ghent 4G/LTE throughput logs (40 logs; no license file stored locally) |
| Model weights | none staged. Needed to rerun ResNet-18: torchvision ImageNet weights `resnet18-f37072fd.pth` |
| Unpublished material | included and flagged: the six internal pass reports `REPORT_passN.md`; the frozen analysis plans and addenda; `paper-evidence/data/*.md` notes (`new_macros_*.md`, `literal_macro_map.md`, `numbers_disagreements.md`, `precision_slowtier.md`, `fig1b_hw_provenance.md`), which quote values and wording of the unpublished manuscript |
