# Release notes

## RC4 (2026-12-14), "release clean": not published
Built from RC1 (code, 2026-11-30) and RC3 (evidence regeneration path, 2026-11-30). The sources (`~/mlsys-arcs`,
`experiments@a9600d7`) had not changed since then: no file in the code tree is newer than RC1.

Changes from RC1:
- Evidence: RC1's `paper-evidence/` and `reproduce_tables.sh` were replaced by RC3's `evidence/` and `evidence/regenerate.sh`. These need
  neither the withheld Oort port nor the eight manuscript notes, and reproduce all 65 outputs byte-identical to the frozen reference.
- Paths: absolute home paths replaced by home-relative ones in 89 files (58 command lists, 25 Python files, 5 shell scripts, 1 log).
  The substitution is reversible and verified: restored files equal the source tree byte for byte.
- Cleanliness: no caches, compiled files, editor/OS files or scratch folders were present. The scan found two candidates
  (`pass6/out/phys_cal_prof_cifar_scratch.json`, a cost-table profile; `pass6/logs/postphys.log`, the calibration log behind
  recorded constants). Both are evidence and were kept.
- `smoke_test.sh`: points at `evidence/`; adds checks for machine-specific paths and cache clutter.
- New: GitHub-facing `README.md`, `.gitignore`, `evidence/README.md`, `RELEASE_NOTES.md`, `meta/path_substitution.py`.
- Code logic, configurations, seeds, frozen manifests and plans, cost tables and result records are unchanged. The only content
  edits are the path strings above.

Open before a public push: AUTHOR_DECISIONS.md (license; Oort port; provenance statement; third-party data terms; own artifacts;
clearance of unpublished material; environment; repository URL).
