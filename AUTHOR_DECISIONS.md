# Decisions for the authors, and release blockers

> RC4 status (2026-12-14): item 3 is resolved; item 7 is narrowed; items 1, 2, 4, 5, 6 and 8 remain open. Item 9 is new.

BLOCKERS (the archive must not be published before these are settled)
1. License. The code and evidence carry no license and none was added. Choose one for code and one for data/evidence.
2. Oort port. `controllers6.py` (six copies, withheld) contains a port of SymbioticLab/Oort. Confirm the upstream license and its
   notice requirements, add the notice, then restore the files unchanged (hashes in `meta/withheld_third_party_derived.sha256`).
   Until then pass 6 cannot run from this archive and the macro generator stops (it reads one constant from that file).
3. RESOLVED in RC4 (2026-12-14, at the author's request to replace hard-coded paths): the absolute paths in 89 files were replaced by
   home-relative ones by a fixed, reversible substitution (`meta/path_substitution.py`; original SHA-256 in
   `meta/path_substitution_original.sha256`). The home-relative layout itself (`~/mlsys-arcs`, `~/research/arcs-opt/...`) is kept
   and documented in README.md. The RC1 text follows for the record: Machine-specific paths left in place: absolute `/home/<user>/...` paths in command lists, in four pipeline scripts per pass-6
   snapshot, in five pass-6 shell scripts and in three frozen manifests; `~/mlsys-arcs/...` and `~/research/arcs-opt/data/...`
   throughout. Replacing them changes code and frozen files (and the sealed-snapshot hashes), so nothing was edited.
   Decide: publish as is, or approve a mechanical substitution (proposed, NOT applied):
   `/home/<user>/research/arcs-opt/.venv/bin/python` -> `python`; `/home/<user>/mlsys-arcs` -> `$ARCS_ROOT`.
4. No source commit exists for the experiment code (PROVENANCE.md). Decide whether to publish with hash-based provenance as described,
   and whether to state in the paper's availability section that pass 1-3 code and the early pass-6 code state are not pinned.
5. Third-party data and weights are not included. Decide how the README should point to them and confirm the terms: CIFAR-10N
   (CC BY-NC 4.0 in the local copy), Ghent 4G/LTE logs (terms not checked), FEMNIST/LEAF, Fashion-MNIST, CIFAR-10, torchvision weights.
6. Own artifacts left out for size or caution: per-run outputs (about 1.2 GB), fitted signal models, RL policies, cost tables in
   binary form. Decide whether to publish them (for example as a separate data deposit). Without them most tables cannot be
   recomputed from raw runs; only the macro generator path is supported.
7. NARROWED in RC4: the eight manuscript notes in `paper-evidence/data/*.md` are no longer included (RC4 uses RC3's evidence path).
   Still included and still needing clearance: the six `REPORT_passN.md`, the two pass reports read by the generator, the frozen plans,
   and the generator scripts that contain manuscript values (the 34 files marked NEEDS AUTHOR CLEARANCE in
   `evidence/PROPOSED_PUBLIC_FILE_LIST.md`). The RC1 text follows for the record: Unpublished material included for your review: internal pass reports, frozen plans, manuscript-related notes in
   `paper-evidence/data/*.md`. Decide what may be public before the paper is.
8. Environment: the dependency lists were taken after the experiments, not at run time. Decide whether that is acceptable or whether a
   tested environment file should be built (not done: no environment was modified).

9. Repository URL and citation: fill in `<REPO_URL>` in README.md and the manuscript's `[PH: URL]` together; add citation details on
   acceptance. Decide whether the README's title should match the manuscript title at submission.

NOT BLOCKERS, but to know
- Redraw coverage: 4,319 of 4,320 held-out redraw runs; the missing Oort run was not repaired (README).
- Hardware run E is closed as incomplete; hardware results cannot be rerun without the three boards.
