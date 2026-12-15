# Evidence regeneration path (from RC3, 2026-11-30; included in RC4 unchanged)

Same regeneration path as RC2-EVIDENCE, with two changes: (1) the constants that the generator took from experiment code are stored
as VALUES only (RC2 stored 12 source lines), and (2) the one machine log the generator read is replaced by the four numbers taken from
it. Outputs are unchanged: byte-identical to `experiments@a9600d7`.

    ./regenerate.sh /path/to/a/new/directory      # must not exist; runs extract.py, then extract6.py, then make_numbers.py

| Path | What |
|---|---|
| `PROPOSED_PUBLIC_FILE_LIST.md`, `meta/INPUT_OUTPUT_CLEARANCE.csv` | every required input mapped to its outputs, with status PROPOSED PUBLIC / NEEDS AUTHOR CLEARANCE, and the PRIVATE list |
| `meta/PACKAGING_DIFF_vs_a9600d7.patch`, `meta/DIFF_vs_RC2.patch` | exact diffs |
| `release_inputs/evidence_constants.json` | recorded values with source hashes and the generator lines that use them |
| `generator/`, `inputs/`, `frozen_reference/`, `tools/`, `regenerate.sh` | as in RC2 |

## Values in place of source lines and of the log
`generator/data/release_inputs.py` builds, from the recorded values, the shortest text on which the generator's unchanged regular
expressions capture those values. Recorded: default value weights (6 pairs), simulator defaults of passes 1 and 2 (34 and 33 numeric
pairs, in source order), background-load constants (4), Dirichlet concentration, PPO discount, loss-rule multiplier, Oort over-commit
factor (1.3), and the CNN calibration training times on two boards under two governors (0.396 / 0.400 s and 1.209 / 1.225 s).
The log held exactly two matches per board, so the first-two rule of the generator uses all of them.
One further expression in `make_numbers_lit.py` (the log read) is replaced; the three patched scripts otherwise equal RC2.

## The two omitted figure datasets
`fig1b_hw.csv` and `fig_l3_mechanism.csv` are not regenerable on this path. Check of the manuscript repository (`writing` at `50b8290`,
read-only): both files are tracked there and are byte-identical to `experiments@a9600d7`, but no manuscript source reads them. The
manuscript's `.tex` files read 24 other CSV files (all among the 37 regenerated here) and take the Fig. 1b and mechanism values from
macros (`\resFigOneBHw*`, `\resMech*`), which come from `src6/mechanism_summary.json` and `src6/handoff_extra.json` (staged). One audit
script of the manuscript repository (`figures/audit_l2.py`) reads `data/fig1b_hw_provenance.md`, a note that is also not in this proposal.
Omitting the two files does not change the manuscript build; it removes the per-job rows behind Fig. 1b (40 jobs) and the arm-level
rows behind the mechanism table (50 rows) from the public evidence.

## Correction to RC2
RC2 states that internal pass reports are kept out. Two of them (`src/arcsopt_pass2_report_2026-11-23.md`,
`src/arcsopt_pass4_report_2026-11-24.md`) are read by the generator and are in RC2 and here. They are marked NEEDS AUTHOR CLEARANCE.
They were not replaced by values: the request limited replacements to source excerpts and machine-specific log reads.

## Limits
Regenerating numbers from summaries is not a reproduction of the experiments. No license was chosen. The Oort port is not included.
