#!/bin/bash
# Regenerates numbers.tex, the 27 tables and the figure data from the staged evidence into a FRESH directory and compares every output
# byte for byte with frozen_reference/. Needs bash, cmp, sha256sum and python3 (standard library only). No experiment is run.
# Usage: ./regenerate.sh <new output directory>     (the directory must not exist)
A="$(cd "$(dirname "$0")" && pwd)"; O="$1"
[ -n "$O" ] || { echo "usage: $0 <new output directory>"; exit 2; }; [ -e "$O" ] && { echo "refusing: $O exists (outputs must go to a fresh directory)"; exit 2; }
mkdir -p "$O" || exit 2; O="$(cd "$O" && pwd)"; mkdir "$O/empty_home" "$O/guard"; cp -r "$A/generator/data" "$O/data" || exit 2
pre=$(find "$O/data" -name 'tab_*.tex' -o -name 'numbers*.tex' -o -name '*.csv' | wc -l); [ -e "$O/numbers.tex" ] && pre=$((pre+1)); echo "outputs present before the run: $pre (must be 0)"; [ "$pre" = 0 ] || exit 2
status=0
for s in data/extract.py data/extract6.py data/make_numbers.py; do
  echo "\$ HOME=<output>/empty_home ARCS_EVIDENCE_INPUTS=<archive>/inputs/mlsys-arcs python3 -I tools/guarded_run.py <archive> <output> $s"
  HOME="$O/empty_home" ARCS_EVIDENCE_INPUTS="$A/inputs/mlsys-arcs" python3 -I "$A/tools/guarded_run.py" "$A" "$O" "$s" "$O/guard/$(basename $s).json" > "$O/guard/$(basename $s).log" 2>&1; e=$?
  echo "  exit status: $e; last line: $(tail -1 "$O/guard/$(basename $s).log" | cut -c1-110)"; [ $e = 0 ] || { status=1; tail -4 "$O/guard/$(basename $s).log"; break; }
done
python3 -I "$A/tools/compare_outputs.py" "$A" "$O" || status=1
[ $status = 0 ] && echo "REGENERATION CHECK PASSED" || echo "REGENERATION CHECK FAILED"; exit $status
