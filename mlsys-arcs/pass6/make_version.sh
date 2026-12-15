#!/bin/bash
# RUNNER SAFETY RULE (2026-11-26): code that stages run from is never edited in place.
# make_version.sh <new> <from>: copies the snapshot <from> to <new> for editing. After editing run: make_version.sh --seal <new>
#   --seal: py_compile of every file, VERSION stamp (name + SHA-256 of the sources), and a one-job dry run of run6.py into out/runs/dryrun_<new>.
# Only a sealed snapshot may be named in a command file. The live folder aopt6/ is frozen as of 2026-11-26 01:40 and is not edited any more.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
if [ "$1" = "--seal" ]; then v=$2
  $P - "$v" <<'PY' || exit 1
import sys, glob, hashlib, py_compile
D = sys.argv[1]
for f in glob.glob(f"{D}/*.py"): py_compile.compile(f, doraise=True)
h = hashlib.sha256(); [h.update(open(f, "rb").read()) for f in sorted(glob.glob(f"{D}/*.py"))]; open(f"{D}/VERSION", "w").write(f"{D} {h.hexdigest()[:16]}\n"); print("compiled;", open(f"{D}/VERSION").read().strip())
PY
  rm -f out/runs/dryrun_$v/ordinary__est_meas_5__s600.json; ARCS_RUNDIR=dryrun_$v nice $P $v/run6.py arms dev ordinary ${3:-1} 600 600 est:meas:5 2>&1 | grep -v "Warn\|pynvml" | tail -1
  [ -e out/runs/dryrun_$v/ordinary__est_meas_5__s600.json ] && $P -c "import json; j=json.load(open('out/runs/dryrun_$v/ordinary__est_meas_5__s600.json')); print('DRY RUN OK: TAA %.2f, runner_version %s' % (100*j['auc'], j['runner_version']))" && touch $v/SEALED || { echo "DRY RUN FAILED"; exit 1; }
else [ -e "$1" ] && { echo "$1 exists"; exit 1; }; mkdir "$1" && cp $2/*.py $2/*.npz "$1"/ 2>/dev/null; echo "created $1 from $2 (not sealed)"; fi
