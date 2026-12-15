#!/bin/bash
# recovery after the run6.py line break of 01:08-01:28 (jobs started in that window crashed at start; no output was written by them)
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
./loopstage.sh skewdevL 2 logs/skew_dev.cmds 2,3,6,7 "0" '^ordinary_tierskew__' 72 out/runs/dev
$P aopt6/skew_pipeline.py freeze > logs/skew_pipeline.log 2>&1 || exit 1
./loopstage.sh skewH 3 logs/skew_heldout.cmds 2,3,6,7 "0" '^ordinary_tierskew' $(( $(wc -l < logs/skew_heldout.cmds) * 10 ))
date -Is > logs/skew_done
