#!/bin/bash
# speed-data correlation study (post hoc): development sweep -> wait for the speed-filter choices -> freeze -> held-out
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
for k in 1 2 3; do [ "$(ls out/runs/dev | grep -c '^ordinary_tierskew__')" -ge 72 ] && break; ./run_stage.sh skewdev$k 2 logs/skew_dev.cmds 2,3,6,7 "0"; done
until [ -e manifests/EST_v2_cnn.json ]; do sleep 60; done
$P aopt6/skew_pipeline.py freeze > logs/skew_pipeline.log 2>&1 || exit 1
for k in 1 2 3; do ./run_stage.sh skewh$k 3 logs/skew_heldout.cmds 2,3,6,7 "0"; done
date -Is > logs/skew_done
