#!/bin/bash
# speed-filter / duration-penalty arms, second attempt: repeat the development stage until every run exists, then freeze and run held-out (CNN)
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
for k in 1 2 3 4; do [ "$(ls out/runs/dev | grep -c '_sf0\|_dp[0-9]')" -ge 360 ] && break; ./run_stage.sh estv2r$k 3 logs/est_v2_dev.cmds 2,3,6,7 "0"; done
$P aopt6/est_pipeline2.py cnn > logs/est_pipeline2.log 2>&1 || exit 1
for k in 1 2 3; do ./run_stage.sh estv2h$k 3 logs/est_v2_heldout_cnn.cmds 2,3,6,7 "0"; done
date -Is > logs/est_v2_cnn_done2
