#!/bin/bash
# speed-filter / duration-penalty arms (post hoc): development tuning -> freeze -> held-out; CNN. Confined to cores 0,1,4,5 and GPU 1; second passes catch failed jobs.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
./run_stage.sh estv2a 3 logs/est_v2_dev.cmds 0,1,4,5 "1"; ./run_stage.sh estv2b 2 logs/est_v2_dev.cmds 0,1,4,5 "1"
$P aopt6/est_pipeline2.py cnn > logs/est_pipeline2.log 2>&1
./run_stage.sh estv2c 3 logs/est_v2_heldout_cnn.cmds 0,1,4,5 "1"; ./run_stage.sh estv2d 2 logs/est_v2_heldout_cnn.cmds 0,1,4,5 "1"
date -Is > logs/est_v2_cnn_done
