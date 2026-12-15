#!/bin/bash
# estimator study pipeline, continued (the first copy was replaced after its script file was edited while running)
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
until [ -e logs/est2_done ]; do sleep 30; done
./run_stage.sh est2b 2 logs/est_stage2.cmds 0,1,4,5 "1"
$P aopt6/est_pipeline.py freeze cnn >> logs/est_pipeline.log 2>&1
./run_stage.sh est3 4 logs/est_heldout_cnn.cmds 0,1,4,5 "1"
./run_stage.sh est3b 2 logs/est_heldout_cnn.cmds 0,1,4,5 "1"
date -Is > logs/est_cnn_done
$P aopt6/est_pipeline.py resnetdev >> logs/est_pipeline.log 2>&1
./run_stage.sh est4 3 logs/est_dev_resnet.cmds 0,1,4,5 "1"
./run_stage.sh est4b 2 logs/est_dev_resnet.cmds 0,1,4,5 "1"
$P aopt6/est_pipeline.py freeze resnet >> logs/est_pipeline.log 2>&1
./run_stage.sh est5 3 logs/est_heldout_resnet.cmds 0,1,4,5 "1"
./run_stage.sh est5b 2 logs/est_heldout_resnet.cmds 0,1,4,5 "1"
date -Is > logs/est_resnet_done
