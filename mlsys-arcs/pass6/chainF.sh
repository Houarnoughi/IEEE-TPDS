#!/bin/bash
# estimator study pipeline (post hoc): CNN dev sweep -> freeze -> CNN held-out -> ResNet dev sweep -> freeze -> ResNet held-out. Confined to cores 0,1,4,5 and GPU 1.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
until [ -e logs/est1_done ]; do sleep 30; done
$P aopt6/est_pipeline.py stage2cmds > logs/est_pipeline.log 2>&1
./run_stage.sh est2 4 logs/est_stage2.cmds 0,1,4,5 "1"
./run_stage.sh est2b 2 logs/est_stage2.cmds 0,1,4,5 "1"          # second pass: catches jobs that failed (runners skip finished outputs)
$P aopt6/est_pipeline.py freeze cnn >> logs/est_pipeline.log 2>&1
./run_stage.sh est3 4 logs/est_heldout_cnn.cmds 0,1,4,5 "1"
./run_stage.sh est3b 2 logs/est_heldout_cnn.cmds 0,1,4,5 "1"          # second pass: catches jobs that failed (runners skip finished outputs)
date -Is > logs/est_cnn_done
$P aopt6/est_pipeline.py resnetdev >> logs/est_pipeline.log 2>&1
./run_stage.sh est4 3 logs/est_dev_resnet.cmds 0,1,4,5 "1"
./run_stage.sh est4b 2 logs/est_dev_resnet.cmds 0,1,4,5 "1"          # second pass: catches jobs that failed (runners skip finished outputs)
$P aopt6/est_pipeline.py freeze resnet >> logs/est_pipeline.log 2>&1
./run_stage.sh est5 3 logs/est_heldout_resnet.cmds 0,1,4,5 "1"
./run_stage.sh est5b 2 logs/est_heldout_resnet.cmds 0,1,4,5 "1"          # second pass: catches jobs that failed (runners skip finished outputs)
date -Is > logs/est_resnet_done
