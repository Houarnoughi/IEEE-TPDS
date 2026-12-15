#!/bin/bash
# after the CNN development runs: freeze SELECT_v1 (CNN), held-out and other layers; then the paused ResNet-18 held-out (unconstrained); ResNet-18 freeze + held-out when its development runs are complete
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
until [ -e logs/seldev_done ] && [ -e logs/seldev2C_complete ] && [ -e logs/seldev3C_complete ]; do sleep 60; done
$P analysis6/select6.py freeze cnn > logs/select_freeze_cnn.log 2>&1 || { echo "FREEZE CNN FAILED" >> logs/select_freeze_cnn.log; exit 1; }
./loopstage.sh selheldC 4 logs/select_heldout_cnn.cmds 0,1,4,5 "1" '^ordinary' $(( $(wc -l < logs/select_heldout_cnn.cmds) * 10 )) out/runs/heldout_v5
date -Is > logs/select_cnn_heldout_done
./loopstage.sh est5N 4 logs/est_heldout_resnet.cmds 0,1,4,5 "1" '^cifarp_ordinary.*__est_' 880
until [ -e logs/seldev2_done ]; do sleep 60; done
$P analysis6/select6.py freeze resnet > logs/select_freeze_resnet.log 2>&1 || { echo "FREEZE RESNET FAILED" >> logs/select_freeze_resnet.log; exit 1; }
./loopstage.sh selheldR 4 logs/select_heldout_resnet.cmds 0-7 "0 1" '^cifarp' $(( $(wc -l < logs/select_heldout_resnet.cmds) * 10 )) out/runs/heldout_v5
date -Is > logs/select_resnet_heldout_done
