#!/bin/bash
# 2026-11-26 morning queue, part 1 (GPU 1): selection-rule development runs with the sealed runner aopt6_v3
cd ~/mlsys-arcs/pass6
./loopstage.sh seldevC 3 logs/select_dev_cnn.cmds 0,1,4,5 "1" '^ordinary' 1260 out/runs/dev_v3 &
./loopstage.sh seldevR 2 logs/select_dev_resnet.cmds 0,1,4,5 "1" '^cifarp' 192 out/runs/dev_v3
wait; date -Is > logs/seldev_done
