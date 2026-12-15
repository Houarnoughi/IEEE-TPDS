#!/bin/bash
# selection rule, second development stage (sealed runner aopt6_v5): correlated regime for every arm, new arms in the normal partition; then completion of the first stage
cd ~/mlsys-arcs/pass6
./loopstage.sh seldev2C 3 logs/select_dev2_cnn.cmds 2,3,6,7 "0" '^ordinary' $(( $(wc -l < logs/select_dev2_cnn.cmds) * 6 )) out/runs/dev_v5
./loopstage.sh seldev2R 3 logs/select_dev2_resnet.cmds 2,3,6,7 "0" '^cifarp' $(( $(wc -l < logs/select_dev2_resnet.cmds) * 3 )) out/runs/dev_v5
until [ -e logs/seldev_done ]; do sleep 60; done
./loopstage.sh seldevR2 2 logs/select_dev_resnet.cmds 0,1,4,5 "1" '^cifarp' 210 out/runs/dev_v3
date -Is > logs/seldev2_done
