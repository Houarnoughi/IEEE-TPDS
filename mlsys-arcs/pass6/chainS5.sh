#!/bin/bash
# ResNet-18 development runs for the selection rule, confined to cores 0,1,4,5 and GPU 1 (the boards' server uses the other cores and GPU 0)
cd ~/mlsys-arcs/pass6
./loopstage.sh seldev2Rc 2 logs/select_dev2_resnet.cmds 0,1,4,5 "1" '^cifarp' $(( $(wc -l < logs/select_dev2_resnet.cmds) * 3 )) out/runs/dev_v5
./loopstage.sh seldevR2c 2 logs/select_dev_resnet.cmds 0,1,4,5 "1" '^cifarp' 210 out/runs/dev_v3
date -Is > logs/seldev2_done
