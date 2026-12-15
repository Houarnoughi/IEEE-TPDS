#!/bin/bash
# takes over from chainS6 after the CNN held-out loop: ResNet-18 held-out under SELECT_v1, ResNet-18 unconstrained remainder, then other layers (CNN); cores 0,1,4,5 and GPU 1
cd ~/mlsys-arcs/pass6
until [ -e logs/selheldC_complete ]; do sleep 60; done
date -Is > logs/select_cnn_heldout_done
./loopstage.sh selheldR 3 logs/select_heldout_resnet.cmds 0,1,4,5 "1" '^cifarp' $(( $(wc -l < logs/select_heldout_resnet.cmds) * 10 )) out/runs/heldout_v5
date -Is > logs/select_resnet_heldout_done
./loopstage.sh est5N 3 logs/est_heldout_resnet.cmds 0,1,4,5 "1" '^cifarp_ordinary.*__est_' 880
./loopstage.sh sellayC 3 logs/select_layers_cnn.cmds 0,1,4,5 "1" '__M[0-9]' $(( $(grep -c 'run6.py' logs/select_layers_cnn.cmds) * 10 )) out/runs/heldout_v5
