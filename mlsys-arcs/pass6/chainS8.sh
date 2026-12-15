#!/bin/bash
# boards idle after run E stopped: use cores 2,3,6,7 and GPU 0 for the ResNet-18 penalty-4 base (addendum harm) and the ResNet-18 unconstrained remainder
cd ~/mlsys-arcs/pass6
./loopstage.sh dp4baseR 2 logs/dp4base_resnet.cmds 2,3,6,7 "0" '^cifarp.*_est_meas_5_dp4__s' 40 out/runs/heldout_v5b
./loopstage.sh est5N0 3 logs/est_heldout_resnet.cmds 2,3,6,7 "0" '^cifarp_ordinary.*__est_' 880
