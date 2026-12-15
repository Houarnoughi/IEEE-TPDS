#!/bin/bash
# robustness of the other layers at the tuned margin, coverage floor, reruns that add per-class accuracy, margin extension (all post hoc); repeat-until-complete loops
cd ~/mlsys-arcs/pass6
./loopstage.sh cfdev 2 logs/cf_dev.cmds 2,3,6,7 "0" '_cf[0-9]' 48 out/runs/dev
./loopstage.sh cfheld 3 logs/cf_heldout.cmds 2,3,6,7 "0" '_cf[0-9]' 160
./loopstage.sh robsig 4 logs/rob_sig.cmds 2,3,6,7 "0" '__m50_' 1020
./loopstage.sh carerun 4 logs/ca_rerun.cmds 2,3,6,7 "0" '^ordinary' 540 out/runs/heldout_ca
./loopstage.sh estextL 3 logs/est_ext.cmds 2,3,6,7 "0" '__est_[a-z0-9]*_\(65\|80\)' 252 out/runs/dev
date -Is > logs/chainR1_done
