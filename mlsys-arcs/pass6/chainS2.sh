#!/bin/bash
# 2026-11-26 morning queue, part 2 (GPU 0): stages left incomplete overnight (unconstrained settings, decided before the selection rule) and the PPO evaluation
cd ~/mlsys-arcs/pass6
./loopstage.sh est5M 4 logs/est_heldout_resnet.cmds 2,3,6,7 "0" '^cifarp_ordinary.*__est_' 880
./loopstage.sh ppoent 2 logs/ppoent.cmds 2,3,6,7 "0" 'ppo_ent\|ppo_long\|greedy_measured' 120 out/runs/heldoutA_ppoent
./loopstage.sh lateM 3 logs/late.cmds 2,3,6,7 "0" '_stale__\|_partial__' 240
for k in 1 2; do ./run_stage.sh qarmsM$k 3 logs/qarms.cmds 2,3,6,7 "0"; ./run_stage.sh catchupM$k 3 logs/catchup.cmds 2,3,6,7 "0"; done
date -Is > logs/morning2_done
