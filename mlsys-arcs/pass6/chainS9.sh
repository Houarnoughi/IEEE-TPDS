#!/bin/bash
# 2026-11-27: resumes the stages paused on 26 Nov until both SELECT_v1 freezes were done (PPO evaluation, stale admission and partial work, q-sweep arms, redraw catch-up); boards are not used
cd ~/mlsys-arcs/pass6
./loopstage.sh ppoent2 3 logs/ppoent.cmds 2,3,6,7 "0" 'ppo_ent\|ppo_long\|greedy_measured' 120 out/runs/heldoutA_ppoent &
./loopstage.sh lateN 4 logs/late.cmds 0,1,4,5 "1" '_stale__\|_partial__' 240
wait
for k in 1 2; do ./run_stage.sh qarmsN$k 3 logs/qarms.cmds 2,3,6,7 "0" & ./run_stage.sh catchupN$k 3 logs/catchup.cmds 0,1,4,5 "1"; wait; done
date -Is > logs/resume_done
