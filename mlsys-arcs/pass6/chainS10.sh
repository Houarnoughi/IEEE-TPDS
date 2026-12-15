#!/bin/bash
# 2026-11-27: last catch-up of the redraws that failed for lack of GPU memory (two processes per GPU only)
cd ~/mlsys-arcs/pass6
for k in 1 2; do ./run_stage.sh catchupP$k 2 logs/catchup.cmds 0,1,2,3 "0"; done
date -Is > logs/catchupP_done
