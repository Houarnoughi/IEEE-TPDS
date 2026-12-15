#!/bin/bash
# loopstage.sh <tag> <nproc> <cmd-file> <cpus> <gpus> <count-pattern> <target> [dir]: repeats a stage until <target> output files matching the pattern exist (at most 8 passes)
cd ~/mlsys-arcs/pass6; d=${8:-out/runs/heldout}
for k in 1 2 3 4 5 6 7 8; do [ "$(ls $d | grep -c "$6")" -ge "$7" ] && break; ./run_stage.sh ${1}_$k $2 $3 $4 "$5"; sleep 20; done
date -Is > logs/${1}_complete
