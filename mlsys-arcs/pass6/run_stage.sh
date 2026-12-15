#!/bin/bash
# run_stage.sh <tag> <nproc> <cmd-file> [cpu-list] [gpu-pattern]: runs each line under nice, <nproc> at a time. {G} is replaced by the GPU taken in turn
# from the pattern (default "0 1 1": GPU 0 is about 2.5x slower here; "1" keeps replay off the GPU used by the physical server and its GPU client).
# The cpu-list (taskset) keeps replay jobs off the cores reserved for the pinned server-host clients.
cd ~/mlsys-arcs/pass6; tag=$1; np=$2; cpus=${4:-0-7}; read -a gp <<< "${5:-0 1 1}"; i=0
while IFS= read -r line; do g=${gp[$(( i % ${#gp[@]} ))]}; echo "${line//\{G\}/$g}"; i=$((i+1)); done < $3 | xargs -P $np -I CMD bash -c "nice -n 10 taskset -c $cpus CMD >> logs/$tag.log 2>&1"
date -Is > logs/${tag}_done
