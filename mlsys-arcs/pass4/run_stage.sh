#!/bin/bash
# run_stage.sh <tag> <nproc> <cmd-file>: runs each line of the command file, <nproc> at a time; {G} -> GPU 1 for two lines out of three (GPU 0 is about 2.5x slower on this workload)
cd ~/mlsys-arcs/pass4; tag=$1; np=$2; i=0
while IFS= read -r line; do g=$(( (i % 3) > 0 ? 1 : 0 )); echo "${line//\{G\}/$g}"; i=$((i+1)); done < $3 | xargs -P $np -I CMD bash -c "CMD >> logs/$tag.log 2>&1"
date -Is > logs/${tag}_done
