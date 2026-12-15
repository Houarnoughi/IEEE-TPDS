#!/bin/bash
cd ~/mlsys-arcs/pass6
for k in $(seq 1 40); do
  g=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{f=$3-$2; if (f>m) {m=f; i=$1}} END {print i}')
  nice ~/research/arcs-opt/.venv/bin/python aopt6/diag_heldout_miss.py $g 10200 10201 > logs/diag_heldout_miss.log 2>&1 && break
  sleep 90
done
date -Is > logs/diag_miss_done
