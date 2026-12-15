#!/bin/bash
# Preregistered pass-6 physical episodes (manifests/PHYSICAL_v1.json) and their replay predictions. Resumable: existing outputs are skipped.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
fname() { a=${1//+/-}; a=${a//:/_}; echo "${a//@/_at_}"; }
one() { f="out/phys/$1_$2_$(fname $3)_ep$4.json"
  for try in 1 2; do [ -e "$f" ] && break; $P aopt6/phys6.py $1 $2 $3 $4 2>&1 | tail -1 >> logs/phys.log; [ -e "$f" ] || echo "FAILED try $try: $1 $2 $3 $4" >> logs/phys.log; done; }
runexp() { exp=$1; n=$2; shift 2; arms=("$@"); k=${#arms[@]}
  for ((ep=0; ep<n; ep++)); do for a in "${arms[@]}"; do one replay $exp $a $ep; done; done
  for ((ep=0; ep<n; ep++)); do for ((j=0; j<k; j++)); do one physical $exp ${arms[$(( (j + ep) % k ))]} $ep; done; done; }
runexp ctl_cost 12 proxy proxy@nominal
runexp cont_cost 8 proxy proxy@nominal
runexp nopi4_cost 8 proxy proxy@nominal
runexp ctl_signal 12 lcval+div rule:excl:2.0+div proxy
runexp ctl_skew 16 learned3 proxy
runexp cifar_cost 4 proxy proxy@nominal
date -Is > logs/phys_done
