#!/bin/bash
# Preregistered physical episodes (manifests/PHYSICAL_v1.json) and their replay predictions. Resumable: existing outputs are skipped.
cd ~/mlsys-arcs/pass4; P=~/research/arcs-opt/.venv/bin/python
one() { # kind exp arm ep
  f="out/phys/$1_$2_${3//+/-}_ep$4.json"
  for try in 1 2; do [ -e "$f" ] && break; $P aopt4/phys4.py $1 $2 $3 $4 2>&1 | tail -1 >> logs/phys.log; [ -e "$f" ] || echo "FAILED try $try: $1 $2 $3 $4" >> logs/phys.log; done
}
runexp() { # exp n arms...
  exp=$1; n=$2; shift 2; arms=("$@"); k=${#arms[@]}
  for ((ep=0; ep<n; ep++)); do for a in "${arms[@]}"; do one replay $exp $a $ep; done; done
  for ((ep=0; ep<n; ep++)); do for ((j=0; j<k; j++)); do one physical $exp ${arms[$(( (j + ep) % k ))]} $ep; done; done
}
runexp signal_q80 12 lcval+div learned3 proxy
runexp cost 12 proxy proxy_nominal
runexp skew 16 lcval+div learned3 proxy
runexp signal_n30 12 lcval+div proxy
date -Is > logs/phys_done
