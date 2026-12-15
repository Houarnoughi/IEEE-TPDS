#!/bin/bash
cd ~/mlsys-arcs/pass1; P=~/research/arcs-opt/.venv/bin/python
for os in 0 1 2 3 4; do for m in random ga_nsga2 pso_mopso mobo_gp_parego; do
  $P aopt/search.py $m $os 60 out/trackb/search_${m}_o${os}.json manifests/ARCSOPT_PASS1_v1.json 4 2>&1 | grep -v "Warn\|pynvml\|Exception ignored\|Traceback\|File \|AttributeError" >> logs/trackb.log
done; done; date -Is > logs/trackb_done
