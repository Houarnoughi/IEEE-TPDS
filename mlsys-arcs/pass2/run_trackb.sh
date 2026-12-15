#!/bin/bash
cd ~/mlsys-arcs/pass2; P=.venv/bin/python
for os in 0 1 2 3 4 5 6 7; do for m in random qlognehvi nsga2_pymoo mopso; do $P aopt2/search2.py $m $os out/trackb/search_${m}_o${os}.json manifests/ARCSOPT_PASS2_v1.json 4 2>&1 | grep -v "Warn\|pynvml\|Exception ignored\|Traceback\|  File \|AttributeError" >> logs/trackb.log; done; done
for os in 0 1 2; do for m in nsga2_scratch parego_scratch; do $P aopt2/search2.py $m $os out/trackb/search_${m}_o${os}.json manifests/ARCSOPT_PASS2_v1.json 4 2>&1 | grep -v "Warn\|pynvml\|Exception ignored\|Traceback\|  File \|AttributeError" >> logs/trackb.log; done; done
date -Is > logs/trackb_done
