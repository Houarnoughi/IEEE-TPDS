#!/bin/bash
# POST HOC governor check, run right after the preregistered physical queue (boards are still at 'performance' when it starts and when it ends).
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
until [ -e logs/phys_done ]; do sleep 60; done
$P aopt6/posthoc_phys.py calibrate gov_perf >> logs/postphys.log 2>&1
$P aopt6/posthoc_phys.py resnet_jobs performance >> logs/postphys.log 2>&1
$P aopt6/board.py ondemand >> logs/postphys.log 2>&1; sleep 20
$P aopt6/posthoc_phys.py calibrate gov_ond >> logs/postphys.log 2>&1
$P aopt6/posthoc_phys.py resnet_jobs ondemand >> logs/postphys.log 2>&1
for ep in 0 1 2 3 4 5; do for a in proxy proxy@nominal; do $P aopt6/posthoc_phys.py replay ond_cost $a $ep 2>&1 | tail -1 >> logs/postphys.log; done; done
for ep in 0 1 2 3 4 5; do if [ $((ep % 2)) = 0 ]; then o="proxy proxy@nominal"; else o="proxy@nominal proxy"; fi; for a in $o; do $P aopt6/posthoc_phys.py physical ond_cost $a $ep 2>&1 | tail -1 >> logs/postphys.log; done; done
$P aopt6/board.py performance >> logs/postphys.log 2>&1
date -Is > logs/postphys_done
