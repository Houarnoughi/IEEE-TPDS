#!/bin/bash
cd ~/mlsys-arcs/pass3; P=~/research/arcs-opt/.venv/bin/python
for ep in 0 1 2 3 4 5; do for c in greedy_measured greedy_nominal; do $P aopt3/phys_run.py replay cost $c $ep 2>&1 | tail -1 >> logs/phys.log; done; done
for ep in 0 1 2 3; do for c in greedy_learned greedy_measured; do $P aopt3/phys_run.py replay signal $c $ep 2>&1 | tail -1 >> logs/phys.log; done; done
for ep in 0 1 2 3 4 5; do if [ $((ep % 2)) = 0 ]; then order="greedy_measured greedy_nominal"; else order="greedy_nominal greedy_measured"; fi; for c in $order; do $P aopt3/phys_run.py physical cost $c $ep 2>&1 | tail -1 >> logs/phys.log; done; done
for ep in 0 1 2 3; do if [ $((ep % 2)) = 0 ]; then order="greedy_learned greedy_measured"; else order="greedy_measured greedy_learned"; fi; for c in $order; do $P aopt3/phys_run.py physical signal $c $ep 2>&1 | tail -1 >> logs/phys.log; done; done
date -Is > logs/phys_done
