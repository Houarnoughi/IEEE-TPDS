#!/bin/bash
cd ~/mlsys-arcs/pass3; P=~/mlsys-arcs/pass2/.venv/bin/python
for os in 0 1 2 3 4 5 6 7; do for m in random qlognehvi nsga2_pymoo mopso; do $P aopt3/trackb3.py $m $os 4 2>&1 | grep -E "HV@36|exists|Error|error" >> logs/trackb3.log; done; done
date -Is > logs/trackb3_done
