#!/bin/bash
cd ~/mlsys-arcs/pass3; P=~/research/arcs-opt/.venv/bin/python
until [ -e logs/phys_done ]; do sleep 30; done
($P aopt3/tracka3.py quality 0 >> logs/tracka.log 2>&1; $P aopt3/tracka3.py skew 0 >> logs/tracka.log 2>&1) &
($P aopt3/tracka3.py ordinary 1 >> logs/tracka.log 2>&1; $P aopt3/tracka3.py skew_quality 1 >> logs/tracka.log 2>&1) &
wait; date -Is > logs/tracka_done
until [ -e logs/trackb3_done ]; do sleep 30; done
~/mlsys-arcs/pass2/.venv/bin/python aopt3/trackb3_heldout.py 5 > logs/trackb3_heldout.log 2>&1
$P aopt3/analyze3.py > out/RESULTS_pass3.txt 2>/dev/null; date -Is > logs/all_done
