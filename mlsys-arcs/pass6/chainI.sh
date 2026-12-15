#!/bin/bash
# failure-injection replay, redraws 1-3 (redraw 0 is run separately); post hoc
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
until [ "$(ls out/diag_inject 2>/dev/null | grep -c _r0.json)" -ge 32 ]; do sleep 60; done
for r in 1 2 3; do nice $P aopt6/diag_inject.py 0 $r $r >> logs/diag_inject.log 2>&1; done
date -Is > logs/inject_done
