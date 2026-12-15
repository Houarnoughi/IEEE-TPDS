#!/bin/bash
cd ~/mlsys-arcs/pass6
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/run6.py arms heldout cifarp_ordinary 0 10200 10219 proxy@bench20 > logs/bench20_a.log 2>&1
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/run6.py arms heldout n200k20_ordinary 0 10000 10019 proxy@bench20 > logs/bench20_b.log 2>&1
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/run6.py arms heldout ordinary 0 9800 9819 proxy@bench20 > logs/bench20_c.log 2>&1
date -Is > logs/bench20_done
