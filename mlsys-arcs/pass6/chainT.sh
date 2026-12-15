#!/bin/bash
# POST HOC estimator ladder (attribution of the measured-vs-nominal gap); waits for the bench20 chain to free GPU 0
cd ~/mlsys-arcs/pass6
until [ -e logs/bench20_done ]; do sleep 60; done
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/run6.py arms heldout cifarp_ordinary 0 10200 10219 proxy@prof20,proxy@prof20L,proxy@prof20B > logs/ladder_a.log 2>&1
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/run6.py arms heldout n200k20_ordinary 0 10000 10019 proxy@prof20,proxy@prof20L,proxy@prof20B > logs/ladder_b.log 2>&1
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/run6.py arms heldout ordinary 0 9800 9819 proxy@prof20,proxy@prof20L,proxy@prof20B > logs/ladder_c.log 2>&1
date -Is > logs/ladder_done
