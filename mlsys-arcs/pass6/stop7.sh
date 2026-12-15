#!/bin/bash
# stops the reproducibility check (enough runs for the answer) to give the cores to the confirmation run
for p in $(pgrep -f "ARCS_RUNDIR=detchec[k]"); do kill $p; done; for p in $(pgrep -f "run6.py arms heldout ordinary 0 9800 980[1]"); do kill $p; done; sleep 1; pgrep -fc "9800 980[1]"
