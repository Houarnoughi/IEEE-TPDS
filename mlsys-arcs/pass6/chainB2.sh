#!/bin/bash
# reruns the part-B command list after the first pass has finished: every runner skips finished outputs, so only the jobs that crashed (GPU memory) are redone
cd ~/mlsys-arcs/pass6
until [ -e logs/heldB_done ]; do sleep 60; done
grep "cifarp" logs/heldB.cmds > logs/heldB2.cmds
./run_stage.sh heldB2 2 logs/heldB2.cmds 0-7 "0 1"
