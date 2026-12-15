#!/bin/bash
# starts the part-B held-out stage once the development and part-A stages have finished (confined to cores 0,1,4,5 and GPU 1 while the physical queue runs)
cd ~/mlsys-arcs/pass6
until [ -e logs/dev1_done ] && [ -e logs/heldA_done ]; do sleep 60; done
./run_stage.sh heldB 4 logs/heldB.cmds 0,1,4,5 "1"
P=~/research/arcs-opt/.venv/bin/python
printf "%s\n" "$P aopt6/diag_skew.py 1 1 4" "$P aopt6/diag_skew.py 1 5 8" > logs/diag.cmds
./run_stage.sh diag 2 logs/diag.cmds 0,1,4,5 "1"
