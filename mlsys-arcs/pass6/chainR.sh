#!/bin/bash
# POST HOC: mini-batch redraw study and benchmark-scaled baseline; starts after the replay-interference check so that it cannot disturb it
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
until [ -e logs/quiet_done ]; do sleep 60; done
./run_stage.sh redraw 7 logs/redraw.cmds 0-7 "0 1 1"
for rd in 1 2 3 4; do for e in ctl_cost cont_cost nopi4_cost ctl_signal ctl_skew; do case $e in ctl_signal) arms="lcval+div rule:excl:2.0+div proxy"; n=11;; ctl_skew) arms="learned3 proxy"; n=15;; ctl_cost) arms="proxy proxy@nominal"; n=11;; *) arms="proxy proxy@nominal"; n=7;; esac; for ep in $(seq 0 $n); do for a in $arms; do $P aopt6/phys6.py replay $e $a $ep $rd 2>&1 | tail -1 >> logs/redraw6.log; done; done; done; done
date -Is > logs/redrawR_done
