#!/bin/bash
# master chain for the post hoc replay work (redraw study + cost-estimator factorial), restarted 2026-11-25 so that it stays on cores 0,1,4,5 and
# GPU 1 while the ResNet-18 physical completion run uses the other cores and GPU 0 (the condition preregistered in PHYSICAL_v1).
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
./run_stage.sh allc 4 logs/all.cmds 0,1,4,5 "1"
until [ -e logs/cifar_phys_done ] && [ -e logs/allu_done ]; do sleep 60; done
./run_stage.sh allz 3 logs/all.cmds 0-7 "1 0"          # catch-up pass (skips finished outputs)
for rd in 1 2 3 4; do for e in ctl_cost cont_cost nopi4_cost ctl_signal ctl_skew; do case $e in ctl_signal) arms="lcval+div rule:excl:2.0+div proxy"; n=11;; ctl_skew) arms="learned3 proxy"; n=15;; ctl_cost) arms="proxy proxy@nominal"; n=11;; *) arms="proxy proxy@nominal"; n=7;; esac; for ep in $(seq 0 $n); do for a in $arms; do $P aopt6/phys6.py replay $e $a $ep $rd 2>&1 | tail -1 >> logs/redraw6.log; done; done; done; done
for m in redraw2 redrawR bench20 ladder fac1 fac2 facall; do date -Is > logs/${m}_done; done
