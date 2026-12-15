#!/bin/bash
# Idle-machine decision times for the arms of the systems table: one process at a time, nothing else running; load average recorded.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python; P2=~/mlsys-arcs/pass2/.venv/bin/python; L=logs/idle_dec.log
echo "start $(date -Is) loadavg $(cat /proc/loadavg) | other python jobs: $(pgrep -fc 'run6|phys6|ppo_long6')" > $L
for a in random_feasible static_tier greedy_simple greedy_measured cpsat_1round planner_H6 oracle_planner_H6 ppo_long; do ARCS_RUNDIR=idle_decA $P2 aopt6_v3/run6a.py cnn_ordinary 0 9200 9204 $a >> $L 2>&1; echo "after $a loadavg $(cat /proc/loadavg)" >> $L; done
for a in random proxy oort:c0.95:b10 rule:excl:2.0 rule:excl:2.0+div fltrust lcval+div; do ARCS_RUNDIR=idle_dec $P aopt6_v3/run6.py arms heldout quality80 0 9800 9804 $a >> $L 2>&1; echo "after $a loadavg $(cat /proc/loadavg)" >> $L; done
for a in proxy cpsat:proxy; do ARCS_RUNDIR=idle_dec $P aopt6_v3/run6.py arms heldout n200k20_ordinary 0 10000 10004 $a >> $L 2>&1; echo "after n200 $a loadavg $(cat /proc/loadavg)" >> $L; done
echo "end $(date -Is) loadavg $(cat /proc/loadavg)" >> $L; date -Is > logs/idle_dec_done
