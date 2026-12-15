#!/bin/bash
# POST HOC development runs. Waits for the frozen held-out and physical jobs to finish first, so that it cannot change their load.
cd ~/mlsys-arcs/pass4; P=~/research/arcs-opt/.venv/bin/python; R="ordinary skew quality80 skew_quality80 noise30 skew_noise30 classdep40 skew_classdep40 featperm skew_featperm"
until [ -e logs/heldout_done ] && [ -e logs/phys_done ]; do sleep 60; done
: > logs/posthoc.cmds
for r in $R; do echo "$P aopt4/posthoc4.py arms $r {G} val+div"; for v in 50 100; do echo "$P aopt4/posthoc4.py collect $r {G} $v"; echo "$P aopt4/posthoc4.py arms $r {G} lcval+div $v"; done; done >> logs/posthoc.cmds
./run_stage.sh posthoc1 6 logs/posthoc.cmds
for v in 50 100; do $P aopt4/posthoc4.py fit $v >> logs/posthoc1.log 2>&1; done
: > logs/posthoc2.cmds
for r in $R; do for v in 50 100; do echo "$P aopt4/posthoc4.py arms $r {G} lcval_v$v+div $v"; done; done >> logs/posthoc2.cmds
./run_stage.sh posthoc2 6 logs/posthoc2.cmds
date -Is > logs/posthoc_done
