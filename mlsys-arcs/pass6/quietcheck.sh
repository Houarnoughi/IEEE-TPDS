#!/bin/bash
# POST HOC replay-interference check (no Pi 3B+): cost contrast on 8 seeds, quiet server versus confined background replay load. Governor 'performance' on the Pi 5 and Pi 4B during the check; both boards are restored and verified at the end.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
$P -c "import sys; sys.path.insert(0,'aopt6'); import board as B; [B.governor(d,'performance') for d in ('pi5','pi4')]" >> logs/quiet.log 2>&1
$P aopt6/posthoc_phys.py calibrate np3_quiet >> logs/quiet.log 2>&1
$P aopt6/posthoc_phys.py calibrate np3_load >> logs/quiet.log 2>&1
for ep in 0 1 2 3 4 5 6 7; do for s in np3_quiet np3_load; do for a in proxy proxy@nominal; do $P aopt6/posthoc_phys.py replay ${s}_cost $a $ep 2>&1 | tail -1 >> logs/quiet.log; done; done; done
for ep in 0 1 2 3 4 5 6 7; do if [ $((ep % 2)) = 0 ]; then o="np3_quiet np3_load"; else o="np3_load np3_quiet"; fi; for s in $o; do for a in proxy proxy@nominal; do $P aopt6/posthoc_phys.py physical ${s}_cost $a $ep 2>&1 | tail -1 >> logs/quiet.log; done; done; done
$P aopt6/restore_verify.py pi5 pi4 >> logs/quiet.log 2>&1
date -Is > logs/quiet_done
