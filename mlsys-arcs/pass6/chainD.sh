#!/bin/bash
# priority replay (reviewer items) + the remaining post hoc queue; confined while the hardware check runs, then on all cores
cd ~/mlsys-arcs/pass6
./run_stage.sh allc3 4 logs/prio_all.cmds 0,1,4,5 "1" &
until [ -e logs/tight_phys_done ]; do sleep 60; done
./run_stage.sh alld 4 logs/prio_all.cmds 2,3,6,7 "0"
wait; ./chainQ.sh
