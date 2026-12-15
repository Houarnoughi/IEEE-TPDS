#!/bin/bash
# priority replay (dose-response, idle-device split, benchmark prediction for the hardware pairs) + remaining queue; confined while hardware runs
cd ~/mlsys-arcs/pass6
./run_stage.sh alle 4 logs/prio2_all.cmds 0,1,4,5 "1"
./chainQ.sh
