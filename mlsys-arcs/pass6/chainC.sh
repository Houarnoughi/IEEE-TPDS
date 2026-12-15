#!/bin/bash
# replay queue confined to cores 0,1,4,5 and GPU 1 while the hardware check runs; afterwards chainQ takes over on all cores
cd ~/mlsys-arcs/pass6
./run_stage.sh allc2 4 logs/all_rev.cmds 0,1,4,5 "1" &
until [ -e logs/tight_phys_done ]; do sleep 60; done
wait; ./chainQ.sh
